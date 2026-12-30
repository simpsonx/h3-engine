"""Zero-VRAM unit tests for env_guard.allocator_max_split_scope and Phase 2 wiring."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.env_guard as env_guard  # noqa: E402
import src.engine_worker as ew  # noqa: E402
from src.batch_scheduler import BatchJobItem, StageState  # noqa: E402


def test_allocator_scope_constants_and_global_default_locked():
    assert env_guard.DEFAULT_ALLOC_MAX_SPLIT_MB == 128
    assert env_guard.PYTORCH_ALLOC_CONF_VALUE == "garbage_collection_threshold:0.6,max_split_size_mb:128"
    assert "expandable_segments" not in env_guard.PYTORCH_ALLOC_CONF_VALUE.lower()
    assert env_guard.ALLOC_MAX_SPLIT_BY_NUM_FRAMES[107] == 256
    assert 124 not in env_guard.ALLOC_MAX_SPLIT_BY_NUM_FRAMES
    assert 243 not in env_guard.ALLOC_MAX_SPLIT_BY_NUM_FRAMES


def test_allocator_scope_noop_for_none_and_default(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: calls.append(s))

    with env_guard.allocator_max_split_scope(None) as val1:
        assert val1 is None
    with env_guard.allocator_max_split_scope(128) as val2:
        assert val2 is None
    assert calls == []


def test_allocator_scope_sets_full_string_and_restores_on_normal_and_error_exit(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: calls.append(s))

    # Normal exit
    with env_guard.allocator_max_split_scope(256) as active:
        assert active == 256
        assert calls == ["garbage_collection_threshold:0.6,max_split_size_mb:256"]
    assert calls == [
        "garbage_collection_threshold:0.6,max_split_size_mb:256",
        env_guard.PYTORCH_ALLOC_CONF_VALUE,
    ]

    # Exception exit
    calls.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with env_guard.allocator_max_split_scope(256):
            assert calls == ["garbage_collection_threshold:0.6,max_split_size_mb:256"]
            raise RuntimeError("boom")
    assert calls == [
        "garbage_collection_threshold:0.6,max_split_size_mb:256",
        env_guard.PYTORCH_ALLOC_CONF_VALUE,
    ]


def test_allocator_scope_validates_positive_and_degrades_gracefully(monkeypatch):
    with pytest.raises(ValueError, match="positive"):
        with env_guard.allocator_max_split_scope(0):
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(RuntimeWarning, match="unavailable"):
        with env_guard.allocator_max_split_scope(256) as val:
            assert val is None


def _run_phase2_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_frames: int,
    segments: int = 2,
    alloc_override: int | None = None,
) -> tuple[list[str], int]:
    """Run real H3EngineWorker._run_phase2_single_job with minimal mocked pipe."""
    setter_calls: list[str] = []
    empty_cache_calls = 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(ew, "_sample_driver_used_gb", lambda: 8.0)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: setter_calls.append(s))

    def _count_empty_cache():
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(torch.cuda, "empty_cache", _count_empty_cache)
    monkeypatch.setattr(
        ew,
        "masked_av_prefix",
        lambda prev_v, prev_a, **kw: (
            torch.zeros_like(prev_v),
            torch.zeros_like(prev_a),
            torch.ones_like(prev_a),
            {"actual_context_frames": 39},
        ),
    )

    saved_segs: list[int] = []

    def _fake_save(seg_dir, seg_idx, v_lat, a_lat, meta):
        seg_dir.mkdir(parents=True, exist_ok=True)
        (seg_dir / f"seg_{seg_idx:03d}.safetensors").write_bytes(b"LAT")
        saved_segs.append(seg_idx)

    monkeypatch.setattr(ew, "save_segment_latents", _fake_save)
    monkeypatch.setattr(
        ew,
        "load_segment_latents",
        lambda seg_dir, idx: (
            torch.zeros((1, 16, 4, 2, 2)),
            torch.zeros((16, 1, 8)),
            {},
        ),
    )

    class _FakeScheduler:
        def __init__(self):
            self.timesteps = torch.tensor([1.0, 0.5])

        def set_timesteps(self, steps, shift=1.0):
            self.timesteps = torch.linspace(1.0, 0.1, steps)

    class _FakePipe:
        device = torch.device("cpu")
        in_iteration_models = ["dit"]
        dit = torch.nn.Identity()
        model_fn = None
        imgvid_cond_noise_aug = 0.999
        audio_cond_noise_aug = 0.999

        def __init__(self):
            self.scheduler = _FakeScheduler()
            self.scheduler_audio = _FakeScheduler()

        def unit_runner(self, unit, pipe, shared, posi, nega):
            return shared, posi, nega

        def load_models_to_device(self, names):
            pass

        def cfg_guided_model_fn(self, *args, **kwargs):
            return (torch.zeros((1, 16, 4, 2, 2)), torch.zeros((1, 16, 8)))

        def step(self, scheduler, latents, step_i, **kwargs):
            return latents

    # Pre-seed fake inputs_shared video/audio latents via monkeypatched unit
    class _SeedUnit:
        pass

    pipe = _FakePipe()
    orig_runner = pipe.unit_runner

    def _seed_runner(unit, p, shared, posi, nega):
        shared["video_latents"] = torch.zeros((1, 16, 4, 2, 2))
        shared["audio_latents"] = torch.zeros((16, 1, 8))
        return orig_runner(unit, p, shared, posi, nega)

    pipe.unit_runner = _seed_runner

    job_dir = tmp_path / f"job_{num_frames}_{segments}_{alloc_override}"
    job_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prompt_embeds": torch.zeros((1, 4, 8), dtype=torch.bfloat16),
            "text_token_tags": torch.zeros((1, 4), dtype=torch.long),
        },
        job_dir / "text_bundle.pt",
    )

    req: dict[str, Any] = {
        "preset": "long_continue_8step_v12",
        "prompt": "test",
        "width": 832,
        "height": 480,
        "out_width": 832,
        "out_height": 480,
        "num_frames": num_frames,
        "segments": segments,
        "seed": 42,
        "steps": 2,
        "flow_shift": 6.0,
        "audio_flow_shift": 3.0,
        "cfg_scale": 1.0,
        "tiled_decode": True,
        "tile_size": 256,
        "tile_overlap": 64,
        "context_frames": 39,
        "audio_tail_carryover": "Full Previous Tail",
        "audio_feather_ticks": 0,
        "cond_timestep": 0.999,
        "refine": {"enabled": False},
    }
    if alloc_override is not None:
        req["alloc_max_split_size_mb"] = alloc_override

    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    item = BatchJobItem(
        job_id=job_dir.name,
        req=req,
        job_dir=job_dir,
        state=StageState(job_id=job_dir.name, phase0_ok=True, phase1_ok=True),
    )
    worker._run_phase2_single_job(
        item=item,
        pipe=pipe,
        offloader=None,
        phase2_units=[_SeedUnit()],
        park_state=ew._DitParkState(suspended=False),
        shared_stats={},
        is_w4a8=False,
        effective_resident_gb=2.5,
        bucket_load_s=0.0,
        single_job_bucket=True,
    )
    assert saved_segs == list(range(segments))
    return setter_calls, empty_cache_calls


def test_phase2_applies_scope_for_107f_only_and_never_calls_empty_cache(tmp_path: Path, monkeypatch):
    # 107f -> triggers override to 256 and restores 128; ZERO empty_cache calls across 2 segments
    calls_107, empty_107 = _run_phase2_mocked(tmp_path, monkeypatch, num_frames=107, segments=2)
    assert calls_107 == [
        "garbage_collection_threshold:0.6,max_split_size_mb:256",
        env_guard.PYTORCH_ALLOC_CONF_VALUE,
    ]
    assert empty_107 == 0

    # 124f -> no override; ZERO empty_cache calls
    calls_124, empty_124 = _run_phase2_mocked(tmp_path, monkeypatch, num_frames=124, segments=2)
    assert calls_124 == []
    assert empty_124 == 0

    # Explicit request override takes precedence
    calls_ov, empty_ov = _run_phase2_mocked(
        tmp_path, monkeypatch, num_frames=124, segments=1, alloc_override=512
    )
    assert calls_ov == [
        "garbage_collection_threshold:0.6,max_split_size_mb:512",
        env_guard.PYTORCH_ALLOC_CONF_VALUE,
    ]
    assert empty_ov == 0


def test_refine_pass_applies_512mb_allocator_scope_and_gc_collects_per_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import contextlib

    assert env_guard.REFINE_ALLOC_MAX_SPLIT_MB == 512

    setter_calls: list[str] = []
    gc_calls = 0
    empty_cache_during_steps = 0
    in_step_loop = False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(ew, "_sample_driver_used_gb", lambda: 8.0)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: setter_calls.append(s))

    orig_gc = ew.gc.collect

    def _count_gc():
        nonlocal gc_calls
        if in_step_loop:
            gc_calls += 1
        return orig_gc()

    def _count_empty():
        nonlocal empty_cache_during_steps
        if in_step_loop:
            empty_cache_during_steps += 1

    monkeypatch.setattr(ew.gc, "collect", _count_gc)
    monkeypatch.setattr(torch.cuda, "empty_cache", _count_empty)

    @contextlib.contextmanager
    def _fake_upscaler(path, device="cuda", dtype=torch.float16):
        yield lambda lat, size: torch.zeros((1, 24, size[0], size[1], size[2]), dtype=torch.float32)

    monkeypatch.setattr(ew, "load_latent_upscaler", _fake_upscaler)

    class _FakeSched:
        def __init__(self):
            self.timesteps = torch.tensor([500.0, 250.0])
            self.sigmas = torch.tensor([0.5, 0.25, 0.0])

        def set_timesteps(self, steps, denoising_strength=1.0, shift=1.0):
            self.timesteps = torch.linspace(500.0, 100.0, steps)
            self.sigmas = torch.linspace(0.5, 0.1, steps + 1)

        def add_noise(self, orig, noise, ts):
            return orig

    class _FakePipe:
        device = torch.device("cpu")
        in_iteration_models = ["dit"]
        dit = torch.nn.Identity()
        model_fn = None
        imgvid_cond_noise_aug = 0.999
        audio_cond_noise_aug = 0.999

        def __init__(self):
            self.scheduler = _FakeSched()
            self.scheduler_audio = _FakeSched()

        def load_models_to_device(self, names):
            pass

        def unit_runner(self, unit, pipe, shared, posi, nega):
            shared["video_latents"] = torch.zeros((1, 24, 5, 44, 78), dtype=torch.float32)
            shared["audio_latents"] = torch.zeros((16, 1, 8), dtype=torch.float32)
            return shared, posi, nega

        def cfg_guided_model_fn(self, *args, **kwargs):
            nonlocal in_step_loop
            in_step_loop = True
            return (
                torch.zeros((1, 24, 5, 44, 78), dtype=torch.float32),
                torch.zeros((16, 1, 8), dtype=torch.float32),
            )

        def step(self, scheduler, latents, step_i, **kwargs):
            nonlocal in_step_loop
            if step_i == len(scheduler.timesteps) - 1 and scheduler is self.scheduler_audio:
                in_step_loop = False
            return latents

    req = {
        "preset": "refine2x_w4a8_4step",
        "prompt": "scenery",
        "width": 832,
        "height": 480,
        "out_width": 1664,
        "out_height": 960,
        "num_frames": 124,
        "seed": 42,
        "cfg_scale": 1.0,
        "audio_flow_shift": 3.0,
        "tiled_decode": True,
        "tile_size": 256,
        "tile_overlap": 64,
        "paths": {"latent_upscaler": "dummy.safetensors"},
        "refine": {
            "enabled": True,
            "steps": 2,
            "shift": 3.0,
            "strength": 0.3,
            "mid_width": 1248,
            "mid_height": 704,
            "final_width": 1664,
            "final_height": 960,
            "audio_mode": "clean",
        },
    }
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    out = worker._run_refine_pass(
        req=req,
        job_id="refine_scope_test",
        pipe=_FakePipe(),
        offloader=None,
        phase2_units=[object()],
        base_v=torch.zeros((1, 24, 5, 15, 26), dtype=torch.float32),
        base_a=torch.zeros((16, 1, 8), dtype=torch.float32),
        prompt_embeds=torch.zeros((1, 4, 8), dtype=torch.bfloat16),
        text_token_tags=torch.zeros((1, 4), dtype=torch.long),
        neg_prompt_embeds=None,
        neg_text_token_tags=None,
    )
    assert out["video"].shape == (1, 24, 5, 60, 104)
    assert setter_calls == [
        "garbage_collection_threshold:0.6,max_split_size_mb:512",
        env_guard.PYTORCH_ALLOC_CONF_VALUE,
    ]
    assert gc_calls >= 1
    assert empty_cache_during_steps == 0
