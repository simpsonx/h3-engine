"""Unit tests for the 4-phase mutually-exclusive state machine & release_stage()."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import av  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import src.engine_worker as ew  # noqa: E402


def test_release_stage_exact_order_and_cleanup(monkeypatch):
    events: list[str] = []

    class _FakeHandle:
        def __init__(self, idx: int):
            self.idx = idx

        def remove(self):
            events.append(f"handle_remove_{self.idx}")

    class _FakeDiskMap:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
            events.append("disk_map_close")

    class _FakeAdapter:
        def __init__(self):
            self.deltas = {"block0": {"weight": torch.ones(4, 4)}}
            self._attached_stats = {"attached_modules": 1}
            self._handles = [_FakeHandle(99)]

        def detach(self):
            events.append("adapter_detach")
            n = len(self._handles)
            for h in self._handles:
                h.remove()
            self._handles.clear()
            return n

    class _AutoWrappedLike(nn.Module):
        """Mimics DiffSynth AutoWrappedModule whose __getattr__ redirects to .module."""

        def __init__(self, inner: nn.Module, dm: _FakeDiskMap):
            super().__init__()
            self.module = inner
            self.disk_map = dm
            self.lora_A_weights = [torch.ones(2, 2)]
            self.lora_B_weights = [torch.ones(2, 2)]

        def __getattr__(self, name):
            if name in self.__dict__ or name == "module":
                return super().__getattr__(name)
            return getattr(self.module, name)

    dm = _FakeDiskMap()
    inner = nn.Linear(4, 4)
    wrapped = _AutoWrappedLike(inner, dm)
    fake_pipe = SimpleNamespace(
        text_encoder=None,
        dit=wrapped,
        video_vae=None,
        audio_vae=None,
        controlnet=None,
        pi_h3_dwd=None,
        processor=object(),
        tokenizer=object(),
    )
    adapter = _FakeAdapter()
    handles = [_FakeHandle(1), _FakeHandle(2)]
    objs = [adapter, fake_pipe]

    orig_gc = ew.gc.collect
    gc_calls = {"n": 0}

    def _spy_gc():
        gc_calls["n"] += 1
        events.append(f"gc_{gc_calls['n']}")
        return orig_gc()

    empty_cache_calls = {"n": 0}

    def _spy_empty_cache():
        empty_cache_calls["n"] += 1
        events.append("empty_cache")

    monkeypatch.setattr(ew.gc, "collect", _spy_gc)
    if torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "empty_cache", _spy_empty_cache)

    diag = ew.release_stage(handles, objs, min_free_ram_gb=None, stage_name="unit_test")

    # Handles & objs lists emptied
    assert handles == []
    assert objs == []
    # Adapter detached & deltas cleared
    assert adapter.deltas == {}
    assert adapter._attached_stats == {}
    # Pipeline attrs nulled
    assert fake_pipe.dit is None
    assert fake_pipe.processor is None
    assert fake_pipe.tokenizer is None
    # DiskMap closed and LoRA lists cleared without hitting AutoWrapped.__getattr__
    assert dm.closed is True
    assert wrapped.__dict__["disk_map"] is None
    assert wrapped.__dict__["lora_A_weights"] == []
    assert wrapped.__dict__["lora_B_weights"] == []
    assert wrapped._modules == {}
    # Exact sequence check
    assert events.index("handle_remove_1") < events.index("adapter_detach")
    assert events.index("handle_remove_2") < events.index("adapter_detach")
    assert events.index("adapter_detach") < events.index("disk_map_close")
    assert events.index("disk_map_close") < events.index("gc_1")
    assert events.index("gc_1") < events.index("gc_2")
    if torch.cuda.is_available():
        assert empty_cache_calls["n"] == 1
        assert events.index("gc_2") < events.index("empty_cache")
    assert diag["handles_removed"] == 3
    assert diag["disk_maps_closed"] == 1
    assert diag["free_ram_gb"] > 0


def test_release_stage_raises_insufficient_ram_error():
    with pytest.raises(ew.InsufficientRAMError, match="RAM check FAILED"):
        ew.release_stage([], [], min_free_ram_gb=9999.0, stage_name="oom_guard_test")


def test_video_only_writer_and_zero_reencode_mux(tmp_path: Path):
    temp_mp4 = tmp_path / "temp_video.mp4"
    out_mp4 = tmp_path / "final.mp4"
    frames = torch.rand(24, 128, 128, 3, dtype=torch.float32)

    with ew._PyAVVideoOnlyWriter(temp_mp4, 128, 128, fps=24) as w:
        assert w.write_video_chunk(frames) == 24

    def _fake_decode(seg_idx: int) -> torch.Tensor:
        t = torch.linspace(0, 100 * (seg_idx + 1), 16000)
        return torch.sin(t).unsqueeze(0).repeat(2, 1) * 0.2

    stats = ew._mux_audio_onto_video_mp4(
        temp_mp4,
        out_mp4,
        _fake_decode,
        segments=2,
        audio_sample_rate=32000,
        audio_channels=2,
    )
    assert stats["video_packets_copied"] >= 24
    assert stats["total_audio_samples"] == 32000
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    with av.open(str(out_mp4)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        assert len(v_streams) == 1
        assert len(a_streams) == 1
        decoded_frames = sum(1 for _ in container.decode(video=0))
        assert decoded_frames == 24
        assert a_streams[0].codec_context.sample_rate == 32000


def test_run_job_sync_strict_four_phase_ordering(tmp_path: Path, monkeypatch):
    call_order: list[str] = []
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)

    def _p0(jobs):
        call_order.append("phase0")
        for item in jobs:
            item.state.phase0_ok = True
            item.state.phase_metrics["phase0"] = {
                "skipped": False,
                "elapsed_s": 0.1,
                "job_elapsed_s": 0.1,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 22.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 22.0}}

    def _p1(jobs):
        call_order.append("phase1")
        for item in jobs:
            item.state.phase1_ok = True
            item.state.phase_metrics["phase1"] = {
                "elapsed_s": 0.2,
                "job_elapsed_s": 0.2,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 21.5,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 21.5}}

    def _p2(jobs):
        call_order.append("phase2")
        for item in jobs:
            item.state.phase2_ok = True
            item.state.phase_metrics["phase2"] = {
                "lora_stats": {"attached": 208},
                "dope_ref_stats": {},
                "dit_layer_states": {"pinned_layers": 100, "streamed_layers": 200, "offloaded_layers": 0, "total_wrapped": 300},
                "step_times_s": [1.0, 0.5],
                "steady_step_s": 0.5,
                "vram_driver_peak_gb": 12.1,
                "elapsed_s": 0.3,
                "job_elapsed_s": 0.3,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 19.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 19.0}}

    def _p3a(jobs):
        call_order.append("phase3a")
        for item in jobs:
            item.state.phase3a_ok = True
            item.state.phase_metrics["phase3a"] = {
                "total_frames_written": 39,
                "total_freeze_trimmed_frames": 0,
                "per_segment_trimmed_frames": {},
                "freeze_trim_reports": [],
                "vae_mode": "full_fp16",
                "elapsed_s": 0.4,
                "job_elapsed_s": 0.4,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 20.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 20.0}}

    def _p3b(jobs):
        call_order.append("phase3b")
        for item in jobs:
            item.state.phase3b_ok = True
            item.state.phase_metrics["phase3b"] = {
                "video_packets_copied": 39,
                "total_audio_samples": 52000,
                "output_path": str(item.output_path),
                "elapsed_s": 0.5,
                "job_elapsed_s": 0.5,
                "bucket_load_s": 0.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 21.0}}

    monkeypatch.setattr(worker, "_run_phase0_encode_conditions_batch", _p0)
    monkeypatch.setattr(worker, "_run_phase1_text_encode_batch", _p1)
    monkeypatch.setattr(worker, "_run_phase2_dit_sample_batch", _p2)
    monkeypatch.setattr(worker, "_run_phase3a_video_decode_batch", _p3a)
    monkeypatch.setattr(worker, "_run_phase3b_audio_decode_and_mux_batch", _p3b)

    res = worker.run_job_sync(
        {
            "preset": "prod_8step_v12_768p",
            "vram_limit_gb": 12.0,
            "segments": 2,
            "first_frame": "dummy.png",
            "paths": {
                "dit": "dit.safetensors",
                "text_encoder": "te.safetensors",
                "processor": "proc",
                "video_vae": "vvae.safetensors",
                "audio_vae": "avae.safetensors",
            },
        },
        job_id="test_order",
    )
    assert call_order == ["phase0", "phase1", "phase2", "phase3a", "phase3b"]
    assert res["status"] == "completed"
    assert res["phase1_post_free_ram_gb"] == 21.5
    assert res["phase2_post_free_ram_gb"] == 19.0
    assert res["phase3a_post_free_ram_gb"] == 20.0
    assert res["phase3b_video_packets"] == 39


def test_dual_tier_vae_routing_phase0_always_fp16(tmp_path: Path, monkeypatch):
    paths = {
        "video_vae": "models/vae/minimax_h3_video_vae_fp16.safetensors",
        "video_vae_int8": "models/vae/minimax_h3_video_vae_int8_convrot.safetensors",
    }

    # Phase 3A routing: fast_w4a8_4step uses INT8 ConvRot Video VAE
    p_int8, use_int8, mode = ew._select_phase3a_video_vae(
        {"preset": "fast_w4a8_4step", "vae": "int8_convrot", "paths": paths}
    )
    assert p_int8 == paths["video_vae_int8"]
    assert use_int8 is True
    assert mode == "int8_convrot"

    # Phase 3A routing: prod_8step_v12_768p stays on full FP16
    p_fp16, use_int8_hq, mode_hq = ew._select_phase3a_video_vae(
        {"preset": "prod_8step_v12_768p", "vae": "full_fp16", "paths": paths}
    )
    assert p_fp16 == paths["video_vae"]
    assert use_int8_hq is False
    assert mode_hq == "full_fp16"

    # Phase 3A routing is strictly property-based (req["vae"]), with no preset-name hardcoding
    p_close, use_int8_close, mode_close = ew._select_phase3a_video_vae(
        {"preset": "closeup_fullvae_8step", "vae": "full_fp16", "paths": paths}
    )
    assert p_close == paths["video_vae"]
    assert use_int8_close is False
    assert mode_close == "full_fp16"

    p_override, use_int8_ov, mode_ov = ew._select_phase3a_video_vae(
        {"preset": "closeup_fullvae_8step", "vae": "int8_convrot", "paths": paths}
    )
    assert p_override == paths["video_vae_int8"]
    assert use_int8_ov is True
    assert mode_ov == "int8_convrot"

    # Missing video_vae_int8 path raises ValueError when int8_convrot is requested
    with pytest.raises(ValueError, match="video_vae_int8"):
        ew._select_phase3a_video_vae(
            {"preset": "fast_w4a8_4step", "vae": "int8_convrot", "paths": {"video_vae": paths["video_vae"]}}
        )

    # Phase 0 image conditioning encoding ALWAYS loads full FP16 Video VAE (quantize_int8=False)
    # even when the preset's Phase 3A uses vae='int8_convrot'.
    from PIL import Image

    dummy_img = tmp_path / "first.png"
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(dummy_img)

    captured: dict[str, object] = {}

    class _StopAfterVaeLoad(RuntimeError):
        pass

    def _spy_load_comfy_vae(vae_kind, path, vram_config, *, vram_limit=None, quantize_int8=False):
        captured["vae_kind"] = vae_kind
        captured["path"] = str(path)
        captured["quantize_int8"] = quantize_int8
        raise _StopAfterVaeLoad("captured")

    monkeypatch.setattr(ew, "_load_comfy_vae", _spy_load_comfy_vae)
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    worker.PHASE1_MIN_FREE_RAM_GB = 0.0
    req = {
        "preset": "fast_w4a8_4step",
        "vae": "int8_convrot",
        "vram_limit_gb": 12.0,
        "height": 480,
        "width": 832,
        "num_frames": 124,
        "seed": 42,
        "first_frame": str(dummy_img),
        "last_frame": None,
        "ref_image": None,
        "paths": paths,
    }
    item = worker.scheduler.build_items([req], job_ids=["test_p0_fp16"])[0]
    p0_res = worker._run_phase0_encode_conditions_batch([item])
    assert p0_res["failed"] == 1
    assert item.is_failed

    assert captured == {
        "vae_kind": "video",
        "path": paths["video_vae"],
        "quantize_int8": False,
    }


def test_p3_phase3a_freeze_trim_propagates_to_phase3b_and_payload(tmp_path: Path, monkeypatch):
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    received_trimmed: dict[str, object] = {}

    def _p1(jobs):
        for item in jobs:
            item.state.phase1_ok = True
            item.state.phase_metrics["phase1"] = {
                "elapsed_s": 0.1,
                "job_elapsed_s": 0.1,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 22.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 22.0}}

    def _p2(jobs):
        for item in jobs:
            item.state.phase2_ok = True
            item.state.phase_metrics["phase2"] = {
                "lora_stats": {},
                "dope_ref_stats": {},
                "compile_stats": {"compile_dit": True, "graph_breaks": 0},
                "dit_layer_states": {},
                "step_times_s": [1.0, 0.8],
                "steady_step_s": 0.8,
                "vram_driver_peak_gb": 11.2,
                "elapsed_s": 0.2,
                "job_elapsed_s": 0.2,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 20.5,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 20.5}}

    def _p3a(jobs):
        for item in jobs:
            item.state.phase3a_ok = True
            item.state.phase_metrics["phase3a"] = {
                "total_frames_written": 90,
                "total_freeze_trimmed_frames": 17,
                "per_segment_trimmed_frames": {"0": 17},
                "freeze_trim_reports": [{"segment": 0, "freeze_detected": True, "trimmed_frames": 17}],
                "vae_mode": "full_fp16",
                "elapsed_s": 0.3,
                "job_elapsed_s": 0.3,
                "bucket_load_s": 0.0,
                "post_free_ram_gb": 21.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 21.0}}

    def _p3b(jobs):
        for item in jobs:
            received_trimmed["map"] = item.get_per_segment_trimmed_frames()
            item.state.phase3b_ok = True
            item.state.phase_metrics["phase3b"] = {
                "video_packets_copied": 90,
                "total_audio_samples": 120000,
                "output_path": str(item.output_path),
                "elapsed_s": 0.2,
                "job_elapsed_s": 0.2,
                "bucket_load_s": 0.0,
            }
            item.state.save_atomic(item.state_path)
        return {"succeeded": len(jobs), "failed": 0, "release_diag": {"free_ram_gb": 21.5}}

    monkeypatch.setattr(worker, "_run_phase1_text_encode_batch", _p1)
    monkeypatch.setattr(worker, "_run_phase2_dit_sample_batch", _p2)
    monkeypatch.setattr(worker, "_run_phase3a_video_decode_batch", _p3a)
    monkeypatch.setattr(worker, "_run_phase3b_audio_decode_and_mux_batch", _p3b)

    res = worker.run_job_sync(
        {
            "preset": "long_continue_8step_v12",
            "vram_limit_gb": 12.0,
            "segments": 1,
            "paths": {
                "dit": "dit.safetensors",
                "text_encoder": "te.safetensors",
                "processor": "proc",
                "video_vae": "vvae.safetensors",
                "audio_vae": "avae.safetensors",
            },
        },
        job_id="test_p3_trim",
    )
    assert received_trimmed["map"] == {0: 17}
    assert res["phase3a_freeze_trimmed_frames"] == 17
    assert res["compile_stats"]["graph_breaks"] == 0
