"""Stage 4 unit tests: Latent Upscaler, validator refine rules, audio lock, suspend/resume & state machine."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import src.engine_worker as ew  # noqa: E402
import src.latent_upscaler as lu  # noqa: E402
import src.validator as validator  # noqa: E402
from src.async_offload import PinnedAsyncBlockOffloader  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Latent Upscaler: slabbing exactness, shapes, validation & memory release
# ---------------------------------------------------------------------------


def test_latent_upscaler_slab_exactness_and_shape():
    """Clip-wide GroupNorm makes SLAB=16 vs slab=3 numerically identical on synthetic weights."""
    torch.manual_seed(0)
    model = lu.MiniMaxH3LatentUpscaler(
        in_channels=24, channels=32, in_blocks=2, out_blocks=2, temporal_kernel=5
    ).eval()
    x = torch.randn(1, 24, 9, 6, 8, dtype=torch.float32)

    y_full = model(x, (9, 9, 12), slab=lu.SLAB)
    y_slab = model(x, (9, 9, 12), slab=3)

    assert y_full.shape == (1, 24, 9, 9, 12)
    assert y_full.dtype == x.dtype
    assert torch.isfinite(y_full).all()
    assert torch.allclose(y_full, y_slab, atol=1e-4, rtol=1e-4)

    # Reject temporal resize and invalid channel counts
    with pytest.raises(ValueError, match="Temporal resize"):
        model(x, (10, 9, 12))
    with pytest.raises(ValueError, match="Expected latent"):
        model(torch.randn(1, 16, 9, 6, 8), (9, 9, 12))


def test_latent_upscaler_auto_slab_scales_with_spatial_size():
    s_small = lu.auto_slab(512, 30, 52, itemsize=2)
    s_large = lu.auto_slab(512, 60, 104, itemsize=2)
    assert 4 <= s_large <= s_small <= lu.SLAB
    assert s_small == lu.SLAB
    assert s_large < lu.SLAB


def test_latent_upscaler_context_manager_releases_parameters_even_on_error(tmp_path: Path):
    """load_latent_upscaler() must sever all weights and release VRAM on both normal and error exit."""
    from safetensors.torch import save_file

    model_src = lu.MiniMaxH3LatentUpscaler(
        in_channels=24, channels=32, in_blocks=2, out_blocks=2, temporal_kernel=3
    )
    ckpt = tmp_path / "tiny_upscaler.safetensors"
    save_file(model_src.state_dict(), str(ckpt))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    held: list[nn.Module] = []
    with lu.load_latent_upscaler(ckpt, device=device, dtype=dtype) as up:
        held.append(up)
        assert up.channels == 32
        assert len(up.in_blocks) == 3  # 2 ResBlock + 1 TemporalConv (i=0)
        y = lu.upscale_latent(up, torch.randn(1, 24, 5, 4, 6), (5, 6, 9))
        assert y.shape == (1, 24, 5, 6, 9)
        del y

    # All parameter / buffer dicts must be severed after exiting the context
    assert all(len(m._parameters) == 0 and len(m._buffers) == 0 for m in held[0].modules())

    # Error path must also release cleanly
    held_err: list[nn.Module] = []
    with pytest.raises(RuntimeError, match="boom"):
        with lu.load_latent_upscaler(ckpt, device=device, dtype=dtype) as up:
            held_err.append(up)
            raise RuntimeError("boom")
    assert all(len(m._parameters) == 0 and len(m._buffers) == 0 for m in held_err[0].modules())

    if torch.cuda.is_available():
        assert torch.cuda.memory_allocated() / (1024 ** 3) <= 0.1


# ---------------------------------------------------------------------------
# 2. Validator: Stage 4 refine resolution/area/segments=1 & zero regression
# ---------------------------------------------------------------------------


def test_validator_refine2x_defaults_and_mode_a():
    r_b = validator.validate_request(
        {
            "preset": "refine2x_w4a8_4step",
            "prompt": "Portrait closeup",
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert r_b["ok"] is True, r_b["errors"]
    norm = r_b["normalized"]
    assert norm["out_width"] == 1664
    assert norm["out_height"] == 960
    assert norm["refine"]["enabled"] is True
    assert norm["refine"]["steps"] == 3
    assert norm["refine"]["mid_width"] == 1248
    assert norm["refine"]["mid_height"] == 704
    assert norm["refine"]["final_width"] == 1664
    assert norm["refine"]["final_height"] == 960
    assert norm["refine"]["audio_mode"] == "clean"
    assert norm["paths"]["latent_upscaler"].endswith("minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors")

    # Mode A (steps=0 pure latent upscale)
    r_a = validator.validate_request(
        {
            "preset": "refine2x_w4a8_4step",
            "prompt": "Portrait closeup",
            "refine_steps": 0,
        },
        skip_gpu_guard=True,
    )
    assert r_a["ok"] is True, r_a["errors"]
    assert r_a["normalized"]["refine"]["steps"] == 0
    assert r_a["normalized"]["out_width"] == 1664
    assert r_a["normalized"]["out_height"] == 960

    # Explicit descending sigmas
    r_sig = validator.validate_request(
        {
            "preset": "refine2x_w4a8_4step",
            "prompt": "Portrait closeup",
            "refine_steps": 3,
            "refine_sigmas": [0.55, 0.35, 0.15],
        },
        skip_gpu_guard=True,
    )
    assert r_sig["ok"] is True, r_sig["errors"]
    assert r_sig["normalized"]["refine"]["sigmas"] == [0.55, 0.35, 0.15]


def test_validator_refine_guardrails_and_normal_presets_unrelaxed():
    # Normal presets must NOT allow refine_enabled=True or oversized base resolutions
    for pname in (
        "prod_8step_v12_768p",
        "ref_dope_8step_v12_768p",
        "long_continue_8step_v12",
        "closeup_fullvae_8step",
        "fast_w4a8_4step",
    ):
        r_ref = validator.validate_request(
            {"preset": pname, "prompt": "test", "refine_enabled": True},
            skip_gpu_guard=True,
        )
        assert r_ref["ok"] is False
        assert any("refine_supported=false" in e for e in r_ref["errors"])

        r_big = validator.validate_request(
            {"preset": pname, "prompt": "test", "width": 1664, "height": 960},
            skip_gpu_guard=True,
        )
        assert r_big["ok"] is False
        assert any("max allowed area" in e for e in r_big["errors"])

    # segments > 1 rejected in refine prototype
    r_seg = validator.validate_request(
        {"preset": "refine2x_w4a8_4step", "prompt": "test", "segments": 2},
        skip_gpu_guard=True,
    )
    assert r_seg["ok"] is False
    assert any("segments=1" in e for e in r_seg["errors"])

    # >124f rejected in refine prototype
    r_243 = validator.validate_request(
        {"preset": "refine2x_w4a8_4step", "prompt": "test", "num_frames": 243},
        skip_gpu_guard=True,
    )
    assert r_243["ok"] is False
    assert any("refine_max_frames" in e for e in r_243["errors"])

    # Condition image rejected in refine prototype
    r_cond = validator.validate_request(
        {"preset": "refine2x_w4a8_4step", "prompt": "test", "first_frame": "G:/nonexistent.png"},
        skip_gpu_guard=True,
    )
    assert r_cond["ok"] is False
    assert any("conditioning" in e for e in r_cond["errors"])

    # 2nd-pass resolution exceeding max_area_px (1024x704 * 1.5 = 1536x1056 > 768*1344) rejected
    r_area = validator.validate_request(
        {"preset": "refine2x_w4a8_4step", "prompt": "test", "width": 1024, "height": 704},
        skip_gpu_guard=True,
    )
    assert r_area["ok"] is False
    assert any("2nd-pass resolution" in e for e in r_area["errors"])

    # Bad sigmas (non-descending / wrong length) rejected
    r_bad_sig = validator.validate_request(
        {
            "preset": "refine2x_w4a8_4step",
            "prompt": "test",
            "refine_steps": 3,
            "refine_sigmas": [0.3, 0.5, 0.1],
        },
        skip_gpu_guard=True,
    )
    assert r_bad_sig["ok"] is False
    assert any("strictly descending" in e for e in r_bad_sig["errors"])


# ---------------------------------------------------------------------------
# 3. Audio lock, sigmas, Phase 3A chunking, suspend/resume & refine state machine
# ---------------------------------------------------------------------------


def test_lock_audio_inputs_and_apply_refine_sigmas():
    base_a = torch.randn(16, 1, 24)
    noise_a = torch.randn(16, 1, 24)
    inputs_clean = {"audio_latents": noise_a.clone()}
    ret = ew.lock_audio_inputs(inputs_clean, base_a, mode="clean")

    assert torch.equal(ret, base_a)
    assert torch.equal(inputs_clean["input_latents_audio"], base_a)
    assert torch.equal(inputs_clean["audio_latents"], base_a)
    assert inputs_clean["denoise_mask_audio"].shape == (16, 1, 24)
    assert float(inputs_clean["denoise_mask_audio"].abs().max().item()) == 0.0

    # Consistent mode noises audio to t0 while still locking denoise_mask_audio=0
    inputs_cons = {"audio_latents": noise_a.clone()}
    ew.lock_audio_inputs(
        inputs_cons,
        base_a,
        mode="consistent",
        add_noise=lambda x, n, t: (1.0 - t / 1000.0) * x + (t / 1000.0) * n,
        timestep=torch.tensor(500.0),
    )
    assert float(inputs_cons["denoise_mask_audio"].abs().max().item()) == 0.0
    assert torch.allclose(inputs_cons["audio_latents"], 0.5 * base_a + 0.5 * noise_a, atol=1e-5)

    # Explicit sigma schedule override
    sched = SimpleNamespace(sigmas=torch.tensor([1.0], dtype=torch.float32), num_train_timesteps=1000)
    ew.apply_refine_sigmas(sched, [0.55, 0.35, 0.15])
    assert torch.allclose(sched.sigmas, torch.tensor([0.55, 0.35, 0.15]))
    assert torch.allclose(sched.timesteps, torch.tensor([550.0, 350.0, 150.0]))


def test_phase3a_chunking_bounds_large_outputs_only():
    # Standard presets unchanged
    assert ew.phase3a_chunk_latent_steps(832, 480) == 37
    assert ew.phase3a_tile_decode_batch_size(832, 480) == 32
    assert ew.phase3a_chunk_latent_steps(1344, 768) == 37
    assert ew.phase3a_tile_decode_batch_size(1344, 768) == 32
    # 2x output (>768x1344) switches to 12-step (5k+2 aligned) & tile batch 8
    c = ew.phase3a_chunk_latent_steps(1664, 960)
    assert c == 12
    assert (c - 2) % 5 == 0
    assert ew.phase3a_tile_decode_batch_size(1664, 960) == 8


def test_pinned_offloader_suspend_resume_roundtrip():
    class _ToyBlock(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.fc = nn.Linear(d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    class _ToyDiT(nn.Module):
        def __init__(self, d: int = 32, n: int = 4):
            super().__init__()
            self.stem = nn.Linear(d, d)
            self.blocks = nn.ModuleList([_ToyBlock(d) for _ in range(n)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(x)
            for b in self.blocks:
                h = b(h)
            return h

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    dit = _ToyDiT().eval()
    x = torch.randn(2, 32, device=dev)

    offloader = PinnedAsyncBlockOffloader(
        dit, device=dev, resident_vram_gb=0.0, offload_token_refiner=False, pin_memory=(dev == "cuda")
    )
    offloader.attach()
    with torch.no_grad():
        y_before = dit(x).clone()

    s_stats = offloader.suspend_gpu()
    assert offloader.is_suspended is True
    assert s_stats["suspended"] is True
    assert len(offloader._block_slots) == 0
    if dev == "cuda":
        assert all(p.device.type == "cpu" for p in dit.parameters())

    r_stats = offloader.resume_gpu()
    assert offloader.is_suspended is False
    assert r_stats["suspended"] is False
    with torch.no_grad():
        y_after = dit(x).clone()
    assert torch.allclose(y_before, y_after, atol=1e-5)

    # Also verify detach() works safely while suspended (Mode A / final upscale path)
    offloader.suspend_gpu()
    assert offloader.is_suspended is True
    offloader.detach()
    assert offloader.is_attached is False
    assert offloader.is_suspended is False


def test_refine_pass_state_machine_order_and_audio_lock(monkeypatch, tmp_path: Path):
    """Verify exact suspend -> upscale -> resume -> partial denoise (audio mask=0) -> suspend -> upscale order."""
    events: list[str] = []

    class _FakeScheduler:
        num_train_timesteps = 1000

        def __init__(self):
            self.sigmas = torch.tensor([0.5, 0.25], dtype=torch.float32)
            self.timesteps = self.sigmas * 1000.0

        def set_timesteps(self, steps: int, denoising_strength: float = 1.0, shift: float = 3.0):
            s = torch.linspace(denoising_strength, denoising_strength / max(steps, 1), steps)
            self.sigmas = s
            self.timesteps = s * 1000.0

        def add_noise(self, orig: torch.Tensor, noise: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
            sig = ts / 1000.0
            return (1.0 - sig) * orig + sig * noise

    class _FakePipe:
        device = "cpu"
        in_iteration_models = ("dit",)
        imgvid_cond_noise_aug = 0.999
        audio_cond_noise_aug = 1.0
        dit = object()

        def __init__(self):
            self.scheduler = _FakeScheduler()
            self.scheduler_audio = _FakeScheduler()
            self.observed_audio_masks: list[float] = []
            self.observed_audio_ts: list[float] = []

        def unit_runner(self, unit, pipe, shared, posi, nega):
            shared["video_latents"] = torch.randn(1, 24, 7, shared["height"] // 16, shared["width"] // 16)
            shared["audio_latents"] = torch.randn(16, 1, 20)
            return shared, posi, nega

        def cfg_guided_model_fn(self, model_fn, cfg_scale, shared, posi, nega, **kwargs):
            events.append(f"denoise_t={round(float(kwargs['timestep_video'].item()), 1)}")
            self.observed_audio_masks.append(float(shared["denoise_mask_audio"].abs().max().item()))
            self.observed_audio_ts.append(float(kwargs["timestep_audio"].item()))
            return torch.zeros_like(shared["video_latents"]), torch.ones_like(shared["audio_latents"])

        def model_fn(self, *args, **kwargs):
            raise NotImplementedError

        def step(self, sched, latents, step_i, noise_pred, inpaint_mask=None, input_latents=None):
            if inpaint_mask is not None and input_latents is not None:
                return latents * inpaint_mask + input_latents * (1.0 - inpaint_mask)
            return latents - 0.1 * noise_pred

    @contextlib.contextmanager
    def _fake_load_upscaler(path, *, device="cpu", dtype=torch.float32):
        events.append("upscaler_load")

        def _call(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
            events.append(f"upscaler_run_{size[1]}x{size[2]}")
            return torch.nn.functional.interpolate(x.float(), size=size, mode="trilinear", align_corners=False)

        try:
            yield _call
        finally:
            events.append("upscaler_release")

    monkeypatch.setattr(ew, "load_latent_upscaler", _fake_load_upscaler)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    monkeypatch.setattr(
        ew.H3EngineWorker,
        "_suspend_dit",
        staticmethod(lambda pipe, offloader: events.append("suspend_dit") or {"suspended": True}),
    )
    monkeypatch.setattr(
        ew.H3EngineWorker,
        "_resume_dit",
        staticmethod(lambda pipe, offloader: events.append("resume_dit") or {"suspended": False}),
    )

    base_v = torch.randn(1, 24, 7, 30, 52)
    base_a = torch.randn(16, 1, 20)
    req_b = {
        "preset": "refine2x_w4a8_4step",
        "prompt": "test",
        "width": 832,
        "height": 480,
        "out_width": 1664,
        "out_height": 960,
        "num_frames": 22,
        "seed": 42,
        "cfg_scale": 1.0,
        "audio_flow_shift": 3.0,
        "tiled_decode": True,
        "tile_size": 256,
        "tile_overlap": 64,
        "paths": {"latent_upscaler": "dummy.safetensors"},
        "refine": {
            "enabled": True,
            "scale": 1.5,
            "steps": 2,
            "shift": 3.0,
            "strength": 0.3,
            "sigmas": [0.5, 0.25],
            "final_scale": 2.0,
            "audio_mode": "clean",
            "mid_width": 1248,
            "mid_height": 704,
            "final_width": 1664,
            "final_height": 960,
        },
    }

    pipe_b = _FakePipe()
    out_b = worker._run_refine_pass(
        req=req_b,
        job_id="job_b",
        pipe=pipe_b,
        offloader=None,
        phase2_units=[object()],
        base_v=base_v,
        base_a=base_a,
        prompt_embeds=torch.zeros(1, 4, 8),
        text_token_tags=torch.zeros(1, 4, dtype=torch.long),
        neg_prompt_embeds=None,
        neg_text_token_tags=None,
    )
    assert out_b["video"].shape == (1, 24, 7, 60, 104)
    assert torch.equal(out_b["audio"], base_a)
    assert pipe_b.observed_audio_masks == [0.0, 0.0]
    assert pipe_b.observed_audio_ts == [0.0, 0.0]
    assert events == [
        "suspend_dit",
        "upscaler_load",
        "upscaler_run_44x78",
        "upscaler_release",
        "resume_dit",
        "denoise_t=500.0",
        "denoise_t=250.0",
        "suspend_dit",
        "upscaler_load",
        "upscaler_run_60x104",
        "upscaler_release",
    ]

    # Mode A (steps=0): single suspend -> upscale -> release, zero denoise, zero unnecessary resume
    events.clear()
    req_a = {**req_b, "refine": {**req_b["refine"], "steps": 0, "mid_width": 1664, "mid_height": 960}}
    out_a = worker._run_refine_pass(
        req=req_a,
        job_id="job_a",
        pipe=_FakePipe(),
        offloader=None,
        phase2_units=[object()],
        base_v=base_v,
        base_a=base_a,
        prompt_embeds=torch.zeros(1, 4, 8),
        text_token_tags=torch.zeros(1, 4, dtype=torch.long),
        neg_prompt_embeds=None,
        neg_text_token_tags=None,
    )
    assert out_a["video"].shape == (1, 24, 7, 60, 104)
    assert torch.equal(out_a["audio"], base_a)
    assert events == [
        "suspend_dit",
        "upscaler_load",
        "upscaler_run_60x104",
        "upscaler_release",
    ]
