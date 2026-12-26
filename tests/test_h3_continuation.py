"""Tests for src/h3_continuation.py (C4/C5 pure-Python continuation & PyAV)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import av
import torch

from src.h3_continuation import (
    DEFAULT_CONTINUATION_SEGMENT_FRAMES,
    PyAVStreamWriter,
    align_frame_count,
    analyze_freeze_tail,
    build_masked_av_continuation,
    decode_audio_with_halo,
    load_segment_latents,
    masked_av_prefix,
    save_segment_latents,
    trim_frozen_tail_frames,
)


def test_align_frame_count():
    assert align_frame_count(5) == 5
    assert align_frame_count(20) == 22
    assert align_frame_count(124) == 124
    assert align_frame_count(125) == 141


def test_39f_masked_av_per_row_timestep():
    # 124 frames = 37 latent steps (2 + 5*7)
    src_v = torch.randn(1, 24, 37, 8, 8)
    tgt_v = torch.zeros_like(src_v)
    # 124 frames @ 24fps = 5.1667s -> ~207 ticks @ 40Hz
    src_a = torch.randn(1, 32, 2, 207)
    tgt_a = torch.zeros_like(src_a)

    res = build_masked_av_continuation(
        tgt_v,
        tgt_a,
        src_v,
        src_a,
        context_frames=39,
        cond_timestep=0.999,
        audio_tail_carryover="Full Previous Tail",
        audio_feather_ticks=0,
    )
    plan = res["plan"]
    assert plan["actual_context_frames"] == 39
    assert plan["context_steps"] == 12  # 2 + 5 * ((39-5)//17)
    # Verify per-row timestep mask pins conditioned rows to 0.999 and others to 1.0
    v_ts = res["video_row_timesteps"]
    assert torch.allclose(v_ts[:12], torch.full((12,), 0.999))
    assert torch.allclose(v_ts[12:], torch.ones(25))
    # Verify denoise mask zeros out conditioned region
    assert (res["video_mask"][:, :, :12] == 0.0).all()
    assert (res["video_mask"][:, :, 12:] == 1.0).all()


def test_analyze_freeze_tail_detects_lock():
    # 40 moving frames followed by 20 identical frozen frames
    moving = torch.rand(40, 64, 64, 3)
    frozen = moving[-1:].repeat(20, 1, 1, 1)
    clip = torch.cat([moving, frozen], dim=0)
    res = analyze_freeze_tail(clip, freeze_hold=12, safety_margin=3)
    assert res["freeze_detected"] is True
    assert res["frozen_tail_frames"] >= 18
    assert res["recommended_end_frame"] < 45


def test_masked_av_prefix_snaps_and_feathers():
    video = torch.arange(17).reshape(1, 1, 17, 1, 1).float()
    audio = torch.arange(93).expand(1, 3, 2, -1).float()
    video_prefix, audio_prefix, mask, plan = masked_av_prefix(
        video, audio, target_video_steps=12, target_audio_steps=65,
        context_frames=39, audio_tail_carryover="Match Video Handover", audio_feather_ticks=4,
    )
    assert plan["actual_context_frames"] == 22
    assert torch.equal(video_prefix, video[:, :, -7:])
    assert torch.equal(audio_prefix, audio[..., -37:])
    assert torch.count_nonzero(mask[..., :-4]) == 0
    assert torch.allclose(mask[0, 0, 0, -4:], torch.tensor([0.1464466, 0.5, 0.8535534, 1.0]))


def test_segment_latent_roundtrip(tmp_path: Path):
    v = torch.randn(1, 24, 12, 4, 4, dtype=torch.bfloat16)
    a = torch.randn(1, 32, 2, 40, dtype=torch.float32)
    save_segment_latents(tmp_path, 2, v, a, {"prompt": "hello"})
    v2, a2, meta = load_segment_latents(tmp_path, 2)
    assert torch.equal(v, v2)
    assert torch.equal(a, a2)
    assert meta["index"] == 2
    assert meta["prompt"] == "hello"


def test_decode_audio_with_halo_256_32():
    # Synthetic deterministic decoder: 800 samples per 40Hz tick (32000 / 40)
    calls = []

    def fake_decode(z: torch.Tensor) -> torch.Tensor:
        calls.append(int(z.shape[-1]))
        # Repeat tick axis to 800 samples/tick
        return z[:, :2, 0, :].repeat_interleave(800, dim=-1).float()

    audio_lat = torch.randn(1, 32, 2, 400)  # 10s > 256 core ticks
    out = decode_audio_with_halo(
        fake_decode, audio_lat, core_ticks=256, halo_ticks=32, sample_rate=32000, crossfade_samples=0
    )
    assert len(calls) == 2
    assert calls[0] == 256 + 32  # trailing halo
    assert calls[1] == 32 + (400 - 256)  # leading halo
    assert out.shape == (1, 2, 400 * 800)


def test_decode_audio_with_halo_crossfade_zero_drift_and_alignment():
    # Encode exact global tick index in audio_lat so decoder emits a sample-accurate ramp.
    # 600 ticks -> 3 chunks (256, 256, 88) at 800 samples/tick = 480,000 samples.
    total_ticks = 600
    spt = 800
    tick_ids = torch.arange(total_ticks, dtype=torch.float32).reshape(1, 1, 1, total_ticks)
    audio_lat = tick_ids.expand(1, 2, 1, total_ticks).clone()
    within_tick = torch.arange(spt, dtype=torch.float32)

    def ramp_decode(z: torch.Tensor) -> torch.Tensor:
        # z: [1, 2, 1, T] -> exact global sample index per tick
        base = z[:, :, 0, :].unsqueeze(-1) * spt  # [1, 2, T, 1]
        return (base + within_tick).reshape(1, 2, -1)

    out = decode_audio_with_halo(
        ramp_decode,
        audio_lat,
        core_ticks=256,
        halo_ticks=32,
        sample_rate=32000,
        crossfade_samples=64,
    )
    expected = torch.arange(total_ticks * spt, dtype=torch.float32).reshape(1, 1, -1).expand(1, 2, -1)
    # Zero sample drift across 2 chunk boundaries
    assert out.shape == (1, 2, total_ticks * spt)
    # Exact timestamp alignment across both crossfade seams
    assert torch.allclose(out, expected, atol=1e-4)

    # Edge case: halo_ticks=0 clamps cleanly without dropping samples
    out_no_halo = decode_audio_with_halo(
        ramp_decode,
        audio_lat,
        core_ticks=256,
        halo_ticks=0,
        sample_rate=32000,
        crossfade_samples=64,
    )
    assert out_no_halo.shape == (1, 2, total_ticks * spt)
    assert torch.allclose(out_no_halo, expected, atol=1e-4)


def test_decode_audio_with_halo_crossfade_smooth_seam():
    # Simulate boundary level mismatch: chunk 0 decodes to 0.0, chunk 1 decodes to 1.0
    call_idx = {"n": 0}

    def mismatched_decode(z: torch.Tensor) -> torch.Tensor:
        val = float(call_idx["n"])
        call_idx["n"] += 1
        return torch.full((1, 2, int(z.shape[-1]) * 800), val, dtype=torch.float32)

    audio_lat = torch.zeros(1, 32, 2, 400)
    out = decode_audio_with_halo(
        mismatched_decode,
        audio_lat,
        core_ticks=256,
        halo_ticks=32,
        sample_rate=32000,
        crossfade_samples=64,
    )
    assert out.shape == (1, 2, 400 * 800)
    seam = 256 * 800
    # Before seam: pure chunk 0 (0.0); after seam+64: pure chunk 1 (1.0)
    assert torch.all(out[..., :seam] == 0.0)
    assert torch.all(out[..., seam + 64 :] == 1.0)
    # Inside 64-sample seam: strictly monotonic raised-cosine transition from 0.0 to 1.0
    ramp = out[0, 0, seam : seam + 64]
    assert float(ramp[0]) == 0.0
    assert float(ramp[-1]) == 1.0
    assert torch.all(ramp[1:] >= ramp[:-1])


def test_pyav_stream_writer_produces_valid_mp4(tmp_path: Path):
    out_mp4 = tmp_path / "stream_test.mp4"
    frames = torch.rand(12, 128, 128, 3, dtype=torch.float32)
    wave = torch.sin(torch.linspace(0, 200, 16000)).unsqueeze(0).repeat(2, 1) * 0.2

    with PyAVStreamWriter(out_mp4, 128, 128, fps=24, audio_sample_rate=32000, audio_channels=2) as w:
        assert w.write_video_chunk(frames) == 12
        assert w.write_audio_chunk(wave) == 16000

    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    with av.open(str(out_mp4)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        assert len(v_streams) == 1
        assert len(a_streams) == 1
        assert v_streams[0].width == 128 and v_streams[0].height == 128


def test_p3_default_continuation_segment_frames_in_sweet_spot():
    assert 90 <= DEFAULT_CONTINUATION_SEGMENT_FRAMES <= 107
    assert DEFAULT_CONTINUATION_SEGMENT_FRAMES == align_frame_count(DEFAULT_CONTINUATION_SEGMENT_FRAMES)
    assert (DEFAULT_CONTINUATION_SEGMENT_FRAMES - 5) % 17 == 0


def test_p3_trim_frozen_tail_frames_trims_and_preserves_motion():
    torch.manual_seed(99)
    # 1. Moving clip with 20 identical frozen tail frames -> automatically trimmed
    moving = torch.rand(40, 64, 64, 3)
    frozen = moving[-1:].repeat(20, 1, 1, 1)
    clip = torch.cat([moving, frozen], dim=0)

    trimmed, report = trim_frozen_tail_frames(clip, enabled=True, freeze_hold=12, safety_margin=3)
    assert report["enabled"] is True
    assert report["freeze_detected"] is True
    assert report["trimmed_frames"] >= 18
    assert trimmed.shape[0] == report["kept_frames"] == 60 - report["trimmed_frames"]
    assert torch.equal(trimmed, clip[: trimmed.shape[0]])

    # 2. Disabled flag preserves all frames untouched
    untouched, rep_off = trim_frozen_tail_frames(clip, enabled=False)
    assert rep_off["enabled"] is False
    assert rep_off["trimmed_frames"] == 0
    assert untouched.shape[0] == 60

    # 3. Purely dynamic moving clip is not trimmed
    dynamic = torch.rand(60, 64, 64, 3)
    kept_dyn, rep_dyn = trim_frozen_tail_frames(dynamic, enabled=True, freeze_hold=12, safety_margin=3)
    assert rep_dyn["freeze_detected"] is False
    assert rep_dyn["trimmed_frames"] == 0
    assert kept_dyn.shape[0] == 60

    # 4. All-frozen clip respects min_keep_frames floor
    all_frozen = torch.ones(30, 32, 32, 3) * 0.5
    floored, rep_floor = trim_frozen_tail_frames(
        all_frozen, enabled=True, freeze_hold=12, safety_margin=3, min_keep_frames=5
    )
    assert rep_floor["freeze_detected"] is True
    assert floored.shape[0] == 5
    assert rep_floor["trimmed_frames"] == 25
