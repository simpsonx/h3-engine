"""Pure-Python MiniMax H3 long-video continuation, freeze detection and audio halo.

Zero ComfyUI dependencies. Implements Phase 3A C4/C5 contracts from:
- PrefixStream (39f phase-aligned Masked AV, BigVGAN 256+32 audio halo)
- Herrgott (final-frame lock / freeze-tail detection)
- Per-row timestep masking (conditioned rows pinned at t=0.999)
- Segment latent persistence
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from src.h3_grid import AUDIO_HZ, FPS, FRAME_PER_TOKEN, align_frame_count, video_latent_steps
from src.h3_media import PyAVStreamWriter, encode_audio_array, frames_to_rgb_u8, waveform_to_f32_array

MASKED_AV_CONTEXTS = tuple(range(5, 193, 17))
DEFAULT_CONTEXT_FRAMES = 39
# P3 continuation sweet spot: 107f (17*6 + 5, within 90f-107f H3-aligned tier)
# yields +68 net new frames/segment after 39f overlap (63.6% efficiency vs 30.4% at 56f).
DEFAULT_CONTINUATION_SEGMENT_FRAMES = align_frame_count(107)
DEFAULT_COND_TIMESTEP = 0.999
DEFAULT_AUDIO_CHUNK_CORE_TICKS = 256
DEFAULT_AUDIO_CHUNK_HALO_TICKS = 32


# ---------------------------------------------------------------------------
# H3 17k+5 video grid & 40 Hz audio grid helpers
# ---------------------------------------------------------------------------


def latent_boundaries(video_latent_t: int, start_step: int = 0) -> list[int]:
    """Return exclusive pixel-frame boundaries for an H3 video latent."""
    boundaries = [0]
    for step in range(int(video_latent_t)):
        boundaries.append(boundaries[-1] + FRAME_PER_TOKEN[(start_step + step) % 5])
    return boundaries


def snap_masked_av_context_length(requested: int, available: int, target_frames: int) -> int:
    """Snap down to a canonical 17k+5 video context that leaves new frames to generate."""
    cap = min(int(requested), int(available), int(target_frames) - 1)
    if cap < 5:
        raise ValueError(
            "Native Masked AV needs at least 5 source frames and a target longer than 5 frames"
        )
    return 5 + ((cap - 5) // 17) * 17


def masked_av_tail_slice(
    video_latent_t: int,
    context_frames: int,
    target_video_t: int,
    source_start_step: int = 0,
) -> dict[str, int]:
    """Select the latest phase-aligned canonical source tail for a target masked prefix."""
    source_boundaries = latent_boundaries(video_latent_t, source_start_step)
    target_frames = latent_boundaries(target_video_t)[-1]
    previous_frames = source_boundaries[-1]
    frames = snap_masked_av_context_length(context_frames, previous_frames, target_frames)
    context_steps = video_latent_steps(frames)

    end_t = None
    for candidate in range(int(video_latent_t), context_steps - 1, -1):
        start_t = candidate - context_steps
        if (source_start_step + candidate) % 5 == 2 and (source_start_step + start_t) % 5 == 0:
            end_t = candidate
            break
    if end_t is None:
        raise ValueError("Source latent has no phase-aligned Native Masked AV tail")

    start_t = end_t - context_steps
    source_start_frame = source_boundaries[start_t]
    source_end_frame = source_boundaries[end_t]
    if source_end_frame - source_start_frame != frames:
        raise RuntimeError("Internal Native Masked AV source geometry mismatch")

    return {
        "start_t": start_t,
        "end_t": end_t,
        "context_steps": context_steps,
        "actual_context_frames": frames,
        "source_start_frame": source_start_frame,
        "source_end_frame": source_end_frame,
        "previous_frame_count": previous_frames,
        "ignored_tail_frames": previous_frames - source_end_frame,
    }


def build_masked_av_continuation(
    target_video: torch.Tensor,
    target_audio: torch.Tensor,
    source_video: torch.Tensor,
    source_audio: torch.Tensor,
    *,
    context_frames: int = DEFAULT_CONTEXT_FRAMES,
    cond_timestep: float = DEFAULT_COND_TIMESTEP,
    audio_tail_carryover: str = "Full Previous Tail",
    audio_feather_ticks: int = 0,
    source_start_step: int = 0,
    source_audio_start_tick: int = 0,
) -> dict[str, Any]:
    """Copy a previous AV tail into target head and construct per-row timestep masks.

    Conditioned video rows are pinned at ``cond_timestep=0.999`` (per-row timestep
    masking, never raw pixel-noise overwrite) to prevent 16x16 grid artifacts.

    Note: ``src/engine_worker.py`` uses ``masked_av_prefix`` and wires scalar
    ``cond_timestep`` into DiffSynth's public ``imgvid_cond_noise_aug`` parameter
    alongside ``pin_latents``; this helper remains available for standalone callers
    that explicitly consume ``video_row_timesteps``.
    """
    if target_video.ndim != 5 or source_video.ndim != 5:
        raise ValueError("Expected 5D video latents [B, C, T, H, W]")
    if target_audio.ndim != 4 or source_audio.ndim != 4:
        raise ValueError("Expected 4D audio latents [B, C, ch, T]")
    if target_video.shape[0] != 1 or source_video.shape[0] != 1:
        raise ValueError("Masked AV continuation currently supports batch size 1")
    if target_audio.shape[0] != 1 or source_audio.shape[0] != 1:
        raise ValueError("Masked AV continuation currently supports audio batch size 1")
    if tuple(source_video.shape[1:2] + source_video.shape[3:]) != tuple(
        target_video.shape[1:2] + target_video.shape[3:]
    ):
        raise ValueError("Source and target video latent geometry must match")
    if tuple(source_audio.shape[1:3]) != tuple(target_audio.shape[1:3]):
        raise ValueError("Source and target audio latent geometry must match")

    video_prefix, audio_prefix, prefix_mask, plan = masked_av_prefix(
        source_video,
        source_audio,
        target_video_steps=target_video.shape[2],
        target_audio_steps=target_audio.shape[-1],
        context_frames=context_frames,
        audio_tail_carryover=audio_tail_carryover,
        audio_feather_ticks=audio_feather_ticks,
        source_start_step=source_start_step,
        source_audio_start_tick=source_audio_start_tick,
    )
    video_steps = plan["context_steps"]
    audio_steps = plan["audio_steps"]
    out_video = target_video.clone()
    out_audio = target_audio.clone()
    out_video[:, :, :video_steps] = video_prefix.to(out_video)
    out_audio[..., :audio_steps] = audio_prefix.to(out_audio)

    video_mask = torch.ones_like(out_video[:, :1], dtype=torch.float32)
    video_mask[:, :, :video_steps] = 0.0
    audio_mask = torch.ones_like(out_audio[:, :1], dtype=torch.float32)
    audio_mask[..., :audio_steps] = prefix_mask.to(audio_mask)
    video_row_timesteps = torch.ones(out_video.shape[2], device=out_video.device, dtype=torch.float32)
    video_row_timesteps[:video_steps] = float(cond_timestep)

    return {
        "video": out_video,
        "audio": out_audio,
        "video_mask": video_mask,
        "audio_mask": audio_mask,
        "video_row_timesteps": video_row_timesteps,
        "audio_row_timesteps": torch.ones(out_audio.shape[-1], device=out_audio.device, dtype=torch.float32),
        "plan": {**plan, "cond_timestep": float(cond_timestep)},
    }


def masked_av_prefix(
    source_video: torch.Tensor,
    source_audio: torch.Tensor,
    *,
    target_video_steps: int,
    target_audio_steps: int,
    context_frames: int,
    audio_tail_carryover: str,
    audio_feather_ticks: int,
    source_start_step: int = 0,
    source_audio_start_tick: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Return prefix slices in [1, C, T, H, W] and [1, C, ch, T] layout, with an audio mask."""
    plan = masked_av_tail_slice(
        source_video.shape[2], context_frames, target_video_steps, source_start_step
    )

    mode = str(audio_tail_carryover).strip().lower()
    if mode not in ("full previous tail", "match video handover"):
        raise ValueError(f"Unknown audio_tail_carryover mode: {audio_tail_carryover!r}")
    audio_end_frame = (
        plan["previous_frame_count"] if mode == "full previous tail" else plan["source_end_frame"]
    )
    audio_steps = round((audio_end_frame - plan["source_start_frame"]) * AUDIO_HZ / FPS)
    origin_frame = latent_boundaries(source_start_step)[-1]
    a1 = min(
        source_audio.shape[-1],
        round((origin_frame + audio_end_frame) * AUDIO_HZ / FPS) - source_audio_start_tick,
    )
    a0 = max(0, a1 - audio_steps)
    if a1 <= a0:
        raise ValueError("Native Masked AV audio context is empty")
    audio_steps = a1 - a0
    if audio_steps >= target_audio_steps:
        raise ValueError("Protected audio consumes the entire target audio latent")

    feather = max(0, min(int(audio_feather_ticks), audio_steps))
    audio_mask = torch.zeros(
        (1, 1, source_audio.shape[2], audio_steps), device=source_audio.device, dtype=torch.float32
    )
    if feather > 0:
        idx = torch.arange(1, feather + 1, device=audio_mask.device, dtype=audio_mask.dtype)
        audio_mask[..., -feather:] = 0.5 - 0.5 * torch.cos(torch.pi * idx / float(feather))

    plan.update(
        {
            "audio_start_tick": a0,
            "audio_end_tick": a1,
            "audio_steps": audio_steps,
            "audio_tail_carryover": audio_tail_carryover,
            "audio_feather_ticks": feather,
        }
    )

    video_prefix = source_video[:, :, plan["start_t"] : plan["end_t"]]
    audio_prefix = source_audio[..., a0:a1]
    return video_prefix, audio_prefix, audio_mask, plan


# ---------------------------------------------------------------------------
# Freeze-tail / final-frame lock detector (ported from Herrgott motion_analysis.py)
# ---------------------------------------------------------------------------


def _prepare_rgb_for_motion(images: torch.Tensor, max_edge: int = 192) -> torch.Tensor:
    """Downsample RGB frames [T, H, W, C>=3] in [0,1] -> lightly blurred [T, 3, h, w]."""
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"Expected IMAGE tensor [T, H, W, C>=3], got {tuple(images.shape)}")
    x = images[..., :3].detach().float().movedim(-1, 1)
    h, w = int(x.shape[-2]), int(x.shape[-1])
    max_edge = max(32, int(max_edge))
    scale = min(1.0, max_edge / float(max(h, w)))
    th = max(16, int(round(h * scale)))
    tw = max(16, int(round(w * scale)))
    if (th, tw) != (h, w):
        x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False, antialias=True)
    return F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)


def _trailing_true_run(flags: list[bool]) -> int:
    run = 0
    for f in reversed(flags):
        if f:
            run += 1
        else:
            break
    return run


def analyze_freeze_tail(
    images: torch.Tensor,
    *,
    analysis_window: int = 72,
    freeze_hold: int = 12,
    safety_margin: int = 3,
    analysis_size: int = 192,
    final_mean_diff_threshold: float = 0.0120,
    final_active_pixel_threshold: float = 0.025,
    max_final_active_area_percent: float = 3.0,
    transition_mean_diff_threshold: float = 0.0020,
    transition_active_pixel_threshold: float = 0.010,
    max_transition_active_area_percent: float = 1.0,
) -> dict[str, Any]:
    """Detect whether the tail of a decoded clip has locked/frozen onto its final frame.

    Returns ``{"freeze_detected": bool, "frozen_tail_frames": int,
    "recommended_end_frame": int, "final_run": int, "static_transition_run": int}``.
    """
    total = int(images.shape[0])
    if total < 2:
        return {
            "freeze_detected": False,
            "frozen_tail_frames": 0,
            "recommended_end_frame": max(0, total - 1),
            "final_run": 0,
            "static_transition_run": 0,
        }

    win = min(total, max(2, int(analysis_window)))
    rgb = _prepare_rgb_for_motion(images[-win:], max_edge=analysis_size)
    final_frame = rgb[-1:]

    # 1. Per-frame difference vs. final generated frame
    diff_final = (rgb - final_frame).abs().mean(dim=1)  # [win, h, w]
    final_mean = diff_final.mean(dim=(1, 2)).tolist()
    final_area = ((diff_final > final_active_pixel_threshold).float().mean(dim=(1, 2)) * 100.0).tolist()
    final_flags = [
        (m <= final_mean_diff_threshold) and (a <= max_final_active_area_percent)
        for m, a in zip(final_mean, final_area)
    ]

    # 2. Frame-to-frame transition difference
    diff_trans = (rgb[1:] - rgb[:-1]).abs().mean(dim=1)  # [win-1, h, w]
    trans_mean = diff_trans.mean(dim=(1, 2)).tolist()
    trans_area = ((diff_trans > transition_active_pixel_threshold).float().mean(dim=(1, 2)) * 100.0).tolist()
    trans_flags = [
        (m <= transition_mean_diff_threshold) and (a <= max_transition_active_area_percent)
        for m, a in zip(trans_mean, trans_area)
    ]

    final_run = _trailing_true_run(final_flags)
    static_trans_run = _trailing_true_run(trans_flags)
    # Effective frozen tail satisfies both conditions
    frozen_tail = min(final_run, static_trans_run + 1)
    freeze_detected = frozen_tail >= int(freeze_hold)

    if freeze_detected:
        rec_end = max(0, total - frozen_tail - max(0, int(safety_margin)))
    else:
        rec_end = total - 1

    return {
        "freeze_detected": freeze_detected,
        "frozen_tail_frames": frozen_tail if freeze_detected else 0,
        "recommended_end_frame": rec_end,
        "final_run": final_run,
        "static_transition_run": static_trans_run,
    }


def trim_frozen_tail_frames(
    images: torch.Tensor,
    *,
    enabled: bool = True,
    freeze_hold: int = 12,
    safety_margin: int = 3,
    min_keep_frames: int = 5,
    **analysis_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run ``analyze_freeze_tail()`` and automatically trim static locked tail frames.

    Prevents static frame adhesion between continuation segments or at clip endings.
    Always retains at least ``min_keep_frames`` (bounded by total frames) and returns
    ``(trimmed_images, report)`` with exact ``trimmed_frames`` count for A/V sync.
    """
    total = int(images.shape[0])
    if not enabled or total <= max(2, int(min_keep_frames)):
        return images, {
            "enabled": bool(enabled),
            "freeze_detected": False,
            "frozen_tail_frames": 0,
            "recommended_end_frame": max(0, total - 1),
            "original_frames": total,
            "kept_frames": total,
            "trimmed_frames": 0,
        }

    # Normalize float tensors into [0, 1] without mutating caller tensor
    probe = images.detach()
    if probe.is_floating_point():
        probe = probe.float().clamp(0.0, 1.0)
    else:
        probe = probe.float() / 255.0

    analysis = analyze_freeze_tail(
        probe,
        freeze_hold=int(freeze_hold),
        safety_margin=int(safety_margin),
        **analysis_kwargs,
    )
    if analysis["freeze_detected"]:
        keep = max(min(total, int(min_keep_frames)), int(analysis["recommended_end_frame"]) + 1)
        keep = min(total, keep)
        trimmed = total - keep
        out_images = images[:keep] if trimmed > 0 else images
    else:
        keep = total
        trimmed = 0
        out_images = images

    return out_images, {
        "enabled": True,
        **analysis,
        "original_frames": total,
        "kept_frames": keep,
        "trimmed_frames": trimmed,
    }


# ---------------------------------------------------------------------------
# Per-segment latent disk persistence
# ---------------------------------------------------------------------------


def save_segment_latents(
    segment_dir: str | Path,
    index: int,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Persist one segment's video/audio latents and metadata independently to disk."""
    out_dir = Path(segment_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / f"seg_{index:03d}.safetensors"
    meta_path = out_dir / f"seg_{index:03d}.json"

    save_file(
        {
            "video_latent": video_latent.detach().contiguous().cpu(),
            "audio_latent": audio_latent.detach().contiguous().cpu(),
        },
        str(st_path),
    )
    meta_payload = {"index": int(index), **(meta or {})}
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return st_path


def load_segment_latents(
    segment_dir: str | Path, index: int
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Reload a saved segment's video/audio latents and metadata from disk."""
    out_dir = Path(segment_dir)
    st_path = out_dir / f"seg_{index:03d}.safetensors"
    meta_path = out_dir / f"seg_{index:03d}.json"
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        video_latent = f.get_tensor("video_latent")
        audio_latent = f.get_tensor("audio_latent")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return video_latent, audio_latent, meta


# ---------------------------------------------------------------------------
# BigVGAN 256+32 Halo chunked audio decode
# ---------------------------------------------------------------------------


def decode_audio_with_halo(
    decode_fn: Callable[[torch.Tensor], torch.Tensor],
    audio_latent: torch.Tensor,
    *,
    core_ticks: int = DEFAULT_AUDIO_CHUNK_CORE_TICKS,
    halo_ticks: int = DEFAULT_AUDIO_CHUNK_HALO_TICKS,
    sample_rate: int = 32000,
    audio_hz: int = AUDIO_HZ,
    crossfade_samples: int = 64,
) -> torch.Tensor:
    """Decode a 3D ``[ch, C, T]`` or 4D ``[B, C, ch, T]`` audio latent with ``core + halo`` overlap-discard.

    Prevents BigVGAN boundary clicks/energy drops on long chained audio timelines.
    """
    if audio_latent.ndim not in (3, 4):
        raise ValueError(
            f"Expected 3D [ch, C, T] or 4D [B, C, ch, T] audio latent, got {tuple(audio_latent.shape)}"
        )

    total_ticks = int(audio_latent.shape[-1])
    if total_ticks == 0:
        raise ValueError("Cannot decode empty audio latent")

    if total_ticks <= core_ticks:
        return decode_fn(audio_latent)

    samples_per_tick = float(sample_rate) / float(audio_hz)
    fade = max(0, int(crossfade_samples))
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []

    start = 0
    while start < total_ticks:
        end = min(total_ticks, start + core_ticks)
        h_start = max(0, start - halo_ticks)
        h_end = min(total_ticks, end + halo_ticks)

        sub_latent = audio_latent[..., h_start:h_end]
        sub_wave = decode_fn(sub_latent).detach().cpu()

        lead_trim = int(round((start - h_start) * samples_per_tick))
        core_samples = int(round((end - start) * samples_per_tick))
        core_end = lead_trim + core_samples
        core_wave = sub_wave[..., lead_trim:core_end]
        # Keep up to ``fade`` samples from the decoded right halo at the exact
        # timestamps where the next chunk's core begins, so crossfading blends
        # identical timestamps with zero sample drift.
        right_halo = sub_wave[..., core_end : core_end + fade] if (fade > 0 and end < total_ticks) else sub_wave[..., 0:0]
        chunks.append((core_wave, right_halo))
        start = end

    # Splice chunks using timestamp-aligned right-halo overlap crossfade
    out, prev_right_halo = chunks[0]
    for nxt_core, nxt_right_halo in chunks[1:]:
        c = min(fade, prev_right_halo.shape[-1], nxt_core.shape[-1])
        if c > 0:
            t = torch.linspace(0.0, math.pi / 2, c, dtype=out.dtype, device=out.device)
            fade_in = torch.sin(t).square()
            fade_out = 1.0 - fade_in
            blended = prev_right_halo[..., :c] * fade_out + nxt_core[..., :c] * fade_in
            out = torch.cat([out, blended, nxt_core[..., c:]], dim=-1)
        else:
            out = torch.cat([out, nxt_core], dim=-1)
        prev_right_halo = nxt_right_halo
    return out


__all__ = [
    "AUDIO_HZ",
    "DEFAULT_AUDIO_CHUNK_CORE_TICKS",
    "DEFAULT_AUDIO_CHUNK_HALO_TICKS",
    "DEFAULT_COND_TIMESTEP",
    "DEFAULT_CONTEXT_FRAMES",
    "DEFAULT_CONTINUATION_SEGMENT_FRAMES",
    "FPS",
    "FRAME_PER_TOKEN",
    "MASKED_AV_CONTEXTS",
    "PyAVStreamWriter",
    "align_frame_count",
    "analyze_freeze_tail",
    "build_masked_av_continuation",
    "decode_audio_with_halo",
    "encode_audio_array",
    "frames_to_rgb_u8",
    "latent_boundaries",
    "load_segment_latents",
    "masked_av_prefix",
    "masked_av_tail_slice",
    "save_segment_latents",
    "snap_masked_av_context_length",
    "trim_frozen_tail_frames",
    "waveform_to_f32_array",
]
