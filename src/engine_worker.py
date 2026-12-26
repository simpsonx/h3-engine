"""Strict 4-phase mutually-exclusive MiniMax H3 inference engine & job state machine.

CRITICAL: Imports ``src.env_guard`` BEFORE ``torch`` so Windows ROCm / MIOpen /
allocator guardrails and the ``_rotate_weight`` CPU/BF16 patch take effect.

Mutually-exclusive state machine (NO cross-phase heavy models coexist in CPU RAM):
- Phase 0 (``sdpa``, VideoVAE ONLY; skipped when no condition images are provided):
  Encode optional ``first_frame``/``last_frame`` and ``ref_image`` into CPU BF16
  anchor tensors, then call ``release_stage()``.
- Phase 1 (``sdpa``, disk-streamed Qwen3-VL-32B TextEncoder ONLY):
  Encode prompt (+ optional keyframes/ref_blocks) to CPU tensors, strip PIL images
  from ``cond_bundle``, then call ``release_stage(..., min_free_ram_gb=18.0)``.
- Phase 2 (``sage_attention``, DiT + Turbo LoRA + optional DopeRef ONLY):
  Sample ALL segments inside Phase 2, persisting each segment's AV latents to disk
  immediately via ``save_segment_latents`` (never retaining a list of segments in RAM),
  then call ``release_stage(..., min_free_ram_gb=10.0)``.
- Phase 3A (``sdpa``, FP16 VideoVAE ONLY):
  Reload each segment's video latent from disk, decode tiled FP16 frames, trim overlap
  on ``seg_idx > 0``, stream directly to ``temp_video.mp4`` via ``_PyAVVideoOnlyWriter``,
  then call ``release_stage(..., min_free_ram_gb=10.0)``.
- Phase 3B (FP32 AudioVAE ONLY):
  Packet-copy ``temp_video.mp4`` into final ``output.mp4`` via PyAV
  ``add_stream_from_template`` (zero video re-encoding), decode each segment's audio
  latent via ``decode_audio_with_halo`` (256+32), trim overlap on ``seg_idx > 0``,
  encode stereo 32 kHz AAC, remove ``temp_video.mp4``, and call ``release_stage()``.
"""

from __future__ import annotations

import src.env_guard as env_guard  # noqa: E402, F401  (MUST precede torch)

import argparse
import contextlib
import gc
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import psutil
import torch
from PIL import Image
from safetensors import safe_open

GUARD_INFO = env_guard.apply_torch_guards()

from src.async_offload import (  # noqa: E402
    PinnedAsyncBlockOffloader,
    compiled_varlen_sageattn_scope,
    compute_effective_resident_gb,
)
from src.batch_scheduler import (  # noqa: E402
    BatchJobItem,
    BatchRunSummary,
    BatchScheduler,
    PhaseName,
    StageState,
    build_job_result_payload,
    select_phase3a_video_vae,
)
from src.dope_ref_adapter import DopeRefAdapter  # noqa: E402
from src.h3_continuation import (  # noqa: E402
    decode_audio_with_halo,
    load_segment_latents,
    masked_av_prefix,
    save_segment_latents,
    trim_frozen_tail_frames,
)
from src.h3_grid import latent_spatial_size, video_latent_steps  # noqa: E402
from src.latent_upscaler import load_latent_upscaler  # noqa: E402
from src.h3_media import (  # noqa: E402
    PyAVVideoOnlyWriter as _PyAVVideoOnlyWriter,
    mux_audio_onto_video_mp4 as _mux_audio_onto_video_mp4,
)
from src.turbo_lora import (  # noqa: E402
    attach_lora_hooks,
    convert_minimax_h3_turbo_lora,
    load_turbo_lora_state,
)
from src.validator import ENGINE_ROOT, validate_request  # noqa: E402
from src.w4a8_quant import (  # noqa: E402
    W4A8_QUANT_METHOD,
    assert_native_hip_w4a8,
    collect_w4a8_stats,
    get_w4a8_op_call_count,
    inspect_w4a8_checkpoint,
    register_w4a8_quant_backend,
)

logger = logging.getLogger("h3_engine.worker")

_PIPELINE_MODEL_ATTRS = (
    "text_encoder",
    "dit",
    "video_vae",
    "audio_vae",
    "controlnet",
    "pi_h3_dwd",
    "processor",
    "tokenizer",
)

_PHASE2_ALLOWED_UNITS = frozenset(
    {
        "MiniMaxH3Unit_ShapeChecker",
        "MiniMaxH3Unit_NoiseInitializer",
        "MiniMaxH3Unit_VideoRetakeEmbedder",
        "MiniMaxH3Unit_PackedSequenceBuilder",
    }
)


class InsufficientRAMError(MemoryError):
    """Raised when available system RAM after ``release_stage`` is below threshold."""


# ---------------------------------------------------------------------------
# Atomic JSON job status store
# ---------------------------------------------------------------------------


class JobStore:
    """Thread-safe atomic JSON status store under ``outputs/<job_id>/status.json``."""

    def __init__(self, outputs_dir: str | Path) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def job_dir(self, job_id: str) -> Path:
        d = self.outputs_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write(self, job_id: str, payload: dict[str, Any]) -> Path:
        with self._lock:
            d = self.job_dir(job_id)
            target = d / "status.json"
            tmp = d / "status.json.tmp"
            data = {"job_id": job_id, "updated_at": time.time(), **payload}
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, target)
            return target

    def read(self, job_id: str) -> dict[str, Any] | None:
        target = self.outputs_dir / job_id / "status.json"
        if not target.is_file():
            return None
        return json.loads(target.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Telemetry & unified stage teardown (release_stage)
# ---------------------------------------------------------------------------


def _memory_snapshot() -> dict[str, float]:
    vm = psutil.virtual_memory()
    try:
        rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    except Exception:
        rss_gb = 0.0

    vram_alloc_gb = 0.0
    vram_peak_gb = 0.0
    vram_reserved_gb = 0.0
    vram_reserved_peak_gb = 0.0
    vram_driver_used_gb = 0.0
    vram_driver_free_gb = 0.0
    vram_total_gb = 0.0
    if torch.cuda.is_available():
        vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        vram_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        vram_reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        vram_reserved_peak_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_total_gb = total_b / (1024 ** 3)
            vram_driver_free_gb = free_b / (1024 ** 3)
            vram_driver_used_gb = (total_b - free_b) / (1024 ** 3)
        except Exception:
            pass

    return {
        "ram_used_gb": round(vm.used / (1024 ** 3), 3),
        "ram_available_gb": round(vm.available / (1024 ** 3), 3),
        "process_rss_gb": round(rss_gb, 3),
        "vram_allocated_gb": round(vram_alloc_gb, 3),
        "vram_peak_gb": round(vram_peak_gb, 3),
        "vram_reserved_gb": round(vram_reserved_gb, 3),
        "vram_reserved_peak_gb": round(vram_reserved_peak_gb, 3),
        "vram_driver_used_gb": round(vram_driver_used_gb, 3),
        "vram_driver_free_gb": round(vram_driver_free_gb, 3),
        "vram_total_gb": round(vram_total_gb, 3),
    }


def _sever_module_graph(module: torch.nn.Module, closed_disk_maps: set[int]) -> int:
    """Close DiskMaps, clear LoRA lists, and wipe hooks/params/buffers/children.

    Always inspects ``submod.__dict__`` directly so ``AutoWrappedModule.__getattr__``
    is never triggered after clearing ``_modules``.
    """
    all_mods = list(module.modules())

    # Pass 1: close unique disk_map handles and clear hotload LoRA weight lists
    for submod in all_mods:
        d = getattr(submod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        dm = d.get("disk_map")
        if dm is not None and id(dm) not in closed_disk_maps:
            closed_disk_maps.add(id(dm))
            close_fn = getattr(dm, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.debug("disk_map.close() raised %s", exc)
        for lora_attr in ("lora_A_weights", "lora_B_weights"):
            lw = d.get(lora_attr)
            if isinstance(lw, list):
                lw.clear()

    # Pass 2: bottom-up clear hooks, tensors, child modules, and disk_map ref
    for submod in reversed(all_mods):
        d = getattr(submod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for hook_attr in (
            "_forward_hooks",
            "_forward_pre_hooks",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_forward_hooks_with_kwargs",
            "_forward_pre_hooks_with_kwargs",
            "_forward_hooks_always_called",
        ):
            hc = d.get(hook_attr)
            if isinstance(hc, dict):
                hc.clear()
        for store_attr in ("_parameters", "_buffers", "_modules"):
            sc = d.get(store_attr)
            if isinstance(sc, dict):
                sc.clear()
        if "disk_map" in d:
            d["disk_map"] = None
        if "module" in d:
            d["module"] = None
        if "weight" in d:
            d["weight"] = None
        if "bias" in d:
            d["bias"] = None

    return len(all_mods)


def release_stage(
    handles: list[Any] | None,
    objs: list[Any] | None,
    min_free_ram_gb: float | None = None,
    *,
    stage_name: str = "",
) -> dict[str, Any]:
    """Unified stage teardown with strict ordering and ``psutil`` RAM guardrails.

    Exact sequence:
    1. Call ``handle.remove()`` on every hook handle and clear ``handles``.
    2. Sever adapter/pipeline/module attribute references (closing DiskMaps safely
       via ``__dict__`` without triggering ``AutoWrappedModule.__getattr__``).
    3. ``del`` local references.
    4. ``gc.collect()`` twice.
    5. ``torch.cuda.synchronize()`` + ``torch.cuda.empty_cache()`` (+ ``ipc_collect``).
    6. Verify ``psutil.virtual_memory().available`` against ``min_free_ram_gb``;
       raise ``InsufficientRAMError`` with rich diagnostics if below threshold.
    """
    removed_handles = 0
    severed_modules = 0
    closed_disk_maps: set[int] = set()

    # Step 1: remove hook handles
    if handles is not None:
        for h in list(handles):
            if h is not None and hasattr(h, "remove"):
                try:
                    h.remove()
                    removed_handles += 1
                except Exception as exc:
                    logger.debug("handle.remove() raised %s", exc)
        if isinstance(handles, list):
            handles.clear()

    # Step 2: sever adapter / offloader / pipeline / nn.Module / container references.
    # Process detachable objects (PinnedAsyncBlockOffloader, DopeRefAdapter) FIRST so
    # async H2D streams are synchronized and pinned buffers detached before severing pipelines.
    if objs is not None:
        ordered_objs = [o for o in objs if o is not None and callable(getattr(o, "detach", None))] + [
            o for o in objs if o is not None and not callable(getattr(o, "detach", None))
        ]
        for obj in ordered_objs:
            # Adapter / Offloader (e.g. PinnedAsyncBlockOffloader, DopeRefAdapter)
            detach_fn = getattr(obj, "detach", None)
            if callable(detach_fn):
                try:
                    n = detach_fn()
                    if isinstance(n, int):
                        removed_handles += n
                except Exception as exc:
                    logger.debug("adapter.detach() raised %s", exc)
                obj_dict = getattr(obj, "__dict__", {})
                for attr in ("deltas", "_attached_stats", "_handles"):
                    val = obj_dict.get(attr)
                    if isinstance(val, (dict, list, set)):
                        val.clear()
                if "deltas" in obj_dict and not isinstance(obj_dict["deltas"], (dict, list, set)):
                    obj_dict["deltas"] = {}
                continue

            # Pipeline-like (handles both plain wrappers and nn.Module pipelines)
            if any(hasattr(obj, attr) for attr in _PIPELINE_MODEL_ATTRS):
                obj_dict = getattr(obj, "__dict__", {})
                obj_mods = getattr(obj, "_modules", None)
                for attr in _PIPELINE_MODEL_ATTRS:
                    child = obj_dict.get(attr) if isinstance(obj_dict, dict) else None
                    if child is None and isinstance(obj_mods, dict):
                        child = obj_mods.get(attr)
                    if child is None and not isinstance(obj, torch.nn.Module):
                        child = getattr(obj, attr, None)
                    if isinstance(child, torch.nn.Module):
                        severed_modules += _sever_module_graph(child, closed_disk_maps)
                    if isinstance(obj_dict, dict) and attr in obj_dict:
                        obj_dict[attr] = None
                    elif hasattr(obj, attr) and not isinstance(obj, torch.nn.Module):
                        try:
                            setattr(obj, attr, None)
                        except Exception:
                            pass
                    if isinstance(obj_mods, dict) and attr in obj_mods:
                        obj_mods[attr] = None
                if isinstance(obj, torch.nn.Module):
                    severed_modules += _sever_module_graph(obj, closed_disk_maps)
                continue

            # Standalone nn.Module
            if isinstance(obj, torch.nn.Module):
                severed_modules += _sever_module_graph(obj, closed_disk_maps)
                continue

            # Plain containers
            if isinstance(obj, (dict, list, set)):
                obj.clear()

        if isinstance(objs, list):
            objs.clear()

    # Step 3: gc.collect() * 2 (local refs already cleared above)
    gc_collected_1 = gc.collect()
    gc_collected_2 = gc.collect()

    # Step 5: CUDA synchronize + flush pinned host cache + empty_cache (+ ipc_collect)
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if hasattr(torch._C, "_host_emptyCache"):
            try:
                torch._C._host_emptyCache()
            except Exception as exc:
                logger.debug("_host_emptyCache() raised %s", exc)
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    # Step 6: psutil available RAM verification
    vm = psutil.virtual_memory()
    free_ram_gb = vm.available / (1024 ** 3)
    total_ram_gb = vm.total / (1024 ** 3)
    snap = _memory_snapshot()
    diag: dict[str, Any] = {
        "stage": stage_name or "unknown",
        "handles_removed": removed_handles,
        "modules_severed": severed_modules,
        "disk_maps_closed": len(closed_disk_maps),
        "gc_collected": [gc_collected_1, gc_collected_2],
        "free_ram_gb": round(free_ram_gb, 3),
        "total_ram_gb": round(total_ram_gb, 3),
        "min_free_ram_gb": float(min_free_ram_gb) if min_free_ram_gb is not None else None,
        **snap,
    }
    logger.info("release_stage[%s]: %s", diag["stage"], json.dumps(diag, ensure_ascii=False))

    if min_free_ram_gb is not None and free_ram_gb < float(min_free_ram_gb):
        raise InsufficientRAMError(
            f"release_stage[{diag['stage']}] RAM check FAILED: "
            f"available={free_ram_gb:.3f} GiB < required={float(min_free_ram_gb):.3f} GiB "
            f"(used={snap['ram_used_gb']:.3f}/{total_ram_gb:.3f} GiB, "
            f"rss={snap['process_rss_gb']:.3f} GiB, "
            f"vram_alloc={snap['vram_allocated_gb']:.3f} GiB, "
            f"vram_driver_used={snap['vram_driver_used_gb']:.3f} GiB, "
            f"handles_removed={removed_handles}, modules_severed={severed_modules}, "
            f"disk_maps_closed={len(closed_disk_maps)}). "
            "Aborting before next heavy stage to avoid 0xC0000005 / allocator crash."
        )

    return diag


# ---------------------------------------------------------------------------
# Comfy-Org repacked VAE loader
# ---------------------------------------------------------------------------


def _load_comfy_vae(
    vae_kind: str,
    path: str | Path,
    vram_config: dict[str, Any],
    *,
    vram_limit: float | None = None,
    quantize_int8: bool = False,
):
    """Load Comfy-Org repacked MiniMax H3 Video/Audio VAE into DiffSynth's VRAM manager.

    Comfy-Org safetensors append ``latents_mean`` / ``latents_std`` keys which alter
    DiffSynth's ``model_hash`` auto-detection and are unexpected by ``load_state_dict``.
    We apply DiffSynth's official state-dict converter, drop those two stats keys, and
    call ``ModelPool.load_model_file`` directly without modifying ``third_party/``.
    """
    from diffsynth.models.model_loader import ModelPool, QuantizeConfig
    from diffsynth.utils.state_dict_converters.minimax_h3_audio_vae import (
        MiniMaxH3AudioVAEStateDictConverter,
    )
    from diffsynth.utils.state_dict_converters.minimax_h3_video_vae import (
        MiniMaxH3VideoVAEStateDictConverter,
    )

    p = Path(path)
    raw: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    # Drop Comfy-Org metadata stat tensors not registered as parameters in DiffSynth
    raw.pop("latents_mean", None)
    raw.pop("latents_std", None)

    quant_cfg = None
    if vae_kind == "video":
        converted = MiniMaxH3VideoVAEStateDictConverter(raw)
        del raw
        cfg = {
            "model_name": "minimax_h3_video_vae",
            "model_class": "diffsynth.models.minimax_h3_video_vae.MiniMaxH3VideoVAE",
        }
        if quantize_int8:
            quant_cfg = QuantizeConfig(
                method="comfy_kitchen_int8_w8a8",
                load_prequantized=True,
                exclude_modules=["decoder.x_embedder", "decoder.proj_out"],
            )
    elif vae_kind == "audio":
        converted = MiniMaxH3AudioVAEStateDictConverter(raw)
        del raw
        # Comfy-Org repacked audio VAE fuses weight_norm (weight_g, weight_v) into .weight.
        # Decompose any fused 3D conv weights back to exact (weight_g, weight_v) pairs expected
        # by DiffSynth's WeightNormedConv1d / WeightNormedConvTranspose1d.
        from diffsynth.models.minimax_h3_audio_vae import (
            MiniMaxH3AudioVAE,
            WeightNormedConv1d,
            WeightNormedConvTranspose1d,
        )

        with torch.device("meta"):
            _probe = MiniMaxH3AudioVAE()
            wn_prefixes = {
                name
                for name, mod in _probe.named_modules()
                if isinstance(mod, (WeightNormedConv1d, WeightNormedConvTranspose1d))
            }
            del _probe

        rebuilt: dict[str, torch.Tensor] = {}
        for k, v in converted.items():
            if k.endswith(".weight"):
                pfx = k[: -len(".weight")]
                if pfx in wn_prefixes and f"{pfx}.weight_g" not in converted and v.ndim == 3:
                    vf = v.float()
                    norm = torch.norm(vf, dim=(1, 2), keepdim=True)
                    rebuilt[f"{pfx}.weight_g"] = norm.to(v.dtype)
                    rebuilt[f"{pfx}.weight_v"] = torch.where(norm > 0, vf, torch.ones_like(vf)).to(v.dtype)
                    continue
            rebuilt[k] = v
        converted.clear()
        del converted
        converted = rebuilt

        cfg = {
            "model_name": "minimax_h3_audio_vae",
            "model_class": "diffsynth.models.minimax_h3_audio_vae.MiniMaxH3AudioVAE",
        }
    else:
        del raw
        raise ValueError(f"Unknown vae_kind: {vae_kind!r}")

    pool = ModelPool()
    model = pool.load_model_file(
        cfg,
        str(p),
        vram_config,
        vram_limit=vram_limit,
        state_dict=converted,
        quantize=quant_cfg,
    )
    converted.clear()
    del converted, pool
    gc.collect()
    return model


def _load_w4a8_dit(
    path: str | Path,
    vram_config: dict[str, Any],
    *,
    vram_limit: float | None = None,
):
    """Load ``minimax_h3_fl2va_pruned_w4a8_mixed.safetensors`` with strict native HIP W4A8."""
    assert_native_hip_w4a8()
    register_w4a8_quant_backend()

    from diffsynth.models.minimax_h3_dit_comfy import MiniMaxH3DiTComfyPruned
    from diffsynth.models.model_loader import ModelPool, QuantizeConfig

    p = Path(path)
    meta = inspect_w4a8_checkpoint(p)
    if not meta["is_w4a8"]:
        raise ValueError(f"Checkpoint does not contain asym_w4a8_int8 metadata: {p}")

    with torch.device("meta"):
        probe = MiniMaxH3DiTComfyPruned()
        exclude_modules = [
            name
            for name, mod in probe.named_modules()
            if isinstance(mod, torch.nn.Linear) and name not in meta["layers"]
        ]
        del probe

    cfg = {
        "model_name": "minimax_h3_dit",
        "model_class": "diffsynth.models.minimax_h3_dit_comfy.MiniMaxH3DiTComfyPruned",
    }
    qcfg = QuantizeConfig(
        method=W4A8_QUANT_METHOD,
        load_prequantized=True,
        exclude_modules=exclude_modules,
        backend_config_kwargs={
            "group_size": meta["group_size"],
            "convrot_groupsize": meta["convrot_groupsize"],
        },
    )
    pool = ModelPool()
    dit = pool.load_model_file(
        cfg,
        str(p),
        vram_config,
        vram_limit=vram_limit,
        quantize=qcfg,
    )
    del pool
    gc.collect()
    return dit


def _select_phase3a_video_vae(req: dict[str, Any]) -> tuple[str, bool, str]:
    """Select Phase 3A Video VAE path and quantization mode (property-based, single source of truth)."""
    return select_phase3a_video_vae(req)


def _save_pt_atomic(obj: Any, path: Path) -> Path:
    """Atomically persist a CPU tensor/checkpoint dict via ``.pt.tmp`` -> ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return path


def _load_keyframe_pils(
    req: dict[str, Any],
) -> tuple[list[Image.Image] | None, list[int] | None]:
    """Open optional first/last frame PIL images on demand (copied to RGB, handles closed)."""
    has_first = bool(req.get("first_frame"))
    has_last = bool(req.get("last_frame"))
    if not (has_first or has_last):
        return None, None
    keyframes: list[Image.Image] = []
    keyframe_indices: list[int] = []
    if has_first:
        with Image.open(req["first_frame"]) as im:
            keyframes.append(im.convert("RGB").copy())
        keyframe_indices.append(0)
    if has_last:
        with Image.open(req["last_frame"]) as im:
            keyframes.append(im.convert("RGB").copy())
        keyframe_indices.append(-1)
    return keyframes, keyframe_indices


def _close_pils(pils: list[Image.Image] | None) -> None:
    if not pils:
        return
    for im in pils:
        try:
            im.close()
        except Exception:
            pass
    pils.clear()


@dataclass
class _DitParkState:
    """Mutable per-bucket DiT GPU park state (never attach flags to Exception instances)."""

    suspended: bool = False


class _BucketPoisonError(RuntimeError):
    """Raised when ``_suspend_dit`` or ``_resume_dit`` fails, poisoning the current Phase 2 bucket."""


def compute_job_effective_resident_gb(req: dict[str, Any]) -> float:
    """Compute effective pinned resident VRAM budget for a single job (including Stage 4 refine)."""
    offload_resident_gb = float(req.get("offload_resident_gb", 2.5))
    vram_limit_gb = float(req.get("vram_limit_gb", 12.0))
    eff = compute_effective_resident_gb(
        offload_resident_gb,
        vram_limit_gb,
        width=int(req["width"]),
        height=int(req["height"]),
        num_frames=int(req["num_frames"]),
    )
    refine_plan = _refine_plan(req)
    if refine_plan is not None and int(refine_plan.get("steps", 0)) > 0:
        refine_res = (
            float(refine_plan["offload_resident_gb"])
            if refine_plan.get("offload_resident_gb") is not None
            else offload_resident_gb
        )
        refine_vram = float(refine_plan.get("vram_limit_gb") or vram_limit_gb)
        eff = min(
            eff,
            compute_effective_resident_gb(
                refine_res,
                refine_vram,
                width=int(refine_plan["mid_width"]),
                height=int(refine_plan["mid_height"]),
                num_frames=int(req["num_frames"]),
            ),
        )
    return eff


def compute_bucket_effective_resident_gb(bucket_jobs: Sequence[BatchJobItem]) -> float:
    return min(compute_job_effective_resident_gb(item.req) for item in bucket_jobs)


def compute_bucket_vram_limit_gb(bucket_jobs: Sequence[BatchJobItem]) -> float:
    vals: list[float] = []
    for item in bucket_jobs:
        v = float(item.req.get("vram_limit_gb", 12.0))
        rp = _refine_plan(item.req)
        if rp is not None and int(rp.get("steps", 0)) > 0 and rp.get("vram_limit_gb"):
            v = min(v, float(rp["vram_limit_gb"]))
        vals.append(v)
    return min(vals)


def _count_dit_layer_states(dit_model: torch.nn.Module | None) -> dict[str, int]:
    """Count DiffSynth ``AutoTorchModule`` pinned (state=2) vs streamed (state=1) layers."""
    if dit_model is None:
        return {"pinned_layers": 0, "streamed_layers": 0, "offloaded_layers": 0, "total_wrapped": 0}
    try:
        from diffsynth.core.vram.layers import AutoTorchModule
    except ImportError:
        return {"pinned_layers": 0, "streamed_layers": 0, "offloaded_layers": 0, "total_wrapped": 0}

    pinned = 0
    streamed = 0
    offloaded = 0
    for m in dit_model.modules():
        if isinstance(m, AutoTorchModule):
            st = getattr(m, "state", None)
            if st == 2:
                pinned += 1
            elif st == 1:
                streamed += 1
            elif st == 0:
                offloaded += 1
    return {
        "pinned_layers": pinned,
        "streamed_layers": streamed,
        "offloaded_layers": offloaded,
        "total_wrapped": pinned + streamed + offloaded,
    }


def _vram_cfg(dtype: torch.dtype, offload: str = "cpu") -> dict[str, Any]:
    """Build DiffSynth VRAM management config for a given compute dtype and offload target."""
    offload_val: Any = "disk" if offload == "disk" else dtype
    return {
        "offload_dtype": offload_val,
        "offload_device": offload,
        "onload_dtype": offload_val,
        "onload_device": offload,
        "preparing_dtype": dtype,
        "preparing_device": "cuda",
        "computation_dtype": dtype,
        "computation_device": "cuda",
    }


def _strip_cond_pil_images(cond_bundle: dict[str, Any]) -> None:
    """Drop PIL images from ``cond_bundle`` after Phase 1 so Phase 2 holds geometry only."""
    cond_bundle["keyframes"] = None
    ref_blocks = cond_bundle.get("ref_blocks")
    if ref_blocks:
        for block in ref_blocks:
            if isinstance(block, dict):
                block.pop("prepared_image", None)
                block.pop("prepared_frames", None)


# ---------------------------------------------------------------------------
# Stage 4: 2x refine helpers (latent upscale -> partial denoise, audio locked)
# ---------------------------------------------------------------------------

PHASE3A_CHUNK_STEPS = 37  # latent steps per temporal decode chunk (124f), 5k+2 aligned
PHASE3A_CHUNK_STEPS_LARGE = 12  # >max_area outputs (e.g. 1664x960): 12 latent steps = 39f per chunk (5k+2 aligned)
PHASE3A_TILE_BATCH_DEFAULT = 32
PHASE3A_TILE_BATCH_LARGE = 8
PHASE3A_LARGE_AREA_PX = 1032192


def _refine_plan(req: dict[str, Any]) -> dict[str, Any] | None:
    """Return the normalized Stage 4 refine plan when enabled, else ``None``."""
    plan = req.get("refine")
    return plan if isinstance(plan, dict) and plan.get("enabled") else None


def phase3a_chunk_latent_steps(out_width: int, out_height: int) -> int:
    """Temporal decode chunk (latent steps) for Phase 3A; smaller for > 768x1344 outputs (WDDM guard)."""
    if int(out_width) * int(out_height) > PHASE3A_LARGE_AREA_PX:
        return PHASE3A_CHUNK_STEPS_LARGE
    return PHASE3A_CHUNK_STEPS


def phase3a_tile_decode_batch_size(out_width: int, out_height: int) -> int:
    """Tile decode batch size for Phase 3A; bounded on > 768x1344 outputs to stay below WDDM cliff."""
    if int(out_width) * int(out_height) > PHASE3A_LARGE_AREA_PX:
        return PHASE3A_TILE_BATCH_LARGE
    return PHASE3A_TILE_BATCH_DEFAULT


def _sample_driver_used_gb() -> float:
    """Driver-level VRAM in use (GiB) on device 0; 0.0 when unavailable."""
    if not torch.cuda.is_available():
        return 0.0
    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        return (total_b - free_b) / (1024 ** 3)
    except Exception:
        return 0.0


@contextlib.contextmanager
def _static_shape_compile_scope(enabled: bool) -> Iterator[None]:
    """Compile each distinct sequence length statically (no symbolic-shape recompiles) when refining."""
    if not enabled:
        yield
        return
    try:
        import torch._dynamo as _dynamo

        ctx: Any = _dynamo.config.patch(automatic_dynamic_shapes=False)
    except Exception:  # pragma: no cover - defensive
        ctx = contextlib.nullcontext()
    with ctx:
        yield


def apply_refine_sigmas(scheduler: Any, sigmas: list[float]) -> None:
    """Override a ``FlowMatchScheduler``'s schedule with explicit sigmas (timesteps = sigma * 1000)."""
    ref = getattr(scheduler, "sigmas", None)
    dtype = ref.dtype if isinstance(ref, torch.Tensor) else torch.float32
    sg = torch.tensor([float(s) for s in sigmas], dtype=dtype)
    scheduler.sigmas = sg
    scheduler.timesteps = sg * float(getattr(scheduler, "num_train_timesteps", 1000))


def lock_audio_inputs(
    inputs_shared: dict[str, Any],
    base_audio: torch.Tensor,
    *,
    mode: str = "clean",
    add_noise: Any = None,
    timestep: Any = None,
) -> torch.Tensor:
    """Fully lock audio during the refine pass: ``denoise_mask_audio = 0`` and ``input_latents_audio = base``.

    - ``clean``: ``audio_latents`` start (and stay) equal to the clean base audio.
    - ``consistent``: ``audio_latents`` start as the base audio noised to ``timestep`` (inpaint-consistent).
    Returns the (device/dtype-matched) clean base audio. The mask uses the continuation (B1) convention
    ``[C, 1, T]`` where ``0`` = keep ``input_latents_audio``.
    """
    ref = inputs_shared["audio_latents"]
    if tuple(base_audio.shape) != tuple(ref.shape):
        raise ValueError(
            f"refine audio shape mismatch: base={tuple(base_audio.shape)} vs 2nd-pass={tuple(ref.shape)}"
        )
    base = base_audio.detach().to(device=ref.device, dtype=ref.dtype)
    inputs_shared["input_latents_audio"] = base.clone()
    inputs_shared["denoise_mask_audio"] = torch.zeros(
        (ref.shape[0], 1, ref.shape[-1]), device=ref.device, dtype=ref.dtype
    )
    if mode == "consistent":
        if add_noise is None or timestep is None:
            raise ValueError("mode='consistent' requires add_noise and timestep")
        inputs_shared["audio_latents"] = add_noise(base.float(), ref.float(), timestep).to(ref.dtype)
    else:
        inputs_shared["audio_latents"] = base.clone()
    return base


# ---------------------------------------------------------------------------
# Strict 4-phase mutually-exclusive MiniMax H3 worker
# ---------------------------------------------------------------------------


class H3EngineWorker:
    """Serial background queue + strict 5-phase batch-by-phase mutually-exclusive MiniMax H3 runner."""

    PHASE1_MIN_FREE_RAM_GB = 18.0
    PHASE2_MIN_FREE_RAM_GB = 10.0

    def __init__(self, outputs_dir: str | Path = ENGINE_ROOT / "outputs") -> None:
        self.outputs_dir = Path(outputs_dir)
        self.store = JobStore(self.outputs_dir)
        self.scheduler = BatchScheduler(self, outputs_dir=self.outputs_dir)
        self._queue: queue.Queue[list[tuple[str, dict[str, Any]]]] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    def _ensure_thread(self) -> None:
        with self._start_lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._loop, name="h3-engine-worker", daemon=True
                )
                self._worker_thread.start()

    def enqueue(self, normalized_request: dict[str, Any]) -> str:
        return self.enqueue_batch([normalized_request])[0]

    def enqueue_batch(self, normalized_requests: Sequence[dict[str, Any]]) -> list[str]:
        batch_entries: list[tuple[str, dict[str, Any]]] = []
        job_ids: list[str] = []
        for req in normalized_requests:
            job_id = f"h3_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self.store.write(
                job_id,
                {
                    "status": "queued",
                    "stage": "queued",
                    "preset": req.get("preset"),
                    "segments": req.get("segments", 1),
                    "output_path": None,
                    "error": None,
                    "telemetry": _memory_snapshot(),
                },
            )
            batch_entries.append((job_id, req))
            job_ids.append(job_id)
        if batch_entries:
            self._ensure_thread()
            self._queue.put(batch_entries)
        return job_ids

    def _write_running(self, job_id: str, req: dict[str, Any], stage: str) -> None:
        self.store.write(
            job_id,
            {
                "status": "running",
                "stage": stage,
                "preset": req.get("preset"),
                "telemetry": _memory_snapshot(),
            },
        )

    def _fail_job(self, item: BatchJobItem, phase: PhaseName, error: str) -> None:
        snap = _memory_snapshot()
        item.mark_failed(phase, error, snap)
        self.store.write(
            item.job_id,
            {
                "status": "failed",
                "stage": "error",
                "preset": item.req.get("preset"),
                "output_path": None,
                "error": error,
                "failed_phase": phase,
                "telemetry": snap,
            },
        )

    @contextlib.contextmanager
    def _stage(
        self, stage_name: str, min_free_ram_gb: float | None = None
    ) -> Iterator[dict[str, Any]]:
        ctx: dict[str, Any] = {"objs": [], "handles": [], "ok": False, "diag": None}
        try:
            yield ctx
        finally:
            handles = ctx["handles"]
            objs = ctx["objs"]
            ok = ctx["ok"]
            ctx["diag"] = release_stage(
                handles,
                objs,
                min_free_ram_gb=min_free_ram_gb if ok else None,
                stage_name=stage_name,
            )

    def _loop(self) -> None:
        while True:
            batch_entries = self._queue.get()
            try:
                job_ids = [jid for jid, _ in batch_entries]
                reqs = [req for _, req in batch_entries]
                self.run_batch_sync(reqs, job_ids=job_ids)
            except Exception as exc:
                logger.exception("Batch execution failed")
                snap = _memory_snapshot()
                for job_id, req in batch_entries:
                    existing = self.store.read(job_id)
                    if existing and existing.get("status") in ("completed", "failed"):
                        continue
                    self.store.write(
                        job_id,
                        {
                            "status": "failed",
                            "stage": "error",
                            "preset": req.get("preset"),
                            "error": str(exc),
                            "output_path": None,
                            "telemetry": snap,
                        },
                    )
            finally:
                self._queue.task_done()

    # -----------------------------------------------------------------------
    # Phase 0: Condition Image Encoding (VideoVAE ONLY, skipped if none)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _run_phase0_single_job(
        self,
        item: BatchJobItem,
        pipe: Any,
        *,
        bucket_load_s: float,
        single_job_bucket: bool,
    ) -> dict[str, Any]:
        from diffsynth.pipelines.minimax_h3_audio_video import (
            MiniMaxH3Unit_KeyframeEncoder,
            MiniMaxH3Unit_ReferenceEncoder,
            MiniMaxH3Unit_ShapeChecker,
        )

        req = item.req
        t_job0 = time.perf_counter()
        self._write_running(item.job_id, req, "phase0_cond_encode")

        keyframes: list[Image.Image] | None = None
        keyframe_indices: list[int] | None = None
        keyframe_cond_anchor: torch.Tensor | None = None
        ref_blocks: list[dict[str, Any]] | None = None
        ref_visual_anchor: torch.Tensor | None = None
        ref_audio_anchor: torch.Tensor | None = None

        try:
            shape = MiniMaxH3Unit_ShapeChecker().process(
                pipe, req["height"], req["width"], req["num_frames"]
            )
            h, w, nf = int(shape["height"]), int(shape["width"]), int(shape["num_frames"])
            v_latent_t = video_latent_steps(nf)
            dummy_vlat = torch.empty((1, 24, v_latent_t, h // 16, w // 16), device="meta")

            keyframes, keyframe_indices = _load_keyframe_pils(req)
            if keyframes:
                kf_unit = MiniMaxH3Unit_KeyframeEncoder()
                kf_out = kf_unit.process(
                    pipe,
                    keyframes=keyframes,
                    keyframe_indices=keyframe_indices,
                    video_latents=dummy_vlat,
                    rand_device="cpu",
                    seed=int(req["seed"]),
                    height=h,
                    width=w,
                )
                anchor = kf_out.get("keyframe_cond_anchor")
                if anchor is not None:
                    keyframe_cond_anchor = (
                        anchor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                    )
                del kf_out, kf_unit, anchor

            if req.get("ref_image"):
                with Image.open(req["ref_image"]) as im:
                    ref_img = im.convert("RGB").copy()
                ref_unit = MiniMaxH3Unit_ReferenceEncoder()
                ref_out = ref_unit.process(
                    pipe,
                    references=[{"type": "image", "image": ref_img}],
                    seed=int(req["seed"]),
                    video_latents=dummy_vlat,
                    num_frames=nf,
                    ref_image_short_edge=int(req.get("ref_image_short_edge", 768)),
                    ref_video_short_edge=768,
                    ref_video_max_pixels=768 * 1344,
                    tile_encode_batch_size=4,
                    codecopsd=False,
                )
                ref_blocks = ref_out.get("ref_blocks")
                rva = ref_out.get("ref_visual_anchor")
                if rva is not None:
                    ref_visual_anchor = rva.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                raa = ref_out.get("ref_audio_anchor")
                if raa is not None:
                    ref_audio_anchor = raa.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                ref_img.close()
                del ref_out, ref_unit, rva, raa, ref_img

            del dummy_vlat

            _save_pt_atomic(
                {
                    "schema_version": 1,
                    "keyframe_indices": keyframe_indices,
                    "keyframe_cond_anchor": keyframe_cond_anchor,
                    "ref_blocks": ref_blocks,
                    "ref_visual_anchor": ref_visual_anchor,
                    "ref_audio_anchor": ref_audio_anchor,
                },
                item.cond_anchors_path,
            )
        finally:
            _close_pils(keyframes)

        job_elapsed_s = round(time.perf_counter() - t_job0, 2)
        elapsed_s = round(job_elapsed_s + (bucket_load_s if single_job_bucket else 0.0), 2)
        return {
            "skipped": False,
            "elapsed_s": elapsed_s,
            "job_elapsed_s": job_elapsed_s,
            "bucket_load_s": bucket_load_s,
            "post_free_ram_gb": None,
        }

    @torch.no_grad()
    def _run_phase0_encode_conditions_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]:
        """Phase 0 batch: Load FP16 VideoVAE ONCE and encode all condition images serially."""
        if not jobs:
            return {"succeeded": 0, "failed": 0, "release_diag": None}

        cond_jobs: list[BatchJobItem] = []
        for item in jobs:
            if not item.has_condition_images:
                self._write_running(item.job_id, item.req, "phase0_cond_encode_skipped")
                item.state.phase0_ok = True
                item.state.current_stage = "phase0_cond_encode_skipped"
                item.state.phase_metrics["phase0"] = {
                    "skipped": True,
                    "elapsed_s": 0.0,
                    "job_elapsed_s": 0.0,
                    "bucket_load_s": 0.0,
                    "post_free_ram_gb": None,
                }
                item.state.save_atomic(item.state_path)
            else:
                cond_jobs.append(item)

        if not cond_jobs:
            return {"succeeded": len(jobs), "failed": 0, "release_diag": None}

        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        succeeded_jobs: list[BatchJobItem] = []
        failed_count = 0
        vram_limit = min(float(j.req["vram_limit_gb"]) for j in cond_jobs)
        vae_path = cond_jobs[0].req["paths"]["video_vae"]

        with self._stage("phase0_cond_encode", self.PHASE1_MIN_FREE_RAM_GB) as st:
            with env_guard.attention_scope("sdpa"):
                t_load0 = time.perf_counter()
                pipe = None
                try:
                    pipe = MiniMaxH3Pipeline(device="cuda", torch_dtype=torch.float16)
                    st["objs"].append(pipe)
                    pipe.video_vae = _load_comfy_vae(
                        "video",
                        vae_path,
                        _vram_cfg(torch.float16),
                        vram_limit=vram_limit,
                        quantize_int8=False,
                    )
                    pipe.vram_management_enabled = pipe.check_vram_management_state()

                    assert (
                        pipe.dit is None and pipe.text_encoder is None and pipe.audio_vae is None
                    ), "Phase 0 mutual-exclusion violation: only video_vae may be loaded"
                except Exception as exc:
                    err_msg = f"Phase 0 bucket load failed ({type(exc).__name__}): {exc}"
                    logger.exception(err_msg)
                    for item in cond_jobs:
                        self._fail_job(item, "phase0", err_msg)
                        failed_count += 1
                    pipe = None
                    st["ok"] = True
                else:
                    bucket_load_s = round(time.perf_counter() - t_load0, 2)
                    single_job = len(cond_jobs) == 1

                    for item in cond_jobs:
                        item.state.status = "running"
                        try:
                            job_metrics = self._run_phase0_single_job(
                                item,
                                pipe,
                                bucket_load_s=bucket_load_s,
                                single_job_bucket=single_job,
                            )
                        except Exception as exc:
                            err_msg = f"{type(exc).__name__}: {exc}"
                            logger.exception("Phase 0 job %s failed", item.job_id)
                            self._fail_job(item, "phase0", err_msg)
                            failed_count += 1
                        else:
                            item.state.phase0_ok = True
                            item.state.current_stage = "phase0_done"
                            item.state.phase_metrics["phase0"] = job_metrics
                            item.state.save_atomic(item.state_path)
                            succeeded_jobs.append(item)

                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()

                    pipe = None
                    st["ok"] = True

        post_free_ram_gb = st["diag"]["free_ram_gb"] if st["diag"] else None
        for item in succeeded_jobs:
            item.state.phase_metrics["phase0"]["post_free_ram_gb"] = post_free_ram_gb
            item.state.save_atomic(item.state_path)

        return {
            "succeeded": len(succeeded_jobs),
            "failed": failed_count,
            "release_diag": st["diag"],
        }

    # -----------------------------------------------------------------------
    # Phase 1: Text Encoding (disk-streamed Qwen3-VL-32B ONLY)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _run_phase1_single_job(
        self,
        item: BatchJobItem,
        pipe: Any,
        unit: Any,
        *,
        bucket_load_s: float,
        single_job_bucket: bool,
    ) -> dict[str, Any]:
        req = item.req
        t_job0 = time.perf_counter()
        self._write_running(item.job_id, req, "phase1_text_encode")

        keyframes: list[Image.Image] | None = None
        cond_bundle: dict[str, Any] = {}
        try:
            if item.has_condition_images and item.cond_anchors_path.is_file():
                cond_bundle = torch.load(
                    item.cond_anchors_path, map_location="cpu", weights_only=False
                )
            keyframes, _ = _load_keyframe_pils(req)

            out = unit.process(
                pipe,
                prompt=req["prompt"],
                keyframes=keyframes,
                ref_blocks=cond_bundle.get("ref_blocks"),
                height=req["height"],
                width=req["width"],
            )
            prompt_embeds = out["prompt_embeds"].detach().cpu().contiguous()
            text_token_tags = out["text_token_tags"].detach().cpu().contiguous()
            del out

            neg_prompt_embeds: torch.Tensor | None = None
            neg_text_token_tags: torch.Tensor | None = None
            if float(req.get("cfg_scale", 1.0)) != 1.0:
                neg_out = unit.process(
                    pipe,
                    prompt=" ",
                    keyframes=keyframes,
                    ref_blocks=cond_bundle.get("ref_blocks"),
                    height=req["height"],
                    width=req["width"],
                )
                neg_prompt_embeds = neg_out["prompt_embeds"].detach().cpu().contiguous()
                neg_text_token_tags = neg_out["text_token_tags"].detach().cpu().contiguous()
                del neg_out

            _save_pt_atomic(
                {
                    "prompt_embeds": prompt_embeds,
                    "text_token_tags": text_token_tags,
                    "neg_prompt_embeds": neg_prompt_embeds,
                    "neg_text_token_tags": neg_text_token_tags,
                },
                item.text_bundle_path,
            )
            del prompt_embeds, text_token_tags, neg_prompt_embeds, neg_text_token_tags
        finally:
            _close_pils(keyframes)
            _strip_cond_pil_images(cond_bundle)
            cond_bundle.clear()

        job_elapsed_s = round(time.perf_counter() - t_job0, 2)
        elapsed_s = round(job_elapsed_s + (bucket_load_s if single_job_bucket else 0.0), 2)
        return {
            "elapsed_s": elapsed_s,
            "job_elapsed_s": job_elapsed_s,
            "bucket_load_s": bucket_load_s,
            "post_free_ram_gb": None,
        }

    @torch.no_grad()
    def _run_phase1_text_encode_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]:
        """Phase 1 batch: Load disk-streamed Qwen3-VL-32B ONCE and encode all prompts serially."""
        if not jobs:
            return {"succeeded": 0, "failed": 0, "release_diag": None}

        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import (
            MiniMaxH3Pipeline,
            MiniMaxH3Unit_PromptEmbedder,
        )

        succeeded_jobs: list[BatchJobItem] = []
        failed_count = 0
        rep_paths = jobs[0].req["paths"]
        phase1_vram_limit = min(
            min(float(j.req["vram_limit_gb"]) for j in jobs),
            10.0,
        )

        with self._stage("phase1_text_encode", self.PHASE1_MIN_FREE_RAM_GB) as st:
            with env_guard.attention_scope("sdpa"):
                t_load0 = time.perf_counter()
                pipe = None
                try:
                    pipe = MiniMaxH3Pipeline.from_pretrained(
                        torch_dtype=torch.bfloat16,
                        device="cuda",
                        model_configs=[
                            ModelConfig(
                                path=rep_paths["text_encoder"],
                                **_vram_cfg(torch.bfloat16, "disk"),
                            ),
                        ],
                        processor_config=ModelConfig(path=rep_paths["processor"]),
                        vram_limit=phase1_vram_limit,
                        redirect_common_files=False,
                    )
                    st["objs"].append(pipe)

                    assert (
                        pipe.dit is None and pipe.video_vae is None and pipe.audio_vae is None
                    ), "Phase 1 mutual-exclusion violation: only text_encoder may be loaded"
                except Exception as exc:
                    err_msg = f"Phase 1 bucket load failed ({type(exc).__name__}): {exc}"
                    logger.exception(err_msg)
                    for item in jobs:
                        self._fail_job(item, "phase1", err_msg)
                        failed_count += 1
                    pipe = None
                    st["ok"] = True
                else:
                    bucket_load_s = round(time.perf_counter() - t_load0, 2)
                    single_job = len(jobs) == 1
                    unit = MiniMaxH3Unit_PromptEmbedder()

                    for item in jobs:
                        item.state.status = "running"
                        try:
                            job_metrics = self._run_phase1_single_job(
                                item,
                                pipe,
                                unit,
                                bucket_load_s=bucket_load_s,
                                single_job_bucket=single_job,
                            )
                        except Exception as exc:
                            err_msg = f"{type(exc).__name__}: {exc}"
                            logger.exception("Phase 1 job %s failed", item.job_id)
                            self._fail_job(item, "phase1", err_msg)
                            failed_count += 1
                        else:
                            item.state.phase1_ok = True
                            item.state.current_stage = "phase1_done"
                            item.state.phase_metrics["phase1"] = job_metrics
                            item.state.save_atomic(item.state_path)
                            succeeded_jobs.append(item)

                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()

                    del unit
                    pipe = None
                    st["ok"] = True

        post_free_ram_gb = st["diag"]["free_ram_gb"] if st["diag"] else None
        for item in succeeded_jobs:
            item.state.phase_metrics["phase1"]["post_free_ram_gb"] = post_free_ram_gb
            item.state.save_atomic(item.state_path)

        return {
            "succeeded": len(succeeded_jobs),
            "failed": failed_count,
            "release_diag": st["diag"],
        }

    # -----------------------------------------------------------------------
    # Phase 2: DiT ALL-Segments Sampling (DiT + Turbo LoRA + DopeRef ONLY)
    # -----------------------------------------------------------------------

    def _load_phase2_bucket_models(
        self,
        jobs: list[BatchJobItem],
        *,
        stage_ctx: dict[str, Any],
    ) -> tuple[Any, PinnedAsyncBlockOffloader | None, dict[str, Any], bool, bool, float, float]:
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        t_load0 = time.perf_counter()
        rep = jobs[0].req
        dit_path = rep["paths"]["dit"]
        is_w4a8 = inspect_w4a8_checkpoint(dit_path)["is_w4a8"]
        offload_mode = str(rep.get("offload_mode", "auto_vram"))
        effective_resident_gb = compute_bucket_effective_resident_gb(jobs)
        bucket_vram_limit = compute_bucket_vram_limit_gb(jobs)
        compile_dit = bool(rep.get("compile_dit", False))
        compile_mode = str(rep.get("compile_mode", "auto"))

        lora_stats: dict[str, Any] = {}
        dope_stats: dict[str, Any] = {}
        offload_stats: dict[str, Any] = {"mode": "auto_vram"}
        compile_stats: dict[str, Any] = {"compile_dit": False}
        offloader: PinnedAsyncBlockOffloader | None = None

        if offload_mode == "pinned_async" and is_w4a8:
            pipe = MiniMaxH3Pipeline(device="cuda", torch_dtype=torch.bfloat16)
            dit_model, offloader, offload_stats = PinnedAsyncBlockOffloader.load_w4a8_dit_direct(
                dit_path,
                device="cuda",
                compute_dtype=torch.bfloat16,
                resident_vram_gb=effective_resident_gb,
                offload_token_refiner=True,
                pin_token_refiner=False,
                pin_memory=True,
            )
            pipe.dit = dit_model
            pipe.vram_management_enabled = False
            stage_ctx["objs"].append(offloader)
            stage_ctx["objs"].append(pipe)
            del dit_model
        elif is_w4a8:
            pipe = MiniMaxH3Pipeline(device="cuda", torch_dtype=torch.bfloat16)
            stage_ctx["objs"].append(pipe)
            pipe.dit = _load_w4a8_dit(
                dit_path,
                _vram_cfg(torch.bfloat16),
                vram_limit=bucket_vram_limit,
            )
            pipe.vram_management_enabled = pipe.check_vram_management_state()
        else:
            pipe = MiniMaxH3Pipeline.from_pretrained(
                torch_dtype=torch.bfloat16,
                device="cuda",
                model_configs=[
                    ModelConfig(path=dit_path, **_vram_cfg(torch.bfloat16)),
                ],
                processor_config=None,
                vram_limit=bucket_vram_limit,
                redirect_common_files=False,
            )
            stage_ctx["objs"].append(pipe)
            if offload_mode == "pinned_async":
                offloader = PinnedAsyncBlockOffloader(
                    pipe.dit,
                    device="cuda",
                    resident_vram_gb=effective_resident_gb,
                    offload_token_refiner=True,
                    pin_token_refiner=False,
                    pin_memory=True,
                )
                offload_stats = offloader.attach()
                pipe.vram_management_enabled = False
                stage_ctx["objs"].insert(0, offloader)

        assert (
            pipe.video_vae is None and pipe.audio_vae is None and pipe.text_encoder is None
        ), "Phase 2 mutual-exclusion violation: DiT cannot coexist with VAE or TextEncoder"

        pin_memory = bool(rep.get("pin_memory", env_guard.PIN_MEMORY))
        turbo_strength = float(rep.get("turbo_lora_strength", 1.0))

        if rep["paths"].get("turbo_lora"):
            lora_state, conv_stats = load_turbo_lora_state(rep["paths"]["turbo_lora"])
            if offloader is not None:
                _, hook_stats = offloader.attach_turbo_lora(
                    lora_state, strength=turbo_strength
                )
                offload_stats = offloader.stats
            else:
                lora_handles, hook_stats = attach_lora_hooks(
                    pipe.dit, lora_state, strength=turbo_strength, pin_memory=pin_memory
                )
                stage_ctx["handles"].extend(lora_handles)
                del lora_handles
            lora_stats = {**conv_stats, **hook_stats, "strength": turbo_strength}
            del lora_state

        if rep.get("enable_dope_ref") and rep["paths"].get("dope_ref_lora"):
            dope_adapter = DopeRefAdapter(rep["paths"]["dope_ref_lora"], pin_memory=pin_memory)
            stage_ctx["objs"].append(dope_adapter)
            dope_stats = dope_adapter.attach(
                pipe.dit,
                strength=float(rep.get("dope_ref_strength", 1.0)),
                base_model_name=Path(dit_path).name,
            )
            dope_adapter = None

        use_block_compile = False
        if compile_dit and offloader is not None:
            if rep.get("enable_dope_ref"):
                logger.warning(
                    "compile_dit=True skipped because DopeRef forward hooks are active on DiT blocks."
                )
            else:
                compile_stats = offloader.enable_block_compile(
                    compile_mode=compile_mode, fullgraph=True
                )
                use_block_compile = True

        bucket_load_s = round(time.perf_counter() - t_load0, 2)
        shared_stats = {
            "lora_stats": lora_stats,
            "dope_ref_stats": dope_stats,
            "offload_stats": offload_stats,
            "compile_stats": compile_stats,
        }
        return (
            pipe,
            offloader,
            shared_stats,
            use_block_compile,
            is_w4a8,
            effective_resident_gb,
            bucket_load_s,
        )

    @torch.no_grad()
    def _run_phase2_single_job(
        self,
        *,
        item: BatchJobItem,
        pipe: Any,
        offloader: PinnedAsyncBlockOffloader | None,
        phase2_units: list[Any],
        park_state: _DitParkState,
        shared_stats: dict[str, Any],
        is_w4a8: bool,
        effective_resident_gb: float,
        bucket_load_s: float,
        single_job_bucket: bool,
    ) -> dict[str, Any]:
        req = item.req
        job_id = item.job_id
        segment_dir = item.segments_dir
        segments = int(req.get("segments", 1))
        refine_plan = _refine_plan(req)

        t_job0 = time.perf_counter()
        self._write_running(job_id, req, "phase2_dit_sample")

        # Load per-job disk checkpoints before touching GPU
        text_bundle = torch.load(item.text_bundle_path, map_location="cpu", weights_only=True)
        cond_bundle: dict[str, Any] = {}
        if item.has_condition_images and item.cond_anchors_path.is_file():
            cond_bundle = torch.load(item.cond_anchors_path, map_location="cpu", weights_only=False)
            _strip_cond_pil_images(cond_bundle)

        # Lazy resume if previous refine job left DiT parked on CPU
        if park_state.suspended:
            try:
                self._resume_dit(pipe, offloader)
            except Exception as exc:
                raise _BucketPoisonError(
                    f"Phase 2 _resume_dit failed before job {job_id}: {exc}"
                ) from exc
            park_state.suspended = False

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        job_w4a8_op_start = get_w4a8_op_call_count()
        step_times_s: list[float] = []
        vram_driver_peak_gb = 0.0
        layer_states: dict[str, int] = {}
        refine_stats: dict[str, Any] = {}
        w4a8_stats: dict[str, Any] = {}

        prompt_embeds = text_bundle["prompt_embeds"]
        text_token_tags = text_bundle["text_token_tags"]
        neg_prompt_embeds = text_bundle.get("neg_prompt_embeds")
        neg_text_token_tags = text_bundle.get("neg_text_token_tags")
        keyframe_cond_anchor = cond_bundle.get("keyframe_cond_anchor")
        keyframe_indices = cond_bundle.get("keyframe_indices")
        ref_blocks = cond_bundle.get("ref_blocks")
        ref_visual_anchor = cond_bundle.get("ref_visual_anchor")
        ref_audio_anchor = cond_bundle.get("ref_audio_anchor")

        raw_split_override = req.get("alloc_max_split_size_mb")
        if raw_split_override is not None:
            scoped_split_mb: int | None = int(raw_split_override)
        else:
            scoped_split_mb = env_guard.ALLOC_MAX_SPLIT_BY_NUM_FRAMES.get(
                int(req["num_frames"])
            )
        if (
            scoped_split_mb is not None
            and scoped_split_mb != env_guard.DEFAULT_ALLOC_MAX_SPLIT_MB
        ):
            logger.info(
                "Phase 2 [%s] applying scoped allocator max_split_size_mb=%d (num_frames=%s, default=%d)",
                job_id,
                scoped_split_mb,
                req["num_frames"],
                env_guard.DEFAULT_ALLOC_MAX_SPLIT_MB,
            )

        try:
            with env_guard.allocator_max_split_scope(scoped_split_mb):
                for seg_idx in range(segments):
                    self._write_running(job_id, req, f"phase2_dit_seg_{seg_idx + 1}_of_{segments}")

                    pin_latents = None
                    audio_pin = None
                    audio_pin_mask = None
                    actual_context_frames = int(req["context_frames"])
                    if seg_idx > 0:
                        prev_v_lat, prev_a_lat, _ = load_segment_latents(segment_dir, seg_idx - 1)
                        src_a_4d = (
                            prev_a_lat.permute(1, 0, 2).unsqueeze(0)
                            if prev_a_lat.ndim == 3
                            else prev_a_lat
                        )
                        video_prefix, audio_prefix, prefix_mask, plan = masked_av_prefix(
                            prev_v_lat,
                            src_a_4d,
                            target_video_steps=prev_v_lat.shape[2],
                            target_audio_steps=src_a_4d.shape[-1],
                            context_frames=req["context_frames"],
                            audio_tail_carryover=req["audio_tail_carryover"],
                            audio_feather_ticks=req["audio_feather_ticks"],
                        )
                        pin_latents = video_prefix.contiguous()
                        audio_pin = audio_prefix[0].permute(1, 0, 2).contiguous()
                        audio_pin_mask = prefix_mask[0].permute(1, 0, 2)
                        actual_context_frames = plan["actual_context_frames"]
                        del prev_v_lat, prev_a_lat, src_a_4d, video_prefix, audio_prefix, prefix_mask

                    pipe.scheduler.set_timesteps(req["steps"], shift=req["flow_shift"])
                    pipe.scheduler_audio.set_timesteps(req["steps"], shift=req["audio_flow_shift"])

                    inputs_posi: dict[str, Any] = {
                        "prompt": req["prompt"],
                        "prompt_embeds": prompt_embeds.to(pipe.device, torch.bfloat16),
                        "text_token_tags": text_token_tags.to(pipe.device, torch.long),
                        "codecopsd_text_keep": None,
                    }
                    inputs_nega: dict[str, Any] = {"negative_prompt": " "}
                    if neg_prompt_embeds is not None and neg_text_token_tags is not None:
                        inputs_nega["prompt_embeds"] = neg_prompt_embeds.to(pipe.device, torch.bfloat16)
                        inputs_nega["text_token_tags"] = neg_text_token_tags.to(pipe.device, torch.long)
                        inputs_nega["codecopsd_text_keep"] = None

                    use_kf = seg_idx == 0 and keyframe_cond_anchor is not None
                    inputs_shared: dict[str, Any] = {
                        "cfg_scale": req["cfg_scale"],
                        "height": req["height"],
                        "width": req["width"],
                        "num_frames": req["num_frames"],
                        "seed": req["seed"] + seg_idx,
                        "rand_device": "cpu",
                        "tiled": req["tiled_decode"],
                        "tile_size": req["tile_size"],
                        "tile_overlap": req["tile_overlap"],
                        "tile_decode_batch_size": 32,
                        "tile_encode_batch_size": 4,
                        "use_gradient_checkpointing": False,
                        "use_gradient_checkpointing_offload": False,
                        "keyframes": None,
                        "keyframe_indices": keyframe_indices if use_kf else None,
                        "keyframe_cond_anchor": (
                            keyframe_cond_anchor.to(pipe.device, torch.bfloat16) if use_kf else None
                        ),
                        "references": None,
                        "ref_blocks": ref_blocks,
                        "ref_visual_anchor": (
                            ref_visual_anchor.to(pipe.device, torch.bfloat16)
                            if ref_visual_anchor is not None
                            else None
                        ),
                        "ref_audio_anchor": (
                            ref_audio_anchor.to(pipe.device, torch.bfloat16)
                            if ref_audio_anchor is not None
                            else None
                        ),
                        "ref_image_short_edge": int(req.get("ref_image_short_edge", 768)),
                        "ref_video_short_edge": 768,
                        "ref_video_max_pixels": 768 * 1344,
                        "codecopsd": False,
                        "control_video": None,
                        "control_scale": 1.0,
                        "controlnet_compress": None,
                        "retake_video": None,
                        "frame_regions_to_retake": None,
                        "pin_latents": pin_latents,
                        "retake_audio": None,
                        "seconds_regions_to_retake": None,
                        "imgvid_cond_noise_aug": float(
                            req.get("cond_timestep", pipe.imgvid_cond_noise_aug)
                        ),
                        "audio_cond_noise_aug": pipe.audio_cond_noise_aug,
                        "text_embedding": None,
                    }

                    for unit in phase2_units:
                        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
                            unit, pipe, inputs_shared, inputs_posi, inputs_nega
                        )

                    if audio_pin is not None and audio_pin_mask is not None:
                        target_a = inputs_shared["audio_latents"]
                        in_a = torch.zeros_like(target_a)
                        n_a = min(int(audio_pin.shape[-1]), int(target_a.shape[-1]))
                        in_a[..., :n_a] = audio_pin[..., :n_a].to(
                            device=target_a.device, dtype=target_a.dtype
                        )
                        mask_a = torch.ones(
                            (target_a.shape[0], 1, target_a.shape[-1]),
                            device=target_a.device,
                            dtype=target_a.dtype,
                        )
                        mask_a[..., :n_a] = audio_pin_mask[..., :n_a].to(
                            device=target_a.device, dtype=target_a.dtype
                        )
                        inputs_shared["input_latents_audio"] = in_a
                        inputs_shared["denoise_mask_audio"] = mask_a
                        del target_a, in_a, mask_a

                    if offloader is None:
                        pipe.load_models_to_device(pipe.in_iteration_models)
                    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
                    for step_i, ts_v in enumerate(pipe.scheduler.timesteps):
                        ts0 = time.perf_counter()
                        tv = ts_v.unsqueeze(0).to(dtype=torch.float32, device=pipe.device)
                        ta = pipe.scheduler_audio.timesteps[step_i].unsqueeze(0).to(
                            dtype=torch.float32, device=pipe.device
                        )
                        pred = pipe.cfg_guided_model_fn(
                            pipe.model_fn,
                            req["cfg_scale"],
                            inputs_shared,
                            inputs_posi,
                            inputs_nega,
                            **models,
                            timestep_video=tv,
                            timestep_audio=ta,
                            return_video_features=False,
                        )
                        pv, pa = pred[:2]
                        inputs_shared["video_latents"] = pipe.step(
                            pipe.scheduler,
                            inputs_shared["video_latents"],
                            step_i,
                            noise_pred=pv,
                            inpaint_mask=inputs_shared.get("denoise_mask_video"),
                            input_latents=inputs_shared.get("input_latents_video"),
                        )
                        inputs_shared["audio_latents"] = pipe.step(
                            pipe.scheduler_audio,
                            inputs_shared["audio_latents"],
                            step_i,
                            noise_pred=pa,
                            inpaint_mask=inputs_shared.get("denoise_mask_audio"),
                            input_latents=inputs_shared.get("input_latents_audio"),
                        )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            drv_used = _sample_driver_used_gb()
                            if drv_used > vram_driver_peak_gb:
                                vram_driver_peak_gb = drv_used
                        step_dt = round(time.perf_counter() - ts0, 3)
                        step_times_s.append(step_dt)
                        logger.info(
                            "Phase 2 [%s] seg %d/%d step %d/%d: %.3fs (hip_peak=%.3f GiB)",
                            job_id,
                            seg_idx + 1,
                            segments,
                            step_i + 1,
                            len(pipe.scheduler.timesteps),
                            step_dt,
                            vram_driver_peak_gb,
                        )
                        if seg_idx == 0 and step_i == 0:
                            layer_states = _count_dit_layer_states(pipe.dit)
                        del pred, pv, pa

                    v_lat = inputs_shared["video_latents"].detach().cpu()
                    a_lat = inputs_shared["audio_latents"].detach().cpu()
                    seg_extra_meta: dict[str, Any] = {}
                    if refine_plan is not None and seg_idx == 0:
                        save_segment_latents(
                            item.segments_base_dir,
                            0,
                            v_lat,
                            a_lat,
                            {"seed": req["seed"], "preset": req["preset"], "stage": "base_1st_pass"},
                        )
                        models = inputs_shared = inputs_posi = inputs_nega = None
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        refine_out = self._run_refine_pass(
                            req=req,
                            job_id=job_id,
                            pipe=pipe,
                            offloader=offloader,
                            phase2_units=phase2_units,
                            base_v=v_lat,
                            base_a=a_lat,
                            prompt_embeds=prompt_embeds,
                            text_token_tags=text_token_tags,
                            neg_prompt_embeds=neg_prompt_embeds,
                            neg_text_token_tags=neg_text_token_tags,
                            park_state=park_state,
                        )
                        v_lat, a_lat = refine_out["video"], refine_out["audio"]
                        refine_stats = refine_out["stats"]
                        vram_driver_peak_gb = max(
                            vram_driver_peak_gb, float(refine_stats["driver_peak_gb"])
                        )
                        seg_extra_meta = {
                            "width": int(req["out_width"]),
                            "height": int(req["out_height"]),
                            "refine_steps": int(refine_plan["steps"]),
                        }
                        del refine_out
                    save_segment_latents(
                        segment_dir,
                        seg_idx,
                        v_lat,
                        a_lat,
                        {
                            "seed": req["seed"] + seg_idx,
                            "preset": req["preset"],
                            "actual_context_frames": actual_context_frames,
                            **seg_extra_meta,
                        },
                    )
                    del (
                        v_lat,
                        a_lat,
                        pin_latents,
                        audio_pin,
                        audio_pin_mask,
                        models,
                        inputs_shared,
                        inputs_posi,
                        inputs_nega,
                    )
                    gc.collect()

            if is_w4a8:
                w4a8_stats = collect_w4a8_stats(pipe.dit, op_calls_start=job_w4a8_op_start)
                if not (
                    w4a8_stats["is_native_hip"]
                    and w4a8_stats["w4a8_layers"] > 0
                    and w4a8_stats["w4a8_hip_calls"] > 0
                ):
                    raise RuntimeError(
                        f"W4A8 native HIP execution assertion failed: {w4a8_stats}"
                    )
        finally:
            text_bundle.clear()
            cond_bundle.clear()

        compile_stats = (
            offloader.get_compile_stats()
            if offloader is not None
            else dict(shared_stats.get("compile_stats", {"compile_dit": False}))
        )
        offload_stats = (
            {**offloader.stats, "effective_resident_gb": effective_resident_gb}
            if offloader is not None
            else dict(shared_stats.get("offload_stats", {"mode": "auto_vram"}))
        )
        segment_files = (
            sorted(
                p.name
                for p in segment_dir.iterdir()
                if p.is_file() and not p.name.endswith(".tmp")
            )
            if segment_dir.is_dir()
            else []
        )
        steady_step_s = (
            round(float(np.median(step_times_s[1:])), 3)
            if len(step_times_s) > 1
            else (round(step_times_s[0], 3) if step_times_s else 0.0)
        )
        job_elapsed_s = round(time.perf_counter() - t_job0, 2)
        elapsed_s = round(job_elapsed_s + (bucket_load_s if single_job_bucket else 0.0), 2)
        return {
            "elapsed_s": elapsed_s,
            "job_elapsed_s": job_elapsed_s,
            "bucket_load_s": bucket_load_s,
            "step_times_s": step_times_s,
            "steady_step_s": steady_step_s,
            "vram_driver_peak_gb": round(vram_driver_peak_gb, 3),
            "post_free_ram_gb": None,
            "segment_files": segment_files,
            "lora_stats": dict(shared_stats.get("lora_stats", {})),
            "dope_ref_stats": dict(shared_stats.get("dope_ref_stats", {})),
            "w4a8_stats": w4a8_stats,
            "offload_stats": offload_stats,
            "compile_stats": compile_stats,
            "refine_stats": refine_stats,
            "dit_layer_states": layer_states,
        }

    @torch.no_grad()
    def _run_phase2_dit_sample_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]:
        """Phase 2 batch: Load DiT (+ LoRA/DopeRef) ONCE per bucket and sample serially."""
        if not jobs:
            return {"succeeded": 0, "failed": 0, "bucket_poisoned": False, "release_diag": None}

        park_state = _DitParkState(suspended=False)
        succeeded_jobs: list[BatchJobItem] = []
        failed_count = 0
        bucket_poisoned = False
        poison_error = ""
        use_block_compile = False

        with self._stage("phase2_dit_sample", self.PHASE2_MIN_FREE_RAM_GB) as st:
            try:
                with env_guard.attention_scope("sage_attention"):
                    pipe = None
                    offloader = None
                    try:
                        (
                            pipe,
                            offloader,
                            shared_stats,
                            use_block_compile,
                            is_w4a8,
                            effective_resident_gb,
                            bucket_load_s,
                        ) = self._load_phase2_bucket_models(jobs, stage_ctx=st)
                    except Exception as exc:
                        err_msg = f"Phase 2 bucket load failed ({type(exc).__name__}): {exc}"
                        logger.exception(err_msg)
                        for item in jobs:
                            self._fail_job(item, "phase2", err_msg)
                            failed_count += 1
                        pipe = None
                        offloader = None
                        st["ok"] = True
                    else:
                        phase2_units = [
                            u for u in pipe.units if u.__class__.__name__ in _PHASE2_ALLOWED_UNITS
                        ]
                        distinct_shapes = {
                            (
                                int(j.req["width"]),
                                int(j.req["height"]),
                                int(j.req["num_frames"]),
                            )
                            for j in jobs
                        }
                        use_static_shape_scope = any(j.refine_enabled for j in jobs) or (
                            len(distinct_shapes) > 1
                        )
                        attn_compile_ctx = (
                            compiled_varlen_sageattn_scope()
                            if (use_block_compile or (offloader is not None and is_w4a8))
                            else contextlib.nullcontext()
                        )
                        single_job = len(jobs) == 1

                        with _static_shape_compile_scope(use_static_shape_scope), attn_compile_ctx:
                            for item in jobs:
                                item.state.status = "running"
                                if bucket_poisoned:
                                    self._fail_job(item, "phase2", f"Bucket aborted: {poison_error}")
                                    failed_count += 1
                                    continue
                                try:
                                    job_metrics = self._run_phase2_single_job(
                                        item=item,
                                        pipe=pipe,
                                        offloader=offloader,
                                        phase2_units=phase2_units,
                                        park_state=park_state,
                                        shared_stats=shared_stats,
                                        is_w4a8=is_w4a8,
                                        effective_resident_gb=effective_resident_gb,
                                        bucket_load_s=bucket_load_s,
                                        single_job_bucket=single_job,
                                    )
                                except _BucketPoisonError as exc:
                                    poison_error = str(exc)
                                    bucket_poisoned = True
                                    logger.exception("Phase 2 bucket poisoned on job %s", item.job_id)
                                    self._fail_job(item, "phase2", poison_error)
                                    failed_count += 1
                                except Exception as exc:
                                    err_msg = f"{type(exc).__name__}: {exc}"
                                    logger.exception("Phase 2 job %s failed", item.job_id)
                                    self._fail_job(item, "phase2", err_msg)
                                    failed_count += 1
                                else:
                                    item.state.phase2_ok = True
                                    item.state.current_stage = "phase2_done"
                                    item.state.phase_metrics["phase2"] = job_metrics
                                    item.state.save_atomic(item.state_path)
                                    succeeded_jobs.append(item)

                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                                    torch.cuda.empty_cache()

                        pipe = None
                        offloader = None
                        st["ok"] = True
            finally:
                if use_block_compile:
                    try:
                        import torch._dynamo as _dynamo

                        _dynamo.reset()
                    except Exception:
                        pass

        post_free_ram_gb = st["diag"]["free_ram_gb"] if st["diag"] else None
        for item in succeeded_jobs:
            item.state.phase_metrics["phase2"]["post_free_ram_gb"] = post_free_ram_gb
            item.state.save_atomic(item.state_path)

        return {
            "succeeded": len(succeeded_jobs),
            "failed": failed_count,
            "bucket_poisoned": bucket_poisoned,
            "release_diag": st["diag"],
        }

    # -----------------------------------------------------------------------
    # Stage 4: Phase 2 refine (latent upscale -> DiT partial denoise -> latent upscale)
    # -----------------------------------------------------------------------

    @staticmethod
    def _suspend_dit(pipe: Any, offloader: PinnedAsyncBlockOffloader | None) -> dict[str, Any]:
        """Park the DiT off the GPU (no checkpoint re-read): pinned_async host-park or DiffSynth offload."""
        if offloader is not None:
            return offloader.suspend_gpu()
        t0 = time.perf_counter()
        before = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        pipe.load_models_to_device([])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        return {
            "mode": "auto_vram",
            "vram_allocated_before_gb": round(before, 3),
            "vram_allocated_after_gb": round(after, 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    @staticmethod
    def _resume_dit(pipe: Any, offloader: PinnedAsyncBlockOffloader | None) -> dict[str, Any]:
        if offloader is not None:
            return offloader.resume_gpu()
        t0 = time.perf_counter()
        pipe.load_models_to_device(list(pipe.in_iteration_models))
        return {"mode": "auto_vram", "elapsed_s": round(time.perf_counter() - t0, 3)}

    @torch.no_grad()
    def _run_refine_pass(
        self,
        *,
        req: dict[str, Any],
        job_id: str,
        pipe: Any,
        offloader: PinnedAsyncBlockOffloader | None,
        phase2_units: list[Any],
        base_v: torch.Tensor,
        base_a: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        neg_prompt_embeds: torch.Tensor | None,
        neg_text_token_tags: torch.Tensor | None,
        park_state: _DitParkState | None = None,
    ) -> dict[str, Any]:
        """Stage 4 (scheme B), strictly inside Phase 2 and ``segments == 1``."""
        plan = _refine_plan(req)
        assert plan is not None
        t_refine0 = time.perf_counter()
        steps = int(plan["steps"])
        T = int(base_v.shape[2])
        mid_h, mid_w = latent_spatial_size(plan["mid_width"], plan["mid_height"])
        fin_h, fin_w = latent_spatial_size(plan["final_width"], plan["final_height"])
        up_path = req["paths"]["latent_upscaler"]
        audio_mode = str(plan.get("audio_mode", "clean"))
        stats: dict[str, Any] = {
            "steps": steps,
            "base_size_px": [int(req["width"]), int(req["height"])],
            "mid_size_px": [int(plan["mid_width"]), int(plan["mid_height"])],
            "final_size_px": [int(plan["final_width"]), int(plan["final_height"])],
            "audio_mode": audio_mode,
            "suspend": [],
            "resume": [],
            "upscale": [],
            "step_times_s": [],
            "driver_peak_gb": 0.0,
        }
        gib = 1024 ** 3

        up_device = "cuda" if torch.cuda.is_available() else "cpu"
        up_dtype = torch.float16 if up_device == "cuda" else torch.float32

        def _upscale(lat: torch.Tensor, size_hw: tuple[int, int], label: str) -> torch.Tensor:
            self._write_running(job_id, req, f"phase2_refine_upscale_{label}")
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with load_latent_upscaler(up_path, device=up_device, dtype=up_dtype) as up:
                t_run = time.perf_counter()
                out = up(lat.to(up_device), (T, int(size_hw[0]), int(size_hw[1]))).float().cpu()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                run_s = time.perf_counter() - t_run
                drv = _sample_driver_used_gb()
                peak_alloc_gb = torch.cuda.max_memory_allocated() / gib if torch.cuda.is_available() else 0.0
            alloc_after_gb = torch.cuda.memory_allocated() / gib if torch.cuda.is_available() else 0.0
            stats["driver_peak_gb"] = max(stats["driver_peak_gb"], drv)
            stats["upscale"].append(
                {
                    "label": label,
                    "size_latent": [T, int(size_hw[0]), int(size_hw[1])],
                    "run_s": round(run_s, 3),
                    "total_s": round(time.perf_counter() - t0, 3),
                    "peak_alloc_gb": round(peak_alloc_gb, 3),
                    "driver_used_gb": round(drv, 3),
                    "alloc_after_release_gb": round(alloc_after_gb, 3),
                }
            )
            return out

        def _upscale_parked(
            lat: torch.Tensor, size_hw: tuple[int, int], label: str, *, resume: bool = True
        ) -> torch.Tensor:
            self._write_running(job_id, req, f"phase2_refine_suspend_dit_{label}")
            try:
                suspend_info = self._suspend_dit(pipe, offloader)
            except Exception as exc:
                if park_state is not None:
                    raise _BucketPoisonError(
                        f"_suspend_dit failed during refine {label}: {exc}"
                    ) from exc
                raise
            if park_state is not None:
                park_state.suspended = True
            stats["suspend"].append(suspend_info)

            out = _upscale(lat, size_hw, label)

            if resume:
                try:
                    resume_info = self._resume_dit(pipe, offloader)
                except Exception as exc:
                    if park_state is not None:
                        raise _BucketPoisonError(
                            f"_resume_dit failed during refine {label}: {exc}"
                        ) from exc
                    raise
                if park_state is not None:
                    park_state.suspended = False
                stats["resume"].append(resume_info)
            return out

        base_dtype = base_v.dtype
        if steps == 0:
            z_final = _upscale_parked(base_v, (fin_h, fin_w), "final", resume=False)
            stats["elapsed_s"] = round(time.perf_counter() - t_refine0, 2)
            return {"video": z_final.to(base_dtype), "audio": base_a, "stats": stats}

        z_mid = _upscale_parked(base_v, (mid_h, mid_w), "mid", resume=True)

        # ---- 2nd-pass partial denoise at the mid resolution (audio fully locked) ----
        self._write_running(job_id, req, "phase2_refine_denoise")
        sched, sched_a = pipe.scheduler, pipe.scheduler_audio
        sched.set_timesteps(steps, denoising_strength=float(plan["strength"]), shift=float(plan["shift"]))
        if plan.get("sigmas"):
            apply_refine_sigmas(sched, list(plan["sigmas"]))
        sched_a.set_timesteps(
            steps, denoising_strength=float(plan["strength"]), shift=float(req["audio_flow_shift"])
        )
        stats["sigmas"] = [round(float(s), 5) for s in sched.sigmas.tolist()]
        stats["timesteps"] = [round(float(t), 3) for t in sched.timesteps.tolist()]

        inputs_posi: dict[str, Any] = {
            "prompt": req["prompt"],
            "prompt_embeds": prompt_embeds.to(pipe.device, torch.bfloat16),
            "text_token_tags": text_token_tags.to(pipe.device, torch.long),
            "codecopsd_text_keep": None,
        }
        inputs_nega: dict[str, Any] = {"negative_prompt": " "}
        if neg_prompt_embeds is not None and neg_text_token_tags is not None:
            inputs_nega["prompt_embeds"] = neg_prompt_embeds.to(pipe.device, torch.bfloat16)
            inputs_nega["text_token_tags"] = neg_text_token_tags.to(pipe.device, torch.long)
            inputs_nega["codecopsd_text_keep"] = None
        inputs_shared: dict[str, Any] = {
            "cfg_scale": req["cfg_scale"],
            "height": int(plan["mid_height"]),
            "width": int(plan["mid_width"]),
            "num_frames": req["num_frames"],
            "seed": int(req["seed"]) + 1,
            "rand_device": "cpu",
            "tiled": req["tiled_decode"],
            "tile_size": req["tile_size"],
            "tile_overlap": req["tile_overlap"],
            "tile_decode_batch_size": 32,
            "tile_encode_batch_size": 4,
            "use_gradient_checkpointing": False,
            "use_gradient_checkpointing_offload": False,
            "keyframes": None,
            "keyframe_indices": None,
            "keyframe_cond_anchor": None,
            "references": None,
            "ref_blocks": None,
            "ref_visual_anchor": None,
            "ref_audio_anchor": None,
            "ref_image_short_edge": int(req.get("ref_image_short_edge", 768)),
            "ref_video_short_edge": 768,
            "ref_video_max_pixels": 768 * 1344,
            "codecopsd": False,
            "control_video": None,
            "control_scale": 1.0,
            "controlnet_compress": None,
            "retake_video": None,
            "frame_regions_to_retake": None,
            "pin_latents": None,
            "retake_audio": None,
            "seconds_regions_to_retake": None,
            "imgvid_cond_noise_aug": float(req.get("cond_timestep", pipe.imgvid_cond_noise_aug)),
            "audio_cond_noise_aug": pipe.audio_cond_noise_aug,
            "text_embedding": None,
        }
        for unit in phase2_units:
            inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
                unit, pipe, inputs_shared, inputs_posi, inputs_nega
            )

        noise_v = inputs_shared["video_latents"]
        if tuple(noise_v.shape[-3:]) != (T, mid_h, mid_w):
            raise RuntimeError(
                f"refine latent grid mismatch: units produced {tuple(noise_v.shape)}, expected (..., {T}, {mid_h}, {mid_w})"
            )
        inputs_shared["video_latents"] = sched.add_noise(
            z_mid.to(noise_v.device, torch.float32), noise_v.float(), sched.timesteps[0]
        ).to(noise_v.dtype)
        del noise_v, z_mid
        base_audio = lock_audio_inputs(
            inputs_shared,
            base_a,
            mode=audio_mode,
            add_noise=sched_a.add_noise,
            timestep=sched_a.timesteps[0],
        )
        stats["audio_mask_max"] = float(inputs_shared["denoise_mask_audio"].abs().max().item())

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        peak = 0.0
        for step_i, ts_v in enumerate(sched.timesteps):
            ts0 = time.perf_counter()
            tv = ts_v.unsqueeze(0).to(dtype=torch.float32, device=pipe.device)
            if audio_mode == "clean":
                ta = torch.zeros(1, dtype=torch.float32, device=pipe.device)
            else:
                ta = sched_a.timesteps[step_i].unsqueeze(0).to(dtype=torch.float32, device=pipe.device)
            pred = pipe.cfg_guided_model_fn(
                pipe.model_fn,
                req["cfg_scale"],
                inputs_shared,
                inputs_posi,
                inputs_nega,
                **models,
                timestep_video=tv,
                timestep_audio=ta,
                return_video_features=False,
            )
            pv, pa = pred[:2]
            inputs_shared["video_latents"] = pipe.step(
                sched,
                inputs_shared["video_latents"],
                step_i,
                noise_pred=pv,
                inpaint_mask=inputs_shared.get("denoise_mask_video"),
                input_latents=inputs_shared.get("input_latents_video"),
            )
            inputs_shared["audio_latents"] = pipe.step(
                sched_a,
                inputs_shared["audio_latents"],
                step_i,
                noise_pred=pa,
                inpaint_mask=inputs_shared.get("denoise_mask_audio"),
                input_latents=inputs_shared.get("input_latents_audio"),
            )
            if audio_mode == "clean":
                inputs_shared["audio_latents"] = base_audio.clone()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            peak = max(peak, _sample_driver_used_gb())
            step_dt = round(time.perf_counter() - ts0, 3)
            stats["step_times_s"].append(step_dt)
            logger.info(
                "Phase 2 refine step %d/%d: %.3fs (hip_peak=%.3f GiB, sigma=%.4f)",
                step_i + 1,
                len(sched.timesteps),
                step_dt,
                peak,
                float(sched.sigmas[step_i]),
            )
            del pred, pv, pa
        stats["driver_peak_gb"] = max(stats["driver_peak_gb"], peak)
        z_ref = inputs_shared["video_latents"].detach().float().cpu()
        del models, inputs_shared, inputs_posi, inputs_nega, base_audio
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (fin_h, fin_w) != (mid_h, mid_w):
            z_final = _upscale_parked(z_ref, (fin_h, fin_w), "final", resume=False)
        else:
            z_final = z_ref
        stats["elapsed_s"] = round(time.perf_counter() - t_refine0, 2)
        return {"video": z_final.to(base_dtype), "audio": base_a, "stats": stats}

    # -----------------------------------------------------------------------
    # Phase 3A: Video VAE Decode ONLY -> temp_video.mp4
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _run_phase3a_single_job(
        self,
        item: BatchJobItem,
        pipe: Any,
        *,
        vae_mode: str,
        bucket_load_s: float,
        single_job_bucket: bool,
    ) -> dict[str, Any]:
        req = item.req
        job_id = item.job_id
        segment_dir = item.segments_dir
        temp_video_path = item.temp_video_path
        segments = int(req.get("segments", 1))

        t_job0 = time.perf_counter()
        self._write_running(job_id, req, "phase3a_video_decode")

        total_frames_written = 0
        total_freeze_trimmed_frames = 0
        freeze_trim_reports: list[dict[str, Any]] = []
        per_segment_trimmed_frames: dict[str, int] = {}
        auto_trim_enabled = bool(req.get("auto_trim_freeze_tail", True))
        freeze_hold = int(req.get("freeze_tail_hold", 12))
        freeze_margin = int(req.get("freeze_tail_safety_margin", 3))

        out_w = int(req.get("out_width", req["width"]))
        out_h = int(req.get("out_height", req["height"]))
        chunk_steps = phase3a_chunk_latent_steps(out_w, out_h)
        tile_batch = phase3a_tile_decode_batch_size(out_w, out_h)

        try:
            with _PyAVVideoOnlyWriter(
                temp_video_path,
                out_w,
                out_h,
                fps=req["fps"],
            ) as writer:
                for seg_idx in range(segments):
                    self._write_running(
                        job_id, req, f"phase3a_video_decode_seg_{seg_idx + 1}_of_{segments}"
                    )
                    v_lat, a_lat, seg_meta = load_segment_latents(segment_dir, seg_idx)
                    del a_lat
                    pipe.load_models_to_device(["video_vae"])
                    lat_t = int(v_lat.shape[2])
                    if lat_t > chunk_steps and (lat_t - 2) % 5 == 0:
                        chunk_frames: list[torch.Tensor] = []
                        c_start = 0
                        while c_start < lat_t:
                            c_end = min(lat_t, c_start + chunk_steps)
                            sub_frames = pipe.video_vae.decode_video(
                                v_lat[:, :, c_start:c_end].to(pipe.device, torch.float16),
                                dtype=torch.float16,
                                tiled=req["tiled_decode"],
                                tile_size=req["tile_size"],
                                tile_overlap=req["tile_overlap"],
                                tile_decode_batch_size=tile_batch,
                            )
                            sub_t = (
                                sub_frames[0].permute(1, 2, 3, 0)
                                if sub_frames.ndim == 5
                                else sub_frames
                            ).detach().cpu()
                            del sub_frames
                            if c_start > 0 and sub_t.shape[0] > 5:
                                sub_t = sub_t[5:]
                            chunk_frames.append(sub_t)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            if c_end >= lat_t:
                                break
                            c_start = c_end - 2
                        f_t = torch.cat(chunk_frames, dim=0)
                        frames = f_t
                        del chunk_frames
                    else:
                        frames = pipe.video_vae.decode_video(
                            v_lat.to(pipe.device, torch.float16),
                            dtype=torch.float16,
                            tiled=req["tiled_decode"],
                            tile_size=req["tile_size"],
                            tile_overlap=req["tile_overlap"],
                            tile_decode_batch_size=tile_batch,
                        )
                        f_t = frames[0].permute(1, 2, 3, 0) if frames.ndim == 5 else frames
                    if seg_idx > 0:
                        trim = int(seg_meta.get("actual_context_frames", req["context_frames"]))
                        f_t = f_t[trim:] if f_t.shape[0] > trim else f_t

                    f_t, trim_report = trim_frozen_tail_frames(
                        f_t,
                        enabled=auto_trim_enabled,
                        freeze_hold=freeze_hold,
                        safety_margin=freeze_margin,
                    )
                    trim_report["segment"] = seg_idx
                    freeze_trim_reports.append(trim_report)
                    seg_trimmed = int(trim_report.get("trimmed_frames", 0))
                    per_segment_trimmed_frames[str(seg_idx)] = seg_trimmed
                    total_freeze_trimmed_frames += seg_trimmed
                    if seg_trimmed > 0:
                        logger.info(
                            "Phase 3A [%s] seg %d/%d freeze-tail trimmed %d/%d frames "
                            "(frozen_tail=%d, rec_end=%d, kept=%d)",
                            job_id,
                            seg_idx + 1,
                            segments,
                            seg_trimmed,
                            trim_report["original_frames"],
                            trim_report["frozen_tail_frames"],
                            trim_report["recommended_end_frame"],
                            trim_report["kept_frames"],
                        )
                    else:
                        logger.info(
                            "Phase 3A [%s] seg %d/%d freeze-tail check: enabled=%s detected=%s frames=%d",
                            job_id,
                            seg_idx + 1,
                            segments,
                            auto_trim_enabled,
                            trim_report.get("freeze_detected", False),
                            trim_report["kept_frames"],
                        )

                    total_frames_written += writer.write_video_chunk(f_t)
                    del frames, f_t, v_lat
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except Exception:
            temp_video_path.unlink(missing_ok=True)
            raise

        job_elapsed_s = round(time.perf_counter() - t_job0, 2)
        elapsed_s = round(job_elapsed_s + (bucket_load_s if single_job_bucket else 0.0), 2)
        return {
            "elapsed_s": elapsed_s,
            "job_elapsed_s": job_elapsed_s,
            "bucket_load_s": bucket_load_s,
            "vae_mode": vae_mode,
            "total_frames_written": total_frames_written,
            "total_freeze_trimmed_frames": total_freeze_trimmed_frames,
            "per_segment_trimmed_frames": per_segment_trimmed_frames,
            "freeze_trim_reports": freeze_trim_reports,
            "post_free_ram_gb": None,
        }

    @torch.no_grad()
    def _run_phase3a_video_decode_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]:
        """Phase 3A batch: Load VideoVAE ONCE per vae_mode bucket and decode serially."""
        if not jobs:
            return {"succeeded": 0, "failed": 0, "release_diag": None}

        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        succeeded_jobs: list[BatchJobItem] = []
        failed_count = 0
        vae_path, use_int8_vae, vae_mode = _select_phase3a_video_vae(jobs[0].req)

        p3a_limits: list[float] = []
        for j in jobs:
            ow = int(j.req.get("out_width", j.req["width"]))
            oh = int(j.req.get("out_height", j.req["height"]))
            v = float(j.req["vram_limit_gb"])
            p3a_limits.append(min(v, 8.0) if (ow * oh > PHASE3A_LARGE_AREA_PX) else v)
        p3a_vram_limit = min(p3a_limits)

        with self._stage("phase3a_video_decode", self.PHASE2_MIN_FREE_RAM_GB) as st:
            with env_guard.attention_scope("sdpa"):
                t_load0 = time.perf_counter()
                pipe = None
                try:
                    pipe = MiniMaxH3Pipeline(device="cuda", torch_dtype=torch.float16)
                    st["objs"].append(pipe)
                    pipe.video_vae = _load_comfy_vae(
                        "video",
                        vae_path,
                        _vram_cfg(torch.float16),
                        vram_limit=p3a_vram_limit,
                        quantize_int8=use_int8_vae,
                    )
                    pipe.vram_management_enabled = pipe.check_vram_management_state()

                    assert (
                        pipe.dit is None and pipe.audio_vae is None and pipe.text_encoder is None
                    ), "Phase 3A mutual-exclusion violation: only video_vae may be loaded"
                except Exception as exc:
                    err_msg = f"Phase 3A bucket load failed ({type(exc).__name__}): {exc}"
                    logger.exception(err_msg)
                    for item in jobs:
                        self._fail_job(item, "phase3a", err_msg)
                        failed_count += 1
                    pipe = None
                    st["ok"] = True
                else:
                    bucket_load_s = round(time.perf_counter() - t_load0, 2)
                    single_job = len(jobs) == 1

                    for item in jobs:
                        item.state.status = "running"
                        try:
                            job_metrics = self._run_phase3a_single_job(
                                item,
                                pipe,
                                vae_mode=vae_mode,
                                bucket_load_s=bucket_load_s,
                                single_job_bucket=single_job,
                            )
                        except Exception as exc:
                            err_msg = f"{type(exc).__name__}: {exc}"
                            logger.exception("Phase 3A job %s failed", item.job_id)
                            self._fail_job(item, "phase3a", err_msg)
                            failed_count += 1
                        else:
                            item.state.phase3a_ok = True
                            item.state.current_stage = "phase3a_done"
                            item.state.phase_metrics["phase3a"] = job_metrics
                            item.state.save_atomic(item.state_path)
                            succeeded_jobs.append(item)

                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()

                    pipe = None
                    st["ok"] = True

        post_free_ram_gb = st["diag"]["free_ram_gb"] if st["diag"] else None
        for item in succeeded_jobs:
            item.state.phase_metrics["phase3a"]["post_free_ram_gb"] = post_free_ram_gb
            item.state.save_atomic(item.state_path)

        return {
            "succeeded": len(succeeded_jobs),
            "failed": failed_count,
            "release_diag": st["diag"],
        }

    # -----------------------------------------------------------------------
    # Phase 3B: Audio VAE Decode ONLY + zero-reencode MP4 muxing
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _run_phase3b_single_job(
        self,
        item: BatchJobItem,
        pipe: Any,
        *,
        bucket_load_s: float,
        single_job_bucket: bool,
    ) -> dict[str, Any]:
        req = item.req
        job_id = item.job_id
        segment_dir = item.segments_dir
        temp_video_path = item.temp_video_path
        output_path = item.output_path
        segments = int(req.get("segments", 1))
        trimmed_map = item.get_per_segment_trimmed_frames()

        t_job0 = time.perf_counter()
        self._write_running(job_id, req, "phase3b_audio_decode_mux")

        def _decode_seg_wave(seg_idx: int) -> torch.Tensor:
            v_lat, a_lat, seg_meta = load_segment_latents(segment_dir, seg_idx)
            del v_lat
            wave = decode_audio_with_halo(
                lambda z: pipe.audio_vae.decode_audio(
                    z.to(pipe.device, torch.float32), dtype=torch.float32
                ),
                a_lat,
                core_ticks=req["audio_halo_core_ticks"],
                halo_ticks=req["audio_halo_ticks"],
                sample_rate=req["audio_sample_rate"],
            )
            del a_lat
            if seg_idx > 0:
                trim_frames = int(seg_meta.get("actual_context_frames", req["context_frames"]))
                trim_samples = int(
                    round(trim_frames / float(req["fps"]) * req["audio_sample_rate"])
                )
                wave = wave[..., trim_samples:] if wave.shape[-1] > trim_samples else wave
            tail_trim_frames = int(trimmed_map.get(seg_idx, 0))
            if tail_trim_frames > 0:
                tail_trim_samples = int(
                    round(tail_trim_frames / float(req["fps"]) * req["audio_sample_rate"])
                )
                if 0 < tail_trim_samples < wave.shape[-1]:
                    wave = wave[..., :-tail_trim_samples]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return wave

        try:
            mux_stats = _mux_audio_onto_video_mp4(
                temp_video_path,
                output_path,
                _decode_seg_wave,
                segments=segments,
                audio_sample_rate=req["audio_sample_rate"],
                audio_channels=2,
            )
        except Exception:
            # Remove half-written output.mp4, keep temp_video.mp4 for resume
            output_path.unlink(missing_ok=True)
            raise

        if temp_video_path.exists():
            try:
                temp_video_path.unlink()
            except OSError as exc:
                logger.warning("Could not remove temp video %s: %s", temp_video_path, exc)

        job_elapsed_s = round(time.perf_counter() - t_job0, 2)
        elapsed_s = round(job_elapsed_s + (bucket_load_s if single_job_bucket else 0.0), 2)
        return {
            **mux_stats,
            "output_path": str(output_path),
            "elapsed_s": elapsed_s,
            "job_elapsed_s": job_elapsed_s,
            "bucket_load_s": bucket_load_s,
        }

    @torch.no_grad()
    def _run_phase3b_audio_decode_and_mux_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]:
        """Phase 3B batch: Load FP32 AudioVAE ONCE and decode/mux all jobs serially."""
        if not jobs:
            return {"succeeded": 0, "failed": 0, "release_diag": None}

        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        succeeded_jobs: list[BatchJobItem] = []
        failed_count = 0
        vram_limit = min(float(j.req["vram_limit_gb"]) for j in jobs)
        audio_vae_path = jobs[0].req["paths"]["audio_vae"]

        with self._stage("phase3b_audio_decode_mux", None) as st:
            t_load0 = time.perf_counter()
            pipe = None
            try:
                pipe = MiniMaxH3Pipeline(device="cuda", torch_dtype=torch.float32)
                st["objs"].append(pipe)
                pipe.audio_vae = _load_comfy_vae(
                    "audio",
                    audio_vae_path,
                    _vram_cfg(torch.float32),
                    vram_limit=vram_limit,
                )
                pipe.vram_management_enabled = pipe.check_vram_management_state()

                assert (
                    pipe.dit is None and pipe.video_vae is None and pipe.text_encoder is None
                ), "Phase 3B mutual-exclusion violation: only audio_vae may be loaded"

                pipe.load_models_to_device(["audio_vae"])
            except Exception as exc:
                err_msg = f"Phase 3B bucket load failed ({type(exc).__name__}): {exc}"
                logger.exception(err_msg)
                for item in jobs:
                    self._fail_job(item, "phase3b", err_msg)
                    failed_count += 1
                pipe = None
                st["ok"] = True
            else:
                bucket_load_s = round(time.perf_counter() - t_load0, 2)
                single_job = len(jobs) == 1

                for item in jobs:
                    item.state.status = "running"
                    try:
                        job_metrics = self._run_phase3b_single_job(
                            item,
                            pipe,
                            bucket_load_s=bucket_load_s,
                            single_job_bucket=single_job,
                        )
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        logger.exception("Phase 3B job %s failed", item.job_id)
                        self._fail_job(item, "phase3b", err_msg)
                        failed_count += 1
                    else:
                        item.state.phase3b_ok = True
                        item.state.current_stage = "phase3b_done"
                        item.state.phase_metrics["phase3b"] = job_metrics
                        item.state.telemetry = _memory_snapshot()
                        item.state.save_atomic(item.state_path)
                        succeeded_jobs.append(item)

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()

                pipe = None
                st["ok"] = True

        return {
            "succeeded": len(succeeded_jobs),
            "failed": failed_count,
            "release_diag": st["diag"],
        }

    # -----------------------------------------------------------------------
    # Orchestrator: BatchScheduler-backed batch & single-job entrypoints
    # -----------------------------------------------------------------------

    def run_batch_sync(
        self,
        normalized_requests: Sequence[dict[str, Any]],
        *,
        job_ids: Sequence[str | None] | None = None,
        case_ids: Sequence[str | None] | None = None,
        resume: bool = False,
        cleanup_intermediates: bool | None = None,
    ) -> BatchRunSummary:
        items = self.scheduler.build_items(
            normalized_requests,
            job_ids=job_ids,
            case_ids=case_ids,
            resume=resume,
            cleanup_intermediates=cleanup_intermediates,
        )
        try:
            summary = self.scheduler.run_batch(items, resume=resume)
        except MemoryError:
            snap = _memory_snapshot()
            for item in items:
                payload = build_job_result_payload(item)
                jid = payload.pop("job_id")
                if not payload.get("telemetry"):
                    payload["telemetry"] = snap
                self.store.write(jid, payload)
            raise
        for res in summary.results:
            jid = res["job_id"]
            payload = {k: v for k, v in res.items() if k != "job_id"}
            if not payload.get("telemetry"):
                payload["telemetry"] = _memory_snapshot()
            self.store.write(jid, payload)
        return summary

    def run_job_sync(
        self,
        normalized_request: dict[str, Any],
        *,
        job_id: str | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        jid = job_id or f"h3_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        summary = self.run_batch_sync(
            [normalized_request],
            job_ids=[jid],
            resume=resume,
        )
        res = summary.results[0]
        if res["status"] != "completed":
            raise RuntimeError(res.get("error") or f"Job {jid} failed")
        return res


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="MiniMax H3 local engine worker CLI")
    parser.add_argument("--preset", default="prod_8step_v12_768p")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--segments", type=int, default=1)
    parser.add_argument("--first-frame", default=None)
    parser.add_argument("--last-frame", default=None)
    parser.add_argument("--ref-image", default=None)
    parser.add_argument("--enable-dope-ref", action="store_true", default=None)
    parser.add_argument("--vram-limit-gb", type=float, default=None)
    parser.add_argument("--compile-dit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile-mode", default=None)
    parser.add_argument("--auto-trim-freeze-tail", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--skip-gpu-guard", action="store_true")
    args = parser.parse_args(argv)

    req: dict[str, Any] = {
        "preset": args.preset,
        "prompt": args.prompt,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "segments": args.segments,
        "first_frame": args.first_frame,
        "last_frame": args.last_frame,
        "ref_image": args.ref_image,
        "enable_dope_ref": args.enable_dope_ref,
    }
    if args.num_frames is not None:
        req["num_frames"] = args.num_frames
    if args.vram_limit_gb is not None:
        req["vram_limit_gb"] = args.vram_limit_gb
    if args.compile_dit is not None:
        req["compile_dit"] = args.compile_dit
    if args.compile_mode is not None:
        req["compile_mode"] = args.compile_mode
    if args.auto_trim_freeze_tail is not None:
        req["auto_trim_freeze_tail"] = args.auto_trim_freeze_tail

    check = validate_request(req, allow_overrides=True, skip_gpu_guard=args.skip_gpu_guard)
    if not check["ok"]:
        print(json.dumps(check, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2

    worker = H3EngineWorker()
    result = worker.run_job_sync(check["normalized"])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "H3EngineWorker",
    "InsufficientRAMError",
    "JobStore",
    "attach_lora_hooks",
    "convert_minimax_h3_turbo_lora",
    "load_turbo_lora_state",
    "release_stage",
]

if __name__ == "__main__":
    raise SystemExit(main())
