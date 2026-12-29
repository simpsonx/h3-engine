"""Stage memory telemetry, hook cleanup and RAM checks for H3 inference."""

from __future__ import annotations

import gc
import json
import logging
import os
from typing import Any

import psutil
import torch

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


class InsufficientRAMError(MemoryError):
    """Raised when available system RAM after ``release_stage`` is below threshold."""


def memory_snapshot() -> dict[str, float]:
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
    snap = memory_snapshot()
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


def sample_driver_used_gb() -> float:
    """Driver-level VRAM in use (GiB) on device 0; 0.0 when unavailable."""
    if not torch.cuda.is_available():
        return 0.0
    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        return (total_b - free_b) / (1024 ** 3)
    except Exception:
        return 0.0


def count_dit_layer_states(dit_model: torch.nn.Module | None) -> dict[str, int]:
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
