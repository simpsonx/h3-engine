"""Scoped Phase 2 acceleration helpers for 20G ``auto_vram`` on 64 GiB Windows ROCm ``gfx1201``.

Combines two R15-validated, zero-timing-event mechanisms strictly inside a single
Phase 2 job's DiT sampling window (never pins the full DiT checkpoint, never alters
the 14.5 GiB ``pinned_async`` ceiling, and never touches W4A8 / 32 GiB paths):

1. ``TwoTierPinnedRing``: bounded 512 MiB contiguous pinned host slab
   (``3 x 160 MiB`` large + ``128 x 256 KiB`` small) with per-slot non-timing
   ``torch.cuda.Event`` dependencies and ``query()``-first waits before slot reuse.
   Already-pinned tensors (e.g. ``turbo_lora`` with ``pin_memory=True``) and
   ``QuantizedTensor`` shells are forwarded verbatim to original ``Tensor.to``.
2. ``TailD2DCopyScratch``: two independent 4 KiB ``uint8`` GPU scratch buffers;
   issues ``dst.copy_(src)`` after qualifying DiT ``F.linear`` calls (``M >= min_m``)
   inside ``cfg_guided_model_fn`` without modifying outputs.

Module intentionally does NOT import ``torch`` at import time so ``validator`` and
``mcp_server`` remain zero-VRAM.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import Counter
from typing import Any

import psutil

logger = logging.getLogger("h3_engine.auto_vram_accel")

VALID_RING_MODES = ("none", "two_tier_512m")
LOCKED_DIT_KEY = "pruned_20g_fl2va"
LOCKED_VRAM_LIMIT_GB = 9.0
LOCKED_WIDTH = 832
LOCKED_HEIGHT = 480
LOCKED_NUM_FRAMES = 107
LOCKED_MAX_SEGMENTS = 2
MIN_HOST_TOTAL_RAM_GB = 56.0
MIN_PREFLIGHT_AVAIL_RAM_GB = 36.0
MIN_RUNTIME_AVAIL_RAM_GB = 20.0
REQUIRED_GFX_ARCH = "gfx1201"

RING_TOTAL_BYTES = 512 * 1024 * 1024
LARGE_NUM_SLOTS = 3
LARGE_SLOT_BYTES = 160 * 1024 * 1024
LARGE_REGION_BYTES = LARGE_NUM_SLOTS * LARGE_SLOT_BYTES  # 480 MiB

SMALL_NUM_SLOTS = 128
SMALL_SLOT_BYTES = 256 * 1024  # 256 KiB
SMALL_REGION_BYTES = SMALL_NUM_SLOTS * SMALL_SLOT_BYTES  # 32 MiB
assert LARGE_REGION_BYTES + SMALL_REGION_BYTES == RING_TOTAL_BYTES

_ACTIVE_LOCK = threading.Lock()


def check_auto_vram_accel_preflight(
    *,
    preset_name: str,
    ring_mode: str,
    tail_copy: bool,
    tail_min_m: int,
    tail_bytes: int,
    dit_name: str | None,
    offload_mode: str,
    compile_dit: bool,
    enable_dope_ref: bool,
    refine_enabled: bool,
    vram_limit_gb: float,
    pin_memory: bool,
    width: int,
    height: int,
    num_frames: int,
    segments: int,
    has_conditions: bool,
    platform_str: str | None = None,
    ram_total_gb: float | None = None,
    ram_avail_gb: float | None = None,
) -> list[str]:
    """Zero-VRAM preflight eligibility check for ``two_tier_512m`` / ``tail_copy``.

    Returns a list of readable error strings (empty when eligible).
    """
    if ring_mode not in VALID_RING_MODES:
        return [
            f"Unsupported dit_h2d_ring_mode {ring_mode!r}; expected one of {VALID_RING_MODES}."
        ]
    if ring_mode == "none" and not tail_copy:
        return []

    errors: list[str] = []
    if tail_min_m < 1:
        errors.append(f"dit_linear_tail_min_m must be >= 1, got {tail_min_m}.")
    if tail_bytes <= 0 or tail_bytes > 1024 * 1024:
        errors.append(f"dit_linear_tail_bytes must be in (0, 1048576], got {tail_bytes}.")

    if offload_mode != "auto_vram":
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration requires offload_mode='auto_vram' "
            f"(got {offload_mode!r}); cannot mix with 'pinned_async'."
        )
    if compile_dit:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration forbids compile_dit=True."
        )
    if dit_name != LOCKED_DIT_KEY:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration is locked to dit={LOCKED_DIT_KEY!r} "
            f"(got {dit_name!r})."
        )
    if enable_dope_ref:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration does not support enable_dope_ref=True yet."
        )
    if refine_enabled:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration does not support refine_enabled=True yet."
        )
    if abs(vram_limit_gb - LOCKED_VRAM_LIMIT_GB) > 1e-6:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration is locked to vram_limit_gb={LOCKED_VRAM_LIMIT_GB} "
            f"(got {vram_limit_gb}). Use 'long_continue_8step_v12' for other VRAM budgets."
        )
    if not pin_memory:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration requires pin_memory=True (for Turbo LoRA pairs)."
        )
    if (width, height) != (LOCKED_WIDTH, LOCKED_HEIGHT):
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration is validated only for "
            f"{LOCKED_WIDTH}x{LOCKED_HEIGHT} (got {width}x{height}); use 'long_continue_8step_v12' otherwise."
        )
    if num_frames != LOCKED_NUM_FRAMES:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration is validated only for "
            f"num_frames={LOCKED_NUM_FRAMES} (got {num_frames}); use 'long_continue_8step_v12' otherwise."
        )
    if segments < 1 or segments > LOCKED_MAX_SEGMENTS:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration is validated only for "
            f"segments in 1..{LOCKED_MAX_SEGMENTS} (got {segments}); use 'long_continue_8step_v12' otherwise."
        )
    if has_conditions:
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration has not been validated with "
            "first_frame/last_frame/ref_image conditioning; use 'long_continue_8step_v12' otherwise."
        )

    plat = sys.platform if platform_str is None else platform_str
    if plat != "win32":
        errors.append(
            f"Preset {preset_name!r} / 20G auto_vram acceleration is restricted to Windows ROCm gfx1201 "
            f"(got platform={plat!r}); use 'long_continue_8step_v12' instead."
        )

    if ram_total_gb is None or ram_avail_gb is None:
        vm = psutil.virtual_memory()
        if ram_total_gb is None:
            ram_total_gb = vm.total / (1024 ** 3)
        if ram_avail_gb is None:
            ram_avail_gb = vm.available / (1024 ** 3)

    if ram_total_gb < MIN_HOST_TOTAL_RAM_GB:
        errors.append(
            f"Preset {preset_name!r} requires a 64 GiB-class host (RAM >= {MIN_HOST_TOTAL_RAM_GB:.0f} GiB, "
            f"got {ram_total_gb:.2f} GiB); use 'long_continue_8step_v12' on 32 GiB hosts."
        )
    if ram_avail_gb < MIN_PREFLIGHT_AVAIL_RAM_GB:
        errors.append(
            f"Insufficient available RAM for {preset_name!r} "
            f"({ram_avail_gb:.2f} GiB < {MIN_PREFLIGHT_AVAIL_RAM_GB:.0f} GiB preflight floor). "
            "Close other workloads or use 'long_continue_8step_v12'."
        )
    return errors


def check_auto_vram_accel_runtime(
    device: Any,
    *,
    min_avail_ram_gb: float = MIN_RUNTIME_AVAIL_RAM_GB,
    platform_str: str | None = None,
    ram_avail_gb: float | None = None,
) -> tuple[bool, str | None, str | None]:
    """Runtime check inside Phase 2 before allocating pinned ring / GPU scratch.

    Returns ``(ok, fallback_reason_or_none, detected_gfx_arch_or_none)``.
    """
    plat = sys.platform if platform_str is None else platform_str
    if plat != "win32":
        return False, f"unsupported_platform:{plat}", None

    import torch

    if not torch.cuda.is_available():
        return False, "cuda_unavailable", None
    dev = torch.device(device)
    if dev.type != "cuda":
        return False, f"non_cuda_device:{dev}", None
    if getattr(torch.version, "hip", None) is None:
        return False, "not_rocm_hip", None

    dev_idx = dev.index if dev.index is not None else 0
    props = torch.cuda.get_device_properties(dev_idx)
    raw_arch = str(getattr(props, "gcnArchName", "") or "")
    arch = raw_arch.split(":", 1)[0].strip().lower()
    if arch != REQUIRED_GFX_ARCH:
        return False, f"unsupported_gfx_arch:{raw_arch or 'unknown'}", raw_arch or None

    avail = psutil.virtual_memory().available / (1024 ** 3) if ram_avail_gb is None else ram_avail_gb
    if avail < min_avail_ram_gb:
        return False, f"low_runtime_ram:{avail:.2f}GiB<{min_avail_ram_gb:.0f}GiB", raw_arch

    return True, None, raw_arch


_ALLOWED_TO_KWARGS = frozenset({"device", "dtype", "non_blocking", "copy", "memory_format"})


def _canonical_cuda_device(dev: Any) -> Any | None:
    import torch

    if dev is None:
        return None
    if isinstance(dev, str):
        if not dev.startswith("cuda"):
            return None
        try:
            d = torch.device(dev)
        except Exception:
            return None
    elif isinstance(dev, torch.device):
        d = dev
    else:
        return None
    if d.type != "cuda":
        return None
    if d.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device(f"cuda:{idx}")
    return d


def _parse_safe_to_dest(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any | None, Any | None, str | None]:
    """Parse only documented ``Tensor.to`` signatures targeting a CUDA device.

    Returns ``(canonical_cuda_device, dest_dtype, parse_issue)``.
    When ``parse_issue`` is non-None, callers MUST forward verbatim to ``orig_to``.
    """
    import torch

    if any(k not in _ALLOWED_TO_KWARGS for k in kwargs):
        return None, None, "unknown_kwargs"

    dest_dev: torch.device | None = None
    dest_dtype: torch.dtype | None = kwargs.get("dtype")
    if "device" in kwargs and kwargs["device"] is not None:
        if args:
            return None, None, "ambiguous_device_arg"
        raw_dev = kwargs["device"]
        if isinstance(raw_dev, (torch.device, str)):
            if isinstance(raw_dev, str) and not raw_dev.startswith("cuda"):
                return None, None, None
            if isinstance(raw_dev, torch.device) and raw_dev.type != "cuda":
                return None, None, None
            dest_dev = _canonical_cuda_device(raw_dev)
            if dest_dev is None:
                return None, None, "invalid_device_arg"
        else:
            return None, None, "invalid_device_arg"
    elif args:
        a0 = args[0]
        if isinstance(a0, (torch.device, str)):
            if len(args) > 4:
                return None, None, "unsupported_args"
            if len(args) >= 2:
                if args[1] is not None and not isinstance(args[1], torch.dtype):
                    return None, None, "unsupported_args"
                if "dtype" in kwargs and args[1] is not None:
                    return None, None, "ambiguous_dtype_arg"
                dest_dtype = args[1]
            if len(args) >= 3 and not isinstance(args[2], bool):
                return None, None, "unsupported_args"
            if len(args) >= 4 and not isinstance(args[3], bool):
                return None, None, "unsupported_args"
            if isinstance(a0, str) and not a0.startswith("cuda"):
                return None, None, None
            if isinstance(a0, torch.device) and a0.type != "cuda":
                return None, None, None
            dest_dev = _canonical_cuda_device(a0)
            if dest_dev is None:
                return None, None, "invalid_device_arg"
        elif isinstance(a0, torch.Tensor):
            if "dtype" in kwargs or len(args) > 3:
                return None, None, "unsupported_args"
            if len(args) >= 2 and not isinstance(args[1], bool):
                return None, None, "unsupported_args"
            if len(args) >= 3 and not isinstance(args[2], bool):
                return None, None, "unsupported_args"
            if a0.device.type != "cuda":
                return None, None, None
            dest_dev = _canonical_cuda_device(a0.device)
            dest_dtype = a0.dtype
        elif isinstance(a0, torch.dtype):
            if "dtype" in kwargs or len(args) > 4:
                return None, None, "unsupported_args"
            return None, None, None
        else:
            return None, None, "unsupported_args"
    return dest_dev, dest_dtype, None


class TwoTierPinnedRing:
    """Bounded 512 MiB pinned host ring with per-slot non-timing ``torch.cuda.Event``."""

    def __init__(self, device: Any = "cuda:0") -> None:
        import torch

        canon = _canonical_cuda_device(device)
        if canon is None:
            raise ValueError(f"TwoTierPinnedRing requires a CUDA device, got {device!r}.")
        self._device = canon

        buf = torch.empty((RING_TOTAL_BYTES,), dtype=torch.uint8, pin_memory=True)
        if not buf.is_pinned():
            del buf
            raise RuntimeError("512 MiB two-tier ring buffer failed to pin host memory.")
        self._buf: torch.Tensor | None = buf
        self._large_slots = [
            buf[i * LARGE_SLOT_BYTES : (i + 1) * LARGE_SLOT_BYTES]
            for i in range(LARGE_NUM_SLOTS)
        ]
        self._large_events = [torch.cuda.Event() for _ in range(LARGE_NUM_SLOTS)]
        self._large_in_use = [False] * LARGE_NUM_SLOTS
        self._large_idx = 0

        self._small_slots = [
            buf[LARGE_REGION_BYTES + i * SMALL_SLOT_BYTES : LARGE_REGION_BYTES + (i + 1) * SMALL_SLOT_BYTES]
            for i in range(SMALL_NUM_SLOTS)
        ]
        self._small_events = [torch.cuda.Event() for _ in range(SMALL_NUM_SLOTS)]
        self._small_in_use = [False] * SMALL_NUM_SLOTS
        self._small_idx = 0

        self.large_hits = 0
        self.small_hits = 0
        self.hit_bytes = 0
        self.wait_s = 0.0
        self.event_record_calls = 0
        self.event_query_calls = 0
        self.event_sync_calls = 0
        self._released = False

    @property
    def is_pinned(self) -> bool:
        return bool(self._buf is not None and self._buf.is_pinned())

    def transfer(self, cpu_src: Any, device: Any) -> Any:
        import torch

        canon = _canonical_cuda_device(device)
        if canon is None or canon != self._device:
            raise ValueError(
                f"TwoTierPinnedRing bound to {self._device}, refusing cross-device transfer to {device!r}."
            )

        nbytes = int(cpu_src.numel() * cpu_src.element_size())
        if nbytes <= SMALL_SLOT_BYTES:
            slot = self._small_idx % SMALL_NUM_SLOTS
            self._small_idx += 1
            self.small_hits += 1
            slots, events, in_use = self._small_slots, self._small_events, self._small_in_use
        else:
            slot = self._large_idx % LARGE_NUM_SLOTS
            self._large_idx += 1
            self.large_hits += 1
            slots, events, in_use = self._large_slots, self._large_events, self._large_in_use

        if in_use[slot]:
            t0 = time.perf_counter()
            ev = events[slot]
            self.event_query_calls += 1
            if not ev.query():
                self.event_sync_calls += 1
                ev.synchronize()
            self.wait_s += time.perf_counter() - t0

        src_view = cpu_src.detach() if isinstance(cpu_src, torch.nn.Parameter) else cpu_src
        slot_view = slots[slot][:nbytes].view(src_view.dtype).view(src_view.shape)
        slot_view.copy_(src_view)

        gpu_out = torch.empty(src_view.shape, dtype=src_view.dtype, device=self._device)
        gpu_out.copy_(slot_view, non_blocking=True)
        events[slot].record(torch.cuda.current_stream(self._device))
        self.event_record_calls += 1
        in_use[slot] = True
        self.hit_bytes += nbytes
        return gpu_out

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        import torch

        try:
            if (self.large_hits > 0 or self.small_hits > 0) and torch.cuda.is_available():
                torch.cuda.synchronize(self._device)
        finally:
            self._large_slots = []
            self._large_events = []
            self._small_slots = []
            self._small_events = []
            self._buf = None


class TailD2DCopyScratch:
    """Two independent contiguous ``uint8`` GPU scratch buffers for trailing same-stream D2D copy."""

    def __init__(self, device: Any, nbytes: int = 4096) -> None:
        import torch

        self.nbytes = int(nbytes)
        self._src: torch.Tensor | None = torch.zeros((self.nbytes,), dtype=torch.uint8, device=device)
        self._dst: torch.Tensor | None = torch.empty((self.nbytes,), dtype=torch.uint8, device=device)

    def emit(self) -> None:
        if self._dst is not None and self._src is not None:
            self._dst.copy_(self._src)

    def release(self) -> None:
        self._src = None
        self._dst = None


class AutoVramPhase2AccelContext:
    """Thread-owned, non-reentrant, exception-safe Phase 2 scope for 20G ``auto_vram`` accel.

    - Acquires a module-level mutex (refuses concurrent double activation).
    - Scopes wrappers strictly to the owning thread inside the ``with`` block.
    - Guarantees deterministic restoration of ``Tensor.to`` / ``F.linear`` and
      release of all pinned/GPU scratch buffers in ``__exit__``.
    - If runtime eligibility or allocation fails, falls back cleanly to unmodified
      ``auto_vram`` and records ``active=False`` + explicit ``fallback_reason``.
    """

    def __init__(
        self,
        *,
        ring_mode: str = "none",
        tail_copy: bool = False,
        tail_min_m: int = 1024,
        tail_bytes: int = 4096,
        device: Any = "cuda:0",
        min_avail_ram_gb: float = MIN_RUNTIME_AVAIL_RAM_GB,
        _skip_runtime_check: bool = False,
    ) -> None:
        self.ring_mode = str(ring_mode or "none")
        self.tail_copy_requested = bool(tail_copy)
        self.tail_min_m = int(tail_min_m)
        self.tail_bytes = int(tail_bytes)
        self.device = device
        self.min_avail_ram_gb = float(min_avail_ram_gb)
        self._skip_runtime_check = bool(_skip_runtime_check)

        self._requested = (self.ring_mode != "none") or self.tail_copy_requested
        self._owner_tid: int | None = None
        self._lock_held = False
        self._tls = threading.local()
        self._cfg_active = False

        self._ring: TwoTierPinnedRing | None = None
        self._scratch: TailD2DCopyScratch | None = None
        self._target_device: Any = None
        self._orig_to: Any = None
        self._orig_flin: Any = None
        self._to_patched = False
        self._flin_patched = False

        self.stats: dict[str, Any] = {
            "requested": self._requested,
            "ring_mode": self.ring_mode,
            "tail_copy_requested": self.tail_copy_requested,
            "tail_min_m": self.tail_min_m,
            "tail_bytes": self.tail_bytes,
            "active": False,
            "ring_active": False,
            "tail_copy_active": False,
            "fallback_reason": None,
            "device_arch": None,
            "ring_total_mb": RING_TOTAL_BYTES // (1024 * 1024) if self.ring_mode == "two_tier_512m" else 0,
            "ring_hits": 0,
            "ring_large_hits": 0,
            "ring_small_hits": 0,
            "ring_hit_bytes_mb": 0.0,
            "ring_fallbacks": 0,
            "ring_fallback_reasons": {},
            "ring_wait_s": 0.0,
            "event_record_calls": 0,
            "event_query_calls": 0,
            "event_sync_calls": 0,
            "already_pinned_forwarded": 0,
            "tail_copy_hits": 0,
            "tail_copy_misses": 0,
            "tail_copy_errors": 0,
            "cleanup_errors": [],
        }
        self._fb_reasons: Counter[str] = Counter()

    def set_cfg_active(self, active: bool) -> None:
        self._cfg_active = bool(active)

    def __enter__(self) -> AutoVramPhase2AccelContext:
        if not self._requested:
            return self
        if not _ACTIVE_LOCK.acquire(blocking=False):
            raise RuntimeError("AutoVramPhase2AccelContext is already active on another scope/thread.")
        self._lock_held = True
        self._owner_tid = threading.get_ident()

        try:
            if not self._skip_runtime_check:
                ok, reason, arch = check_auto_vram_accel_runtime(
                    self.device, min_avail_ram_gb=self.min_avail_ram_gb
                )
                self.stats["device_arch"] = arch
                if not ok:
                    self.stats["fallback_reason"] = reason
                    logger.warning(
                        "20G auto_vram accel inactive (%s); falling back to standard auto_vram.",
                        reason,
                    )
                    return self

            import torch
            import torch.nn.functional as F

            dev = _canonical_cuda_device(self.device)
            if dev is None:
                self.stats["fallback_reason"] = f"non_cuda_device:{self.device}"
                return self
            self._target_device = dev
            if self.ring_mode == "two_tier_512m":
                try:
                    self._ring = TwoTierPinnedRing(device=dev)
                    self.stats["ring_active"] = True
                except Exception as exc:
                    fb = f"pinned_ring_alloc_failed:{type(exc).__name__}:{exc}"
                    self.stats["fallback_reason"] = fb
                    logger.warning("Failed to allocate 512 MiB pinned ring (%s); continuing without ring.", exc)
                    self._ring = None

            if self.tail_copy_requested:
                try:
                    self._scratch = TailD2DCopyScratch(dev, nbytes=self.tail_bytes)
                    self.stats["tail_copy_active"] = True
                except Exception as exc:
                    fb = f"tail_scratch_alloc_failed:{type(exc).__name__}:{exc}"
                    self.stats["fallback_reason"] = self.stats["fallback_reason"] or fb
                    logger.warning("Failed to allocate %d B tail D2D scratch (%s); continuing without tail copy.", self.tail_bytes, exc)
                    self._scratch = None

            if self._ring is not None:
                self._orig_to = torch.Tensor.to
                ctx = self
                orig_to = self._orig_to

                def _scoped_tensor_to(t_self: Any, *args: Any, **kwargs: Any) -> Any:
                    if (
                        threading.get_ident() != ctx._owner_tid
                        or not ctx._cfg_active
                        or getattr(ctx._tls, "in_ring", False)
                        or getattr(ctx._tls, "in_plain_to", False)
                        or t_self.device.type != "cpu"
                    ):
                        return orig_to(t_self, *args, **kwargs)
                    dest_dev, dest_dtype, parse_issue = _parse_safe_to_dest(args, kwargs)
                    if parse_issue is not None:
                        ctx.stats["ring_fallbacks"] += 1
                        ctx._fb_reasons[parse_issue] += 1
                        return orig_to(t_self, *args, **kwargs)
                    if dest_dev is None:
                        return orig_to(t_self, *args, **kwargs)
                    if dest_dev != ctx._target_device:
                        ctx.stats["ring_fallbacks"] += 1
                        ctx._fb_reasons["cross_device"] += 1
                        return orig_to(t_self, *args, **kwargs)

                    t_type = type(t_self)
                    is_plain = t_type is torch.Tensor
                    is_dense_param = (
                        t_type is torch.nn.Parameter
                        and (type(t_self.data) is torch.Tensor)
                        and (not hasattr(t_self, "_qdata"))
                    )
                    if (not is_plain) and (not is_dense_param):
                        # QuantizedTensor or wrapped Parameter: keep exact original .to() semantics;
                        # inner plain tensor leaves (e.g. int8 payload / fp32 scale) still flow here.
                        return orig_to(t_self, *args, **kwargs)

                    ctx._tls.in_plain_to = True
                    try:
                        nbytes = int(t_self.numel() * t_self.element_size())
                        fb_reason: str | None = None
                        if nbytes == 0:
                            fb_reason = "empty_tensor"
                        elif nbytes > LARGE_SLOT_BYTES:
                            fb_reason = "exceeds_large_slot"
                        elif t_self.layout != torch.strided:
                            fb_reason = "non_strided"
                        elif not t_self.is_contiguous():
                            fb_reason = "non_contiguous"
                        elif dest_dtype is not None and dest_dtype != t_self.dtype:
                            fb_reason = "dtype_cast"
                        elif torch.is_grad_enabled() and t_self.requires_grad:
                            fb_reason = "requires_grad"
                        elif kwargs.get("memory_format") not in (None, torch.preserve_format, torch.contiguous_format):
                            fb_reason = "memory_format"
                        elif t_self.is_pinned():
                            ctx.stats["already_pinned_forwarded"] += 1
                            return orig_to(t_self, *args, **kwargs)

                        if fb_reason is None and ctx._ring is not None:
                            ctx._tls.in_ring = True
                            try:
                                return ctx._ring.transfer(t_self, dest_dev)
                            finally:
                                ctx._tls.in_ring = False

                        ctx.stats["ring_fallbacks"] += 1
                        if fb_reason:
                            ctx._fb_reasons[fb_reason] += 1
                        return orig_to(t_self, *args, **kwargs)
                    finally:
                        ctx._tls.in_plain_to = False

                torch.Tensor.to = _scoped_tensor_to  # type: ignore[method-assign]
                self._to_patched = True

            if self._scratch is not None:
                self._orig_flin = F.linear
                ctx = self
                orig_flin = self._orig_flin

                def _scoped_f_linear(*args: Any, **kwargs: Any) -> Any:
                    out = orig_flin(*args, **kwargs)
                    if (
                        threading.get_ident() != ctx._owner_tid
                        or not ctx._cfg_active
                        or getattr(ctx._tls, "in_tail", False)
                        or ctx._scratch is None
                    ):
                        return out
                    if (
                        isinstance(out, torch.Tensor)
                        and out.is_cuda
                        and out.device == ctx._target_device
                        and out.ndim >= 2
                    ):
                        m_val = int(out.numel() // max(1, out.shape[-1]))
                        if m_val >= ctx.tail_min_m:
                            ctx._tls.in_tail = True
                            try:
                                ctx._scratch.emit()
                                ctx.stats["tail_copy_hits"] += 1
                            except Exception:
                                ctx.stats["tail_copy_errors"] += 1
                                raise
                            finally:
                                ctx._tls.in_tail = False
                        else:
                            ctx.stats["tail_copy_misses"] += 1
                    else:
                        ctx.stats["tail_copy_misses"] += 1
                    return out

                F.linear = _scoped_f_linear  # type: ignore[assignment]
                self._flin_patched = True

            self.stats["active"] = bool(self.stats["ring_active"] or self.stats["tail_copy_active"])
            return self
        except BaseException:
            exc_t, exc_v, exc_tb = sys.exc_info()
            self.__exit__(exc_t, exc_v, exc_tb)
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._cfg_active = False
        cleanup_exc: BaseException | None = None
        cleanup_msgs: list[str] = []
        try:
            if self._to_patched and self._orig_to is not None:
                import torch

                torch.Tensor.to = self._orig_to  # type: ignore[method-assign]
            if self._flin_patched and self._orig_flin is not None:
                import torch.nn.functional as F

                F.linear = self._orig_flin  # type: ignore[assignment]
        except BaseException as err:
            cleanup_msgs.append(f"restore:{type(err).__name__}:{err}")
            if cleanup_exc is None:
                cleanup_exc = err
        finally:
            self._to_patched = False
            self._flin_patched = False
            self._orig_to = None
            self._orig_flin = None

            if self._ring is not None:
                r = self._ring
                self.stats["ring_large_hits"] = r.large_hits
                self.stats["ring_small_hits"] = r.small_hits
                self.stats["ring_hits"] = r.large_hits + r.small_hits
                self.stats["ring_hit_bytes_mb"] = round(r.hit_bytes / (1024 ** 2), 3)
                self.stats["ring_wait_s"] = round(r.wait_s, 4)
                self.stats["event_record_calls"] = r.event_record_calls
                self.stats["event_query_calls"] = r.event_query_calls
                self.stats["event_sync_calls"] = r.event_sync_calls
                self._ring = None
                try:
                    r.release()
                except BaseException as err:
                    cleanup_msgs.append(f"ring_release:{type(err).__name__}:{err}")
                    logger.warning("20G auto_vram accel ring release error: %s", err)
                    if cleanup_exc is None:
                        cleanup_exc = err

            if self._scratch is not None:
                s = self._scratch
                self._scratch = None
                try:
                    s.release()
                except BaseException as err:
                    cleanup_msgs.append(f"scratch_release:{type(err).__name__}:{err}")
                    logger.warning("20G auto_vram accel scratch release error: %s", err)
                    if cleanup_exc is None:
                        cleanup_exc = err

            self.stats["ring_fallback_reasons"] = dict(self._fb_reasons)
            self.stats["cleanup_errors"] = cleanup_msgs
            self._target_device = None
            self._owner_tid = None
            if self._lock_held:
                self._lock_held = False
                _ACTIVE_LOCK.release()

        if cleanup_exc is not None and exc_type is None:
            raise cleanup_exc


__all__ = [
    "AutoVramPhase2AccelContext",
    "LARGE_NUM_SLOTS",
    "LARGE_SLOT_BYTES",
    "LOCKED_DIT_KEY",
    "LOCKED_HEIGHT",
    "LOCKED_MAX_SEGMENTS",
    "LOCKED_NUM_FRAMES",
    "LOCKED_VRAM_LIMIT_GB",
    "LOCKED_WIDTH",
    "MIN_HOST_TOTAL_RAM_GB",
    "MIN_PREFLIGHT_AVAIL_RAM_GB",
    "MIN_RUNTIME_AVAIL_RAM_GB",
    "REQUIRED_GFX_ARCH",
    "RING_TOTAL_BYTES",
    "SMALL_NUM_SLOTS",
    "SMALL_SLOT_BYTES",
    "TailD2DCopyScratch",
    "TwoTierPinnedRing",
    "VALID_RING_MODES",
    "check_auto_vram_accel_preflight",
    "check_auto_vram_accel_runtime",
]
