"""Windows ROCm hardware guardrails for AMD Radeon RX 9070 XT (gfx1201).

MUST be imported BEFORE ``import torch`` so environment variables take effect
prior to ROCm / PyTorch / MIOpen / allocator initialization.

Enforces Section 2.3 of minimax_h3_engine_execution_runbook.md:
- DIFFSYNTH_ATTENTION_IMPLEMENTATION = sage_attention (Stage 2 DiT default)
- MIOPEN_FIND_MODE = 2 + torch.backends.cudnn.enabled = False
- HSA_ENABLE_SDMA = 0
- PYTORCH_ALLOC_CONF = garbage_collection_threshold:0.6,max_split_size_mb:128
  (explicitly forbids expandable_segments:True on Windows ROCm)
- _rotate_weight (Hadamard rotation) patched to CPU + bfloat16 (hipBLASLt#2302)
- Precision policy constants: DiT bfloat16, sensitive layers fp32, pin_memory=False
- attention_scope("sdpa" | "sage_attention") to isolate Stage 1 Qwen3-VL (head_dim=72)
  from Stage 2 DiT (head_dim=128)
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import warnings
from typing import Iterator, Literal

AttentionBackend = Literal["sdpa", "sage_attention"]

# ---------------------------------------------------------------------------
# Locked precision & memory policy constants
# ---------------------------------------------------------------------------
DEFAULT_ATTENTION_BACKEND: AttentionBackend = "sage_attention"
TEXT_ENCODER_ATTENTION_BACKEND: AttentionBackend = "sdpa"
PYTORCH_ALLOC_CONF_VALUE = "garbage_collection_threshold:0.6,max_split_size_mb:128"
DEFAULT_ALLOC_MAX_SPLIT_MB = 128
ALLOC_MAX_SPLIT_BY_NUM_FRAMES: dict[int, int] = {107: 256}
REFINE_ALLOC_MAX_SPLIT_MB = 512

DIT_DTYPE_NAME = "bfloat16"
SENSITIVE_LAYER_DTYPE_NAME = "float32"
SENSITIVE_LAYER_KEYWORDS = (
    "time_embedder",
    "adaln_t_table",
    "patch_proj",
    "patch_embedding",
    "inv_freq",
)
PIN_MEMORY = False
DEFAULT_VRAM_LIMIT_GB = 12.0

_TORCH_PREIMPORTED = "torch" in sys.modules
_ROTATE_WEIGHT_PATCHED_ATTR = "_h3_engine_cpu_bf16_patched"


def apply_env_guards(*, strict: bool = False) -> dict[str, str]:
    """Apply mandatory Windows ROCm environment variables.

    Raises RuntimeError if ``strict=True`` and ``torch`` is already imported.
    """
    if "torch" in sys.modules:
        msg = (
            "src.env_guard was imported/applied after 'torch'. "
            "ROCm allocator and MIOpen guards must be set before importing torch."
        )
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", DEFAULT_ATTENTION_BACKEND)
    os.environ.setdefault("MIOPEN_FIND_MODE", "2")
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")

    # Stage 1 single-variable A/B verified ROCm gfx1201 speedups (temp/stage1_env_ab.md):
    # - TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1: kept (Phase 3A VAE -11.1s, total 224.4s -> 127.2s)
    # - HIP_FORCE_DEV_KERNARG=1: kept (eliminates kernarg sync stalls, steady step 28.7s -> 8.71s)
    # - TORCH_BLAS_PREFER_HIPBLASLT=1: kept (eliminates step stalls, steady 8.71s/it, total 98.3s;
    #   safe on gfx1201 because patch_comfy_kitchen_rotate_weight() keeps Hadamard rotation on CPU BF16)
    # - SAGEATTENTION_ALLOW_UNVERIFIED_TORCH=1: REJECTED (no gain: 234.5s vs 224.4s baseline;
    #   unnecessary for sageattention 2.2.0+amd.gfx12.5 on torch 2.14.0+rocm10.1.0)
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")
    os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")

    # Windows PyTorch 2.14.0+rocm10.1.0 statically links mimalloc inside c10.dll,
    # which retains freed sub-1 GiB slabs in-process by default. Force immediate
    # decommit back to Windows so Phase 2->3 teardown reclaims ~15-20 GiB CPU RAM.
    os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
    os.environ.setdefault("MIMALLOC_PURGE_DECOMMITS", "1")

    # Force-set PYTORCH_ALLOC_CONF and explicitly strip any expandable_segments:True.
    os.environ["PYTORCH_ALLOC_CONF"] = PYTORCH_ALLOC_CONF_VALUE
    # Also ensure legacy PYTORCH_CUDA_ALLOC_CONF cannot sneak in expandable_segments.
    legacy = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in legacy.lower():
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = PYTORCH_ALLOC_CONF_VALUE

    return {
        "DIFFSYNTH_ATTENTION_IMPLEMENTATION": os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"],
        "MIOPEN_FIND_MODE": os.environ["MIOPEN_FIND_MODE"],
        "HSA_ENABLE_SDMA": os.environ["HSA_ENABLE_SDMA"],
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"],
        "HIP_FORCE_DEV_KERNARG": os.environ["HIP_FORCE_DEV_KERNARG"],
        "TORCH_BLAS_PREFER_HIPBLASLT": os.environ["TORCH_BLAS_PREFER_HIPBLASLT"],
        "MIMALLOC_PURGE_DELAY": os.environ["MIMALLOC_PURGE_DELAY"],
        "MIMALLOC_PURGE_DECOMMITS": os.environ["MIMALLOC_PURGE_DECOMMITS"],
        "PYTORCH_ALLOC_CONF": os.environ["PYTORCH_ALLOC_CONF"],
    }


def _wrap_rotate_weight(fn):
    """Wrap a Hadamard ``_rotate_weight`` function to execute on CPU in bfloat16."""
    if getattr(fn, _ROTATE_WEIGHT_PATCHED_ATTR, False):
        return fn

    @functools.wraps(fn)
    def _safe_rotate_weight(weight, *args, **kwargs):
        import torch

        if not isinstance(weight, torch.Tensor):
            return fn(weight, *args, **kwargs)

        orig_device = weight.device
        orig_dtype = weight.dtype
        cpu_weight = weight.detach().to(device="cpu", dtype=torch.bfloat16)

        cpu_args = tuple(
            a.detach().to(device="cpu", dtype=torch.bfloat16)
            if isinstance(a, torch.Tensor) and a.is_floating_point()
            else (a.detach().to(device="cpu") if isinstance(a, torch.Tensor) else a)
            for a in args
        )
        cpu_kwargs = {
            k: (
                v.detach().to(device="cpu", dtype=torch.bfloat16)
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else (v.detach().to(device="cpu") if isinstance(v, torch.Tensor) else v)
            )
            for k, v in kwargs.items()
        }

        out = fn(cpu_weight, *cpu_args, **cpu_kwargs)
        if isinstance(out, torch.Tensor):
            return out.to(device=orig_device, dtype=orig_dtype)
        return out

    setattr(_safe_rotate_weight, _ROTATE_WEIGHT_PATCHED_ATTR, True)
    setattr(_safe_rotate_weight, "_orig_fn", fn)
    return _safe_rotate_weight


def patch_comfy_kitchen_rotate_weight() -> list[str]:
    """Patch any ``_rotate_weight`` helpers exposed inside ``comfy_kitchen``.

    Avoids AMD hipBLASLt#2302 access violation (0xC0000005) on gfx1201 by
    running Hadamard weight rotation on CPU in bfloat16.

    Returns the list of dotted attribute paths that were patched.
    """
    patched: list[str] = []
    try:
        import comfy_kitchen
    except ImportError:
        return patched

    candidate_modules = [comfy_kitchen]
    for name, mod in list(sys.modules.items()):
        if mod is not None and (name == "comfy_kitchen" or name.startswith("comfy_kitchen.")):
            if mod not in candidate_modules:
                candidate_modules.append(mod)

    # Also proactively inspect known comfy_kitchen submodules if present on disk.
    import pkgutil
    import importlib

    if hasattr(comfy_kitchen, "__path__"):
        for mod_info in pkgutil.walk_packages(comfy_kitchen.__path__, prefix="comfy_kitchen."):
            try:
                mod = importlib.import_module(mod_info.name)
                if mod not in candidate_modules:
                    candidate_modules.append(mod)
            except Exception:
                continue

    for mod in candidate_modules:
        fn = getattr(mod, "_rotate_weight", None)
        if callable(fn):
            wrapped = _wrap_rotate_weight(fn)
            if wrapped is not fn:
                setattr(mod, "_rotate_weight", wrapped)
                patched.append(f"{mod.__name__}._rotate_weight")

    return patched


def apply_torch_guards(*, patch_comfy_kitchen: bool = True) -> dict[str, object]:
    """Apply runtime PyTorch/ROCm guards after ``torch`` has been imported."""
    import torch

    torch.backends.cudnn.enabled = False

    patched: list[str] = []
    if patch_comfy_kitchen:
        patched = patch_comfy_kitchen_rotate_weight()

    return {
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "dit_dtype": torch.bfloat16,
        "sensitive_dtype": torch.float32,
        "pin_memory": PIN_MEMORY,
        "patched_rotate_weight": patched,
    }


def get_precision_policy() -> dict[str, object]:
    """Return locked precision dtypes (requires torch)."""
    import torch

    return {
        "dit_dtype": torch.bfloat16,
        "sensitive_dtype": torch.float32,
        "sensitive_keywords": SENSITIVE_LAYER_KEYWORDS,
        "pin_memory": PIN_MEMORY,
        "vram_limit_gb": DEFAULT_VRAM_LIMIT_GB,
    }


@contextlib.contextmanager
def attention_scope(backend: AttentionBackend) -> Iterator[AttentionBackend]:
    """Temporarily set both ``DIFFSYNTH_ATTENTION_IMPLEMENTATION`` and DiffSynth's cached global.

    Use ``attention_scope("sdpa")`` for Stage 1 (Qwen3-VL, head_dim=72; maps to DiffSynth's
    ``"torch"`` backend) and ``attention_scope("sage_attention")`` for Stage 2 (DiT, head_dim=128).
    """
    if backend not in ("sdpa", "sage_attention"):
        raise ValueError(f"Unsupported attention backend: {backend!r}")
    diffsynth_backend = "torch" if backend == "sdpa" else "sage_attention"
    prev_env = os.environ.get("DIFFSYNTH_ATTENTION_IMPLEMENTATION")
    os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = diffsynth_backend

    ds_attn = sys.modules.get("diffsynth.core.attention.attention")
    prev_ds = getattr(ds_attn, "ATTENTION_IMPLEMENTATION", None) if ds_attn is not None else None
    if ds_attn is not None:
        ds_attn.ATTENTION_IMPLEMENTATION = diffsynth_backend

    try:
        yield backend
    finally:
        if prev_env is None:
            os.environ.pop("DIFFSYNTH_ATTENTION_IMPLEMENTATION", None)
        else:
            os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = prev_env
        if ds_attn is not None and prev_ds is not None:
            ds_attn.ATTENTION_IMPLEMENTATION = prev_ds


@contextlib.contextmanager
def allocator_max_split_scope(max_split_size_mb: int | None) -> Iterator[int | None]:
    """Temporarily override PyTorch CUDA/HIP caching allocator ``max_split_size_mb``.

    Passes the full ``PYTORCH_ALLOC_CONF`` string because ``_set_allocator_settings``
    resets omitted fields. Always restores ``PYTORCH_ALLOC_CONF_VALUE`` on exit.
    """
    if max_split_size_mb is None:
        yield None
        return

    split_mb = int(max_split_size_mb)
    if split_mb <= 0:
        raise ValueError(f"max_split_size_mb must be positive, got {max_split_size_mb!r}")
    if split_mb == DEFAULT_ALLOC_MAX_SPLIT_MB:
        yield None
        return

    try:
        import torch
    except ImportError:
        warnings.warn(
            "allocator_max_split_scope skipped: torch is not importable.",
            RuntimeWarning,
            stacklevel=2,
        )
        yield None
        return

    cuda_mem = getattr(torch.cuda, "memory", None)
    setter = getattr(cuda_mem, "_set_allocator_settings", None)
    if not torch.cuda.is_available() or not callable(setter):
        warnings.warn(
            "allocator_max_split_scope unavailable (CUDA inactive or missing "
            "torch.cuda.memory._set_allocator_settings); keeping global default.",
            RuntimeWarning,
            stacklevel=2,
        )
        yield None
        return

    override_conf = f"garbage_collection_threshold:0.6,max_split_size_mb:{split_mb}"
    setter(override_conf)
    try:
        yield split_mb
    finally:
        setter(PYTORCH_ALLOC_CONF_VALUE)


# Execute environment guards immediately on module import.
APPLIED_ENV: dict[str, str] = apply_env_guards(strict=False)

# If torch is already present when env_guard loads, still warn via apply_env_guards above;
# callers should invoke apply_torch_guards() explicitly right after importing torch.
__all__ = [
    "ALLOC_MAX_SPLIT_BY_NUM_FRAMES",
    "APPLIED_ENV",
    "DEFAULT_ALLOC_MAX_SPLIT_MB",
    "DEFAULT_ATTENTION_BACKEND",
    "DEFAULT_VRAM_LIMIT_GB",
    "DIT_DTYPE_NAME",
    "PIN_MEMORY",
    "PYTORCH_ALLOC_CONF_VALUE",
    "REFINE_ALLOC_MAX_SPLIT_MB",
    "SENSITIVE_LAYER_DTYPE_NAME",
    "SENSITIVE_LAYER_KEYWORDS",
    "TEXT_ENCODER_ATTENTION_BACKEND",
    "allocator_max_split_scope",
    "apply_env_guards",
    "apply_torch_guards",
    "attention_scope",
    "get_precision_policy",
    "patch_comfy_kitchen_rotate_weight",
]
