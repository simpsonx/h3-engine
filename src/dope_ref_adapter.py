"""Runtime forward-hook adapter for CCP6/DopeRef ``.diff`` / ``.diff_b`` deltas.

Implements the Phase 3A C1 contract:
- NEVER calls ``fuse_lora()`` and NEVER mutates base weights (including INT8 ConvRot).
- Supports ComfyUI native diff-LoRA format (69 BF16/F16 conditioning deltas +
  30 late sparse attention ``F8_E5M2`` deltas targeting ``I8`` ConvRot layers).
- Keeps ``F8_E5M2`` tensors on CPU in ``torch.float8_e5m2`` and casts lazily
  one layer at a time to ``(device, bfloat16/x.dtype)`` inside the forward hook
  to bound peak transient VRAM to a single linear layer (~115–220 MiB).
- Refuses to attach onto a ``ref2va`` base checkpoint by default to avoid
  double-applying Ref2VA deltas.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from src import env_guard

logger = logging.getLogger("h3_engine.dope_ref_adapter")

PREFIXES_TO_STRIP = ("model.diffusion_model.", "diffusion_model.")
DIFF_SUFFIXES = (".diff_lora_a", ".diff_lora_b", ".diff_b", ".diff")


def _normalize_module_key(raw_key: str) -> tuple[str, str] | None:
    """Return ``(module_name, kind)`` where ``kind`` is ``'weight'``, ``'bias'``, ``'lora_a'``, or ``'lora_b'``."""
    for sfx, kind in (
        (".diff_lora_a", "lora_a"),
        (".diff_lora_b", "lora_b"),
        (".diff_b", "bias"),
        (".diff", "weight"),
    ):
        if raw_key.endswith(sfx):
            mod = raw_key[: -len(sfx)]
            for pfx in PREFIXES_TO_STRIP:
                if mod.startswith(pfx):
                    mod = mod[len(pfx) :]
                    break
            return mod, kind
    return None


def _unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap DiffSynth VRAM wrappers (AutoWrappedModule / AutoWrappedLinear) when inspecting type."""
    seen: set[int] = set()
    cur = module
    while hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module):
        if id(cur) in seen:
            break
        seen.add(id(cur))
        cur = cur.module
    return cur


def _is_norm_module(module: nn.Module) -> bool:
    inner = _unwrap_module(module)
    return isinstance(inner, (nn.RMSNorm, nn.LayerNorm)) or inner.__class__.__name__.lower().endswith("norm")


class DopeRefAdapter:
    """Non-destructive runtime hook adapter for DopeRef ``.diff`` / ``.diff_b`` weights."""

    def __init__(self, safetensors_path: str | Path, *, pin_memory: bool | None = None) -> None:
        self.path = Path(safetensors_path)
        self.pin_memory: bool = env_guard.PIN_MEMORY if pin_memory is None else bool(pin_memory)
        self.deltas: dict[str, dict[str, torch.Tensor]] = {}
        self.metadata: dict[str, str] = {}
        self._handles: list[Any] = []
        self._attached_stats: dict[str, Any] = {}

    def load_diff_state(self, *, pin_memory: bool | None = None) -> dict[str, dict[str, torch.Tensor]]:
        """Load ``.diff`` / ``.diff_b`` tensors on CPU without touching GPU VRAM."""
        if self.path.suffix.lower() == ".lnk":
            raise ValueError(f"Refusing to load Windows .lnk shortcut: {self.path}")
        if not self.path.is_file():
            raise FileNotFoundError(f"DopeRef file not found: {self.path}")

        use_pin = self.pin_memory if pin_memory is None else bool(pin_memory)
        pin_ok = use_pin and torch.cuda.is_available()

        grouped: dict[str, dict[str, torch.Tensor]] = {}
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            self.metadata = f.metadata() or {}
            for key in f.keys():
                parsed = _normalize_module_key(key)
                if parsed is None:
                    logger.warning("Skipping unrecognized DopeRef key: %s", key)
                    continue
                mod_name, kind = parsed
                tensor = f.get_tensor(key)
                # Ensure all deltas remain on CPU; F8_E5M2 stays compact on CPU.
                # Only pin host memory when explicitly enabled by the pin_memory policy.
                t_cpu = tensor.detach().contiguous().cpu()
                if pin_ok:
                    try:
                        t_cpu = t_cpu.pin_memory()
                    except RuntimeError:
                        pass
                grouped.setdefault(mod_name, {})[kind] = t_cpu

        self.deltas = grouped
        return self.deltas

    def _make_linear_hook(
        self,
        w_diff: torch.Tensor | None,
        b_diff: torch.Tensor | None,
        strength: float,
        *,
        lora_a: torch.Tensor | None = None,
        lora_b: torch.Tensor | None = None,
    ):
        def _hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any):
            if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                return output
            x = inputs[0]
            compute_dtype = torch.bfloat16 if x.dtype == torch.float16 else x.dtype
            x_compute = x if x.dtype == compute_dtype else x.to(compute_dtype)
            bd = (
                b_diff.to(device=x.device, dtype=compute_dtype, non_blocking=b_diff.is_pinned())
                if b_diff is not None
                else None
            )

            if lora_a is not None and lora_b is not None:
                ad = lora_a.to(device=x.device, dtype=compute_dtype, non_blocking=lora_a.is_pinned())
                bd_l = lora_b.to(device=x.device, dtype=compute_dtype, non_blocking=lora_b.is_pinned())
                delta_out = F.linear(F.linear(x_compute, ad), bd_l, bd)
            elif w_diff is not None:
                wd = w_diff.to(device=x.device, dtype=compute_dtype, non_blocking=w_diff.is_pinned())
                delta_out = F.linear(x_compute, wd, bd)
            elif bd is not None:
                delta_out = bd
            else:
                return output

            if strength != 1.0:
                delta_out = delta_out * strength
            return output + delta_out.to(dtype=output.dtype)

        return _hook

    def _make_norm_hook(
        self,
        w_diff: torch.Tensor,
        b_diff: torch.Tensor | None,
        strength: float,
    ):
        def _hook(module: nn.Module, inputs: tuple[Any, ...], output: Any):
            if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                return output
            x = inputs[0]
            inner = _unwrap_module(module)
            eps = float(getattr(inner, "eps", 1e-6))
            if isinstance(inner, nn.LayerNorm):
                norm_unweighted = F.layer_norm(
                    x.float(),
                    inner.normalized_shape,
                    weight=None,
                    bias=None,
                    eps=eps,
                )
            else:
                # RMSNorm: x * rsqrt(mean(x^2) + eps)
                xf = x.float()
                norm_unweighted = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)

            wd = w_diff.to(device=x.device, dtype=torch.float32, non_blocking=w_diff.is_pinned())
            delta = norm_unweighted * (wd * strength)
            if b_diff is not None:
                delta = delta + b_diff.to(device=x.device, dtype=torch.float32, non_blocking=b_diff.is_pinned()) * strength
            return output + delta.to(dtype=output.dtype)

        return _hook

    def attach(
        self,
        dit_model: nn.Module,
        strength: float = 1.0,
        *,
        base_model_name: str = "",
        allow_on_ref2va: bool = False,
    ) -> dict[str, Any]:
        """Attach reversible forward hooks to ``dit_model`` without mutating weights."""
        if self._handles:
            raise RuntimeError("DopeRefAdapter is already attached; call detach() first.")
        if "ref2va" in base_model_name.lower() and not allow_on_ref2va:
            raise ValueError(
                f"Refusing to attach DopeRef onto ref2va base model ({base_model_name!r}). "
                "DopeRef is designed for fl2va; pass allow_on_ref2va=True only to override."
            )
        if not self.deltas:
            self.load_diff_state()

        s = float(strength)
        attached_modules = 0
        attached_tensors = 0
        fp8_tensors = 0
        unmatched: list[str] = []

        for mod_name, entry in sorted(self.deltas.items()):
            try:
                module = dit_model.get_submodule(mod_name)
            except AttributeError:
                unmatched.append(mod_name)
                continue

            w_diff = entry.get("weight")
            b_diff = entry.get("bias")
            lora_a = entry.get("lora_a")
            lora_b = entry.get("lora_b")

            if w_diff is not None and w_diff.dtype == torch.float8_e5m2:
                fp8_tensors += 1
            if b_diff is not None and b_diff.dtype == torch.float8_e5m2:
                fp8_tensors += 1

            if w_diff is not None and w_diff.ndim == 1 and _is_norm_module(module):
                hook = self._make_norm_hook(w_diff, b_diff, s)
            else:
                hook = self._make_linear_hook(w_diff, b_diff, s, lora_a=lora_a, lora_b=lora_b)

            handle = module.register_forward_hook(hook)
            self._handles.append(handle)
            attached_modules += 1
            attached_tensors += len(entry)

        if unmatched:
            logger.warning("DopeRef unmatched modules (%d): %s", len(unmatched), unmatched[:10])

        self._attached_stats = {
            "attached_modules": attached_modules,
            "attached_tensors": attached_tensors,
            "fp8_tensors": fp8_tensors,
            "unmatched_keys": unmatched,
            "strength": s,
        }
        return dict(self._attached_stats)

    def detach(self) -> int:
        """Remove all registered forward hooks and return the count removed."""
        count = len(self._handles)
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._attached_stats = {}
        return count

    @property
    def is_attached(self) -> bool:
        return len(self._handles) > 0

    @contextlib.contextmanager
    def applied(
        self,
        dit_model: nn.Module,
        strength: float = 1.0,
        *,
        base_model_name: str = "",
        allow_on_ref2va: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Context manager to attach DopeRef hooks and guarantee cleanup."""
        stats = self.attach(
            dit_model,
            strength=strength,
            base_model_name=base_model_name,
            allow_on_ref2va=allow_on_ref2va,
        )
        try:
            yield stats
        finally:
            self.detach()


__all__ = ["DopeRefAdapter"]
