"""Native HIP W4A8-INT8 quantization backend for MiniMax H3 ``w4a8_mixed`` DiT.

Integrates ``comfy_kitchen.w4a8_int8_linear`` with DiffSynth's ``QuantBackend``
and ``AutoWrappedQuantizedModule`` VRAM management without modifying ``third_party/``.

Hard guardrail:
- Strictly enforces native HIP ``comfy_kitchen.backends.hip.w4a8_int8_linear``
  dispatch and refuses silent fallback to eager dequantization.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

logger = logging.getLogger("h3_engine.w4a8")

EXPECTED_HIP_BACKEND_MODULE = "comfy_kitchen.backends.hip"
W4A8_QUANT_METHOD = "comfy_kitchen_w4a8_int8"
W4A8_QUANT_BACKEND = "comfy_kitchen_w4a8"

_REGISTERED = False
_W4A8_OP_HIP_CALLS = 0


def get_w4a8_op_call_count() -> int:
    """Return cumulative verified native HIP ``w4a8_int8_linear`` custom-op invocations."""
    return int(_W4A8_OP_HIP_CALLS)


def reset_w4a8_op_call_count() -> None:
    """Reset the cumulative custom-op invocation counter."""
    global _W4A8_OP_HIP_CALLS
    _W4A8_OP_HIP_CALLS = 0


def _ensure_w4a8_custom_ops() -> tuple[Any, Any]:
    """Return opaque ``torch.library.custom_op`` handles for Dynamo 0-graph-break tracing."""
    if not hasattr(torch.ops, "h3_engine") or not hasattr(torch.ops.h3_engine, "w4a8_int8_linear"):

        @torch.library.custom_op("h3_engine::w4a8_int8_linear", mutates_args=())
        def _w4a8_int8_linear_op(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_s_rel: torch.Tensor,
            weight_s_channel: torch.Tensor,
            codebook: torch.Tensor,
            bias: torch.Tensor | None,
            group_size: int,
            convrot_groupsize: int,
        ) -> torch.Tensor:
            global _W4A8_OP_HIP_CALLS
            import comfy_kitchen as ck

            _W4A8_OP_HIP_CALLS += 1
            return ck.w4a8_int8_linear(
                x,
                weight,
                weight_s_rel,
                weight_s_channel,
                codebook=codebook,
                bias=bias,
                group_size=group_size,
                convrot_groupsize=convrot_groupsize,
                out_dtype=torch.bfloat16,
            )

        @_w4a8_int8_linear_op.register_fake
        def _w4a8_int8_linear_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_s_rel: torch.Tensor,
            weight_s_channel: torch.Tensor,
            codebook: torch.Tensor,
            bias: torch.Tensor | None,
            group_size: int,
            convrot_groupsize: int,
        ) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16)

        @torch.library.custom_op("h3_engine::w4a8_int8_lora_linear", mutates_args=())
        def _w4a8_int8_lora_linear_op(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_s_rel: torch.Tensor,
            weight_s_channel: torch.Tensor,
            codebook: torch.Tensor,
            bias: torch.Tensor | None,
            lora_a: torch.Tensor,
            lora_b: torch.Tensor,
            lora_scale: float,
            group_size: int,
            convrot_groupsize: int,
        ) -> torch.Tensor:
            global _W4A8_OP_HIP_CALLS
            import comfy_kitchen as ck

            _W4A8_OP_HIP_CALLS += 1
            out = ck.w4a8_int8_linear(
                x,
                weight,
                weight_s_rel,
                weight_s_channel,
                codebook=codebook,
                bias=bias,
                group_size=group_size,
                convrot_groupsize=convrot_groupsize,
                out_dtype=torch.bfloat16,
            )
            # Fused in-place GEMM accumulate: out += lora_scale * ((x @ lora_a.T) @ lora_b.T).
            # Eliminates 3x [L, out_features] temporaries (~3.4 GiB peak saved at 243f mlp.fc1).
            dt = lora_a.dtype
            x_dt = x if x.dtype == dt else x.to(dt)
            h = F.linear(x_dt, lora_a)
            if out.dtype == lora_b.dtype and out.is_contiguous():
                out_2d = out.reshape(-1, out.shape[-1])
                h_2d = h.reshape(-1, h.shape[-1])
                out_2d.addmm_(h_2d, lora_b.t(), beta=1.0, alpha=lora_scale)
            else:
                delta = F.linear(h, lora_b if lora_b.dtype == dt else lora_b.to(dt))
                if lora_scale != 1.0:
                    delta = delta * lora_scale
                out = out + (delta if delta.dtype == out.dtype else delta.to(dtype=out.dtype))
            return out

        @_w4a8_int8_lora_linear_op.register_fake
        def _w4a8_int8_lora_linear_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            weight_s_rel: torch.Tensor,
            weight_s_channel: torch.Tensor,
            codebook: torch.Tensor,
            bias: torch.Tensor | None,
            lora_a: torch.Tensor,
            lora_b: torch.Tensor,
            lora_scale: float,
            group_size: int,
            convrot_groupsize: int,
        ) -> torch.Tensor:
            return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16)

    return torch.ops.h3_engine.w4a8_int8_linear, torch.ops.h3_engine.w4a8_int8_lora_linear


_W4A8_LINEAR_OP, _W4A8_LORA_LINEAR_OP = _ensure_w4a8_custom_ops()


def get_w4a8_dispatch_info() -> dict[str, Any]:
    """Inspect the active ``comfy_kitchen`` implementation for ``w4a8_int8_linear``."""
    try:
        import comfy_kitchen  # noqa: F401
        from comfy_kitchen.registry import registry
    except ImportError as exc:
        return {
            "available": False,
            "is_native_hip": False,
            "backend_module": None,
            "qualname": None,
            "error": str(exc),
        }

    try:
        impl = registry.get_implementation("w4a8_int8_linear")
    except Exception as exc:
        return {
            "available": False,
            "is_native_hip": False,
            "backend_module": None,
            "qualname": None,
            "error": str(exc),
        }

    mod = getattr(impl, "__module__", "") or ""
    qname = getattr(impl, "__qualname__", repr(impl))
    return {
        "available": True,
        "is_native_hip": mod == EXPECTED_HIP_BACKEND_MODULE,
        "backend_module": mod,
        "qualname": qname,
        "error": None,
    }


def assert_native_hip_w4a8() -> dict[str, Any]:
    """Fail fast unless ``comfy_kitchen.w4a8_int8_linear`` resolves to native HIP."""
    info = get_w4a8_dispatch_info()
    if not info["available"]:
        raise RuntimeError(
            "Native HIP comfy_kitchen.w4a8_int8_linear is unavailable "
            f"(error={info['error']}). Refusing to load w4a8_mixed checkpoint."
        )
    if not info["is_native_hip"]:
        raise RuntimeError(
            "Refusing silent fallback for comfy_kitchen.w4a8_int8_linear: "
            f"active backend is {info['backend_module']}.{info['qualname']}, "
            f"expected {EXPECTED_HIP_BACKEND_MODULE}.w4a8_int8_linear."
        )
    return info


def inspect_w4a8_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read ``_quantization_metadata`` from a safetensors header without loading weights."""
    p = Path(path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    raw_qmeta = meta.get("_quantization_metadata")
    if not raw_qmeta:
        return {"is_w4a8": False, "layers": {}, "group_size": 16, "convrot_groupsize": 256}
    parsed = json.loads(raw_qmeta)
    layers = parsed.get("layers", {}) if isinstance(parsed, dict) else {}
    w4a8_layers = {
        name: cfg
        for name, cfg in layers.items()
        if isinstance(cfg, dict) and cfg.get("format") == "asym_w4a8_int8"
    }
    if not w4a8_layers:
        return {"is_w4a8": False, "layers": {}, "group_size": 16, "convrot_groupsize": 256}

    sample = next(iter(w4a8_layers.values()))
    group_size = int(sample.get("group_size", 16))
    convrot_groupsize = int(sample.get("convrot_groupsize", 256)) if sample.get("convrot", True) else 0
    return {
        "is_w4a8": True,
        "layers": w4a8_layers,
        "group_size": group_size,
        "convrot_groupsize": convrot_groupsize,
    }


class W4A8Int8Linear(nn.Module):
    """Pre-quantized asymmetric W4A8-INT8 linear layer backed by native HIP ``comfy_kitchen``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError(f"W4A8Int8Linear requires even in_features, got {in_features}")
        if in_features % group_size != 0:
            raise ValueError(
                f"W4A8Int8Linear requires in_features ({in_features}) divisible by group_size ({group_size})"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.compute_dtype = compute_dtype
        # Shared 1-element counter so streamed shallow copies credit the parent module
        self._hip_call_counter: list[int] = [0]

        # Buffers preserve exact quantized dtypes across AutoWrappedQuantizedModule CPU<->CUDA transfers
        self.register_buffer(
            "weight",
            torch.empty((self.out_features, self.in_features // 2), dtype=torch.int8),
        )
        self.register_buffer(
            "weight_s_rel",
            torch.empty((self.out_features, self.in_features // self.group_size), dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "weight_s_channel",
            torch.empty((self.out_features,), dtype=torch.float32),
        )
        self.register_buffer(
            "weight_codebook",
            torch.empty((16,), dtype=torch.float32),
        )
        if bias:
            self.bias = nn.Parameter(torch.empty((self.out_features,), dtype=compute_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        # Optional non-destructive inline LoRA buffers (zero forward hooks, Dynamo 0-graph-break)
        self.register_buffer("lora_a", None, persistent=False)
        self.register_buffer("lora_b", None, persistent=False)
        self.lora_scale: float = 1.0

    def set_inline_lora(
        self,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        strength: float = 1.0,
    ) -> None:
        """Bind reversible inline LoRA ``(A, B)`` tensors without mutating base weights or adding hooks."""
        self._buffers["lora_a"] = lora_a
        self._buffers["lora_b"] = lora_b
        self.lora_scale = float(strength)

    def clear_inline_lora(self) -> None:
        """Detach inline LoRA tensors cleanly."""
        self._buffers["lora_a"] = None
        self._buffers["lora_b"] = None
        self.lora_scale = 1.0

    def _apply(self, fn: Any, recurse: bool = True) -> "W4A8Int8Linear":
        """Preserve exact quantized buffer dtypes (int8 / fp8_e4m3fn / fp32) across nn.Module._apply."""
        weight_buf = self._buffers.get("weight")
        if weight_buf is not None:
            probe_dev = weight_buf.device
            target_dev = fn(torch.empty(0, device=probe_dev, dtype=torch.bfloat16)).device
            if target_dev != probe_dev:
                for buf_name in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook"):
                    buf = self._buffers.get(buf_name)
                    if buf is not None:
                        self._buffers[buf_name] = buf.to(device=target_dev)
                for buf_name in ("lora_a", "lora_b"):
                    buf = self._buffers.get(buf_name)
                    if buf is not None:
                        self._buffers[buf_name] = buf.to(device=target_dev)
        if self.bias is not None:
            self.bias = nn.Parameter(fn(self.bias), requires_grad=False)
        return self

    def to(self, *args: Any, **kwargs: Any) -> "W4A8Int8Linear":
        """Preserve exact quantized buffer dtypes (int8 / fp8_e4m3fn / fp32) across device moves."""
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            for buf_name in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook"):
                buf = self._buffers.get(buf_name)
                if buf is not None:
                    self._buffers[buf_name] = buf.to(device=device, non_blocking=non_blocking)
            for buf_name in ("lora_a", "lora_b"):
                buf = self._buffers.get(buf_name)
                if buf is not None:
                    self._buffers[buf_name] = buf.to(device=device, non_blocking=non_blocking)
        if self.bias is not None and (device is not None or dtype is not None):
            self.bias = nn.Parameter(
                self.bias.detach().to(
                    device=device if device is not None else self.bias.device,
                    dtype=dtype if dtype is not None else self.bias.dtype,
                    non_blocking=non_blocking,
                ),
                requires_grad=False,
            )
        return self

    @property
    def _hip_calls(self) -> int:
        return self._hip_call_counter[0]

    def __deepcopy__(self, memo: dict[int, Any]) -> "W4A8Int8Linear":
        """Zero-copy shallow clone for DiffSynth streamed offload (state=1).

        Avoids cloning 40-75 MB of CPU weights + Windows mimalloc decommit churn
        on every layer forward; ``clone.to(device='cuda')`` allocates directly on
        GPU while leaving the original CPU buffers untouched.
        """
        cls = self.__class__
        clone = cls.__new__(cls)
        memo[id(self)] = clone
        nn.Module.__init__(clone)
        clone.in_features = self.in_features
        clone.out_features = self.out_features
        clone.group_size = self.group_size
        clone.convrot_groupsize = self.convrot_groupsize
        clone.compute_dtype = self.compute_dtype
        clone._hip_call_counter = self._hip_call_counter
        clone.lora_scale = self.lora_scale
        for buf_name in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "lora_a", "lora_b"):
            clone._buffers[buf_name] = self._buffers.get(buf_name)
        clone._parameters["bias"] = self._parameters.get("bias")
        return clone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.compiler.is_compiling():
            self._hip_call_counter[0] += 1
        if self.lora_a is not None and self.lora_b is not None and self.compute_dtype == torch.bfloat16:
            return _W4A8_LORA_LINEAR_OP(
                x,
                self.weight,
                self.weight_s_rel,
                self.weight_s_channel,
                self.weight_codebook,
                self.bias,
                self.lora_a,
                self.lora_b,
                self.lora_scale,
                self.group_size,
                self.convrot_groupsize,
            )
        if self.compute_dtype == torch.bfloat16:
            return _W4A8_LINEAR_OP(
                x,
                self.weight,
                self.weight_s_rel,
                self.weight_s_channel,
                self.weight_codebook,
                self.bias,
                self.group_size,
                self.convrot_groupsize,
            )
        import comfy_kitchen as ck

        out = ck.w4a8_int8_linear(
            x,
            self.weight,
            self.weight_s_rel,
            self.weight_s_channel,
            codebook=self.weight_codebook,
            bias=self.bias,
            group_size=self.group_size,
            convrot_groupsize=self.convrot_groupsize,
            out_dtype=self.compute_dtype,
        )
        if self.lora_a is not None and self.lora_b is not None:
            dt = self.lora_a.dtype
            h = F.linear(x if x.dtype == dt else x.to(dt), self.lora_a)
            delta = F.linear(h, self.lora_b)
            if self.lora_scale != 1.0:
                delta = delta * self.lora_scale
            out = out + delta.to(dtype=out.dtype)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, group_size={self.group_size}, "
            f"convrot_groupsize={self.convrot_groupsize}, compute_dtype={self.compute_dtype}"
        )


def collect_w4a8_stats(
    model: nn.Module,
    *,
    op_calls_start: int | None = None,
) -> dict[str, Any]:
    """Count ``W4A8Int8Linear`` layers and total native HIP kernel invocations."""
    layers = 0
    layer_calls = 0
    for m in model.modules():
        if isinstance(m, W4A8Int8Linear):
            layers += 1
            layer_calls += int(m._hip_calls)
    op_calls = (
        max(0, get_w4a8_op_call_count() - int(op_calls_start))
        if op_calls_start is not None
        else 0
    )
    total_calls = max(layer_calls, op_calls)
    info = get_w4a8_dispatch_info()
    return {
        "w4a8_layers": layers,
        "w4a8_hip_calls": total_calls,
        "backend_module": info["backend_module"],
        "is_native_hip": info["is_native_hip"],
    }


@dataclass
class ComfyKitchenW4A8Config:
    group_size: int = 16
    convrot_groupsize: int = 256


def register_w4a8_quant_backend() -> None:
    """Register ``comfy_kitchen_w4a8_int8`` in DiffSynth's runtime quantization registry."""
    global _REGISTERED
    if _REGISTERED:
        return

    from diffsynth.core.quant.base import QuantBackend, register_quant_backend
    from diffsynth.core.quant.config import register_quant_method

    class ComfyKitchenW4A8Backend(QuantBackend):
        name = W4A8_QUANT_BACKEND

        def __init__(self, config: ComfyKitchenW4A8Config | None = None) -> None:
            super().__init__(config or ComfyKitchenW4A8Config())

        def validate_environment(self) -> None:
            assert_native_hip_w4a8()

        def announce_environment(self) -> None:
            info = assert_native_hip_w4a8()
            logger.info(
                "Quantization backend `%s`: verified native HIP `%s.%s`",
                self.name,
                info["backend_module"],
                info["qualname"],
            )

        def capabilities(self) -> dict[str, bool]:
            return {
                "is_serializable": True,
                "is_differentiable": False,
                "is_compileable": True,
                "requires_calibration": False,
            }

        def quantized_linear_classes(self) -> tuple[type[nn.Module], ...]:
            return (W4A8Int8Linear,)

        def is_quantized_linear(self, module: nn.Module) -> bool:
            return isinstance(module, W4A8Int8Linear)

        def create_quantized_linear(
            self,
            linear: nn.Linear,
            compute_device: Any = None,
            model_device: Any = None,
        ) -> nn.Module:
            raise NotImplementedError(
                "ComfyKitchenW4A8Backend only supports loading pre-quantized w4a8_mixed checkpoints."
            )

        def create_quantized_linear_shell(
            self,
            linear: nn.Linear,
            compute_dtype: torch.dtype,
        ) -> nn.Module:
            return W4A8Int8Linear(
                in_features=linear.in_features,
                out_features=linear.out_features,
                bias=linear.bias is not None,
                group_size=self.config.group_size,
                convrot_groupsize=self.config.convrot_groupsize,
                compute_dtype=compute_dtype,
            )

        def dequantize_to_linear(
            self,
            module: nn.Module,
            compute_dtype: torch.dtype,
            compute_device: Any = None,
            model_device: Any = None,
        ) -> nn.Linear:
            raise NotImplementedError(
                "Eager dequantization of W4A8Int8Linear is forbidden; use native HIP w4a8_int8_linear."
            )

        def flatten_state_dict(self, state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            return state_dict, {}

        def unflatten_state_dict(
            self, state_dict: dict[str, torch.Tensor], metadata: dict[str, Any]
        ) -> dict[str, torch.Tensor]:
            return state_dict

    register_quant_backend(W4A8_QUANT_BACKEND)(ComfyKitchenW4A8Backend)
    register_quant_method(
        W4A8_QUANT_METHOD,
        W4A8_QUANT_BACKEND,
        lambda kwargs: ComfyKitchenW4A8Config(
            group_size=int(kwargs.get("group_size", 16)),
            convrot_groupsize=int(kwargs.get("convrot_groupsize", 256)),
        ),
        label="Comfy Kitchen Native HIP W4A8-INT8",
    )
    _REGISTERED = True


__all__ = [
    "ComfyKitchenW4A8Config",
    "EXPECTED_HIP_BACKEND_MODULE",
    "W4A8Int8Linear",
    "W4A8_QUANT_BACKEND",
    "W4A8_QUANT_METHOD",
    "assert_native_hip_w4a8",
    "collect_w4a8_stats",
    "get_w4a8_dispatch_info",
    "get_w4a8_op_call_count",
    "inspect_w4a8_checkpoint",
    "register_w4a8_quant_backend",
    "reset_w4a8_op_call_count",
]
