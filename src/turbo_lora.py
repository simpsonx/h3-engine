"""Convert, load and attach MiniMax H3 Turbo LoRA weights."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from src import env_guard

logger = logging.getLogger("h3_engine.worker")


# ---------------------------------------------------------------------------
# Turbo LoRA converter shim (C2: supports v1.2_8step adaln_proj + norm_out + alpha)
# ---------------------------------------------------------------------------


def convert_minimax_h3_turbo_lora(
    state_dict: dict[str, torch.Tensor],
    *,
    default_alpha: float | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert FL2V Turbo LoRA (v1.2_8step or v1.3_4step) to DiffSynth DiT format.

    Handles the C2 contract gap where ``DiffSynth-Studio``'s stock
    ``MiniMaxH3LoRAConverter.align_to_diffsynth_format()`` rejects
    ``adaln_proj.linear`` and ``norm_out.linear`` LoRA targets and ignores
    per-layer scalar ``.alpha`` tensors.

    Returns ``(converted_state_dict, stats)``. Does NOT fuse weights.
    """
    converted: dict[str, torch.Tensor] = {}
    alphas: dict[str, float] = {}
    unmatched: list[str] = []

    for key, val in state_dict.items():
        if key.endswith(".alpha"):
            alphas[key[: -len(".alpha")]] = float(val.detach().cpu().item())

    def _source_prefix(target_prefix: str) -> str:
        if target_prefix.startswith("transformer_blocks."):
            return target_prefix.replace("transformer_blocks.", "blocks.", 1)
        if target_prefix.startswith("token_refiner.refiner_blocks."):
            return target_prefix.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.", 1)
        return target_prefix

    def _detect_suffix(keys: dict[str, torch.Tensor]) -> tuple[str, str]:
        for a_sfx, b_sfx in (
            (".lora_A.default.weight", ".lora_B.default.weight"),
            (".lora_A.weight", ".lora_B.weight"),
        ):
            if any(k.endswith(a_sfx) for k in keys):
                return a_sfx, b_sfx
        return ".lora_A.default.weight", ".lora_B.default.weight"

    a_sfx, b_sfx = _detect_suffix(state_dict)
    prefixes = {k[: -len(a_sfx)] for k in state_dict if k.endswith(a_sfx)}

    def _scaled_b(prefix: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        rank = int(a.shape[0])
        alpha_val = alphas.get(prefix, default_alpha)
        if alpha_val is not None and rank > 0:
            scale = float(alpha_val) / float(rank)
            if abs(scale - 1.0) > 1e-6:
                return (b.float() * scale).to(b.dtype)
        return b

    # Fuse separate Q/K/V LoRAs into DiffSynth's interleaved qkv_proj
    attn_prefixes = sorted(p[: -len(".to_q")] for p in prefixes if p.endswith(".attn.to_q"))
    consumed: set[str] = set()
    for pfx in attn_prefixes:
        qkv_names = [f"{pfx}.to_{n}" for n in "qkv"]
        if not all((n + a_sfx in state_dict and n + b_sfx in state_dict) for n in qkv_names):
            continue
        pairs = []
        for n in qkv_names:
            a_t = state_dict[n + a_sfx]
            b_t = _scaled_b(n, a_t, state_dict[n + b_sfx])
            pairs.append((a_t, b_t))

        rank = pairs[0][0].shape[0]
        out_features = pairs[0][1].shape[0]
        a_fused = torch.cat([a for a, _ in pairs], dim=0)
        b_fused = torch.zeros(
            out_features * 3,
            rank * 3,
            dtype=pairs[0][1].dtype,
            device=pairs[0][1].device,
        )
        heads = out_features // 128
        for modality, (_, b_t) in enumerate(pairs):
            rows = (
                torch.arange(out_features, device=b_t.device).reshape(heads, 128)
                + modality * 128
                + torch.arange(heads, device=b_t.device)[:, None] * 256
            ).reshape(-1)
            b_fused[rows, modality * rank : (modality + 1) * rank] = b_t

        target = _source_prefix(pfx) + ".qkv_proj"
        converted[target + ".lora_A.default.weight"] = a_fused
        converted[target + ".lora_B.default.weight"] = b_fused
        consumed.update(qkv_names)

    adaln_mapped = 0
    for pfx in sorted(prefixes - consumed):
        b_key = pfx + b_sfx
        if b_key not in state_dict:
            unmatched.append(pfx)
            continue
        a_t = state_dict[pfx + a_sfx]
        b_t = _scaled_b(pfx, a_t, state_dict[b_key])
        target = _source_prefix(pfx)

        if target.endswith(".attn.to_out.0"):
            target = target[: -len(".to_out.0")] + ".out_proj"
        elif target.endswith(".ff.net.0.proj"):
            target = target[: -len(".ff.net.0.proj")] + ".mlp.fc1"
            up, gate = b_t.chunk(2, dim=0)
            b_t = torch.cat([gate, up], dim=0)
        elif target.endswith(".ff.net.2"):
            target = target[: -len(".ff.net.2")] + ".mlp.fc2"
        elif target == "norm_out.linear":
            target = "final_layer.adaln_proj.linear"
            adaln_mapped += 1
        elif target.endswith(".adaln_proj.linear"):
            adaln_mapped += 1
        elif target.endswith((".qkv_proj", ".out_proj", ".mlp.fc1", ".mlp.fc2")):
            pass
        else:
            unmatched.append(pfx)
            continue

        converted[target + ".lora_A.default.weight"] = a_t
        converted[target + ".lora_B.default.weight"] = b_t

    if unmatched:
        logger.warning(
            "Turbo LoRA converter left %d unmatched module(s): %s",
            len(unmatched),
            unmatched[:10],
        )

    stats = {
        "input_lora_modules": len(prefixes),
        "converted_pairs": len(converted) // 2,
        "adaln_mapped": adaln_mapped,
        "alpha_entries": len(alphas),
        "unmatched": unmatched,
    }
    return converted, stats


def load_turbo_lora_state(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Read a Turbo LoRA ``.safetensors`` file on CPU and convert it to DiffSynth format."""
    p = Path(path)
    if p.suffix.lower() == ".lnk":
        raise ValueError(f"Refusing to load Windows .lnk shortcut: {p}")
    raw: dict[str, torch.Tensor] = {}
    default_alpha: float | None = None
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if "alpha" in meta:
            try:
                default_alpha = float(meta["alpha"])
            except ValueError:
                default_alpha = None
        for k in f.keys():
            raw[k] = f.get_tensor(k)
    return convert_minimax_h3_turbo_lora(raw, default_alpha=default_alpha)


# ---------------------------------------------------------------------------
# Lightweight runtime LoRA hook injector (never fuses INT8 ConvRot weights)
# ---------------------------------------------------------------------------


def attach_lora_hooks(
    dit_model: torch.nn.Module,
    lora_state: dict[str, torch.Tensor],
    *,
    strength: float = 1.0,
    pin_memory: bool | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Attach reversible ``lora_A/lora_B`` forward hooks without calling ``fuse_lora``."""
    import torch.nn.functional as F

    grouped: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, val in lora_state.items():
        if key.endswith(".lora_A.default.weight"):
            mod = key[: -len(".lora_A.default.weight")]
            b_key = mod + ".lora_B.default.weight"
            if b_key in lora_state:
                grouped[mod] = (val.detach().cpu(), lora_state[b_key].detach().cpu())

    handles: list[Any] = []
    unmatched: list[str] = []
    skipped_shape: list[str] = []
    s = float(strength)

    use_pin = env_guard.PIN_MEMORY if pin_memory is None else bool(pin_memory)
    pin_ok = use_pin and torch.cuda.is_available()
    pinned_pairs = 0
    for mod_name, (a_cpu, b_cpu) in sorted(grouped.items()):
        try:
            module = dit_model.get_submodule(mod_name)
        except AttributeError:
            unmatched.append(mod_name)
            continue

        # Skip LoRA pairs whose input dimension does not match the target module
        # (e.g. unpruned FL2V Turbo v1.2 adaln_proj/norm_out keys with in=2688 on
        # a 20B pruned DiT whose adaln_t_table compresses time_embed_dim to 8).
        mod_in = getattr(module, "in_features", None)
        if mod_in is None and hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 2:
            mod_in = int(module.weight.shape[1])
        if mod_in is not None and int(a_cpu.shape[1]) != int(mod_in):
            skipped_shape.append(f"{mod_name}(lora_in={int(a_cpu.shape[1])},mod_in={int(mod_in)})")
            continue

        if pin_ok:
            try:
                a_cpu = a_cpu.pin_memory()
                b_cpu = b_cpu.pin_memory()
                pinned_pairs += 1
            except RuntimeError:
                pass

        def _make_hook(a_w: torch.Tensor, b_w: torch.Tensor):
            non_blocking_a = a_w.is_pinned()
            non_blocking_b = b_w.is_pinned()

            def _hook(_mod, inputs, output):
                if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                    return output
                x = inputs[0]
                dt = torch.bfloat16 if x.dtype == torch.float16 else x.dtype
                a_d = a_w.to(device=x.device, dtype=dt, non_blocking=non_blocking_a)
                b_d = b_w.to(device=x.device, dtype=dt, non_blocking=non_blocking_b)
                h = F.linear(x.to(dt), a_d)
                delta = F.linear(h, b_d)
                if s != 1.0:
                    delta = delta * s
                return output + delta.to(dtype=output.dtype)

            return _hook

        handles.append(module.register_forward_hook(_make_hook(a_cpu, b_cpu)))

    if unmatched:
        logger.warning("Turbo LoRA unmatched DiT modules (%d): %s", len(unmatched), unmatched[:10])
    if skipped_shape:
        logger.warning(
            "Turbo LoRA skipped %d shape-mismatched module(s) (e.g. unpruned adaln on pruned DiT): %s",
            len(skipped_shape),
            skipped_shape[:5],
        )
    return handles, {
        "attached": len(handles),
        "unmatched": unmatched,
        "skipped_shape": len(skipped_shape),
        "pin_memory": use_pin,
        "pinned_pairs": pinned_pairs,
    }


# ---------------------------------------------------------------------------
# Zero-hook compile-compatible inline Turbo LoRA (non-destructive & reversible)
# ---------------------------------------------------------------------------


class InlineLoRALinear(torch.nn.Module):
    """Non-destructive, zero-hook wrapper applying ``lora_A/lora_B`` via fused ``addmm_``.

    Eliminates Python forward hooks that trigger TorchDynamo graph breaks while
    preserving exact base weights and full reversibility via ``InlineLoRAHandle.remove()``.
    """

    def __init__(
        self,
        base: torch.nn.Module,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        strength: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.in_features = getattr(base, "in_features", int(lora_a.shape[1]))
        self.out_features = getattr(base, "out_features", int(lora_b.shape[0]))
        self.lora_scale = float(strength)
        self.register_buffer("lora_a", lora_a, persistent=False)
        self.register_buffer("lora_b", lora_b, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        out = self.base(x)
        if self.lora_a is None or self.lora_b is None:
            return out
        dt = torch.bfloat16 if x.dtype == torch.float16 else x.dtype
        a_d = self.lora_a if (self.lora_a.device == x.device and self.lora_a.dtype == dt) else self.lora_a.to(device=x.device, dtype=dt)
        b_d = self.lora_b if (self.lora_b.device == x.device and self.lora_b.dtype == dt) else self.lora_b.to(device=x.device, dtype=dt)
        h = F.linear(x if x.dtype == dt else x.to(dt), a_d)
        if out.dtype == b_d.dtype and out.is_contiguous():
            out = out.clone()
            out.reshape(-1, out.shape[-1]).addmm_(
                h.reshape(-1, h.shape[-1]), b_d.t(), beta=1.0, alpha=self.lora_scale
            )
            return out
        delta = F.linear(h, b_d)
        if self.lora_scale != 1.0:
            delta = delta * self.lora_scale
        return out + (delta if delta.dtype == out.dtype else delta.to(dtype=out.dtype))


class InlineLoRAHandle:
    """Reversible teardown handle compatible with ``release_stage(handles, ...)``."""

    def __init__(
        self,
        w4a8_targets: list[torch.nn.Module],
        wrapped_targets: list[tuple[torch.nn.Module, str, torch.nn.Module]],
    ) -> None:
        self._w4a8_targets = w4a8_targets
        self._wrapped_targets = wrapped_targets
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        for mod in self._w4a8_targets:
            clear_fn = getattr(mod, "clear_inline_lora", None)
            if callable(clear_fn):
                clear_fn()
        for parent, attr, orig in self._wrapped_targets:
            setattr(parent, attr, orig)
        self._w4a8_targets.clear()
        self._wrapped_targets.clear()
        self._removed = True


def attach_inline_lora(
    dit_model: torch.nn.Module,
    lora_state: dict[str, torch.Tensor],
    *,
    strength: float = 1.0,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[InlineLoRAHandle, dict[str, Any]]:
    """Attach Turbo LoRA inline without Python forward hooks (0 Dynamo graph breaks).

    - ``W4A8Int8Linear`` modules receive non-destructive ``lora_a/lora_b`` buffers via
      ``set_inline_lora()`` (executed inside the fused native HIP ``w4a8_int8_lora_linear`` op).
    - Standard ``nn.Linear`` (or other compatible) modules are reversibly wrapped in
      ``InlineLoRALinear`` without mutating base weights.
    """
    from src.w4a8_quant import W4A8Int8Linear

    grouped: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, val in lora_state.items():
        if key.endswith(".lora_A.default.weight"):
            mod = key[: -len(".lora_A.default.weight")]
            b_key = mod + ".lora_B.default.weight"
            if b_key in lora_state:
                grouped[mod] = (val.detach(), lora_state[b_key].detach())

    w4a8_targets: list[torch.nn.Module] = []
    wrapped_targets: list[tuple[torch.nn.Module, str, torch.nn.Module]] = []
    unmatched: list[str] = []
    skipped_shape: list[str] = []
    s = float(strength)

    for mod_name, (a_raw, b_raw) in sorted(grouped.items()):
        try:
            module = dit_model.get_submodule(mod_name)
        except AttributeError:
            unmatched.append(mod_name)
            continue

        mod_in = getattr(module, "in_features", None)
        if mod_in is None and hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 2:
            mod_in = int(module.weight.shape[1])
        if mod_in is not None and int(a_raw.shape[1]) != int(mod_in):
            skipped_shape.append(f"{mod_name}(lora_in={int(a_raw.shape[1])},mod_in={int(mod_in)})")
            continue

        target_dev = device
        if target_dev is None:
            w_t = getattr(module, "weight", None)
            target_dev = w_t.device if isinstance(w_t, torch.Tensor) else torch.device("cpu")

        a_t = a_raw.to(device=target_dev, dtype=dtype).contiguous()
        b_t = b_raw.to(device=target_dev, dtype=dtype).contiguous()

        if isinstance(module, W4A8Int8Linear):
            module.set_inline_lora(a_t, b_t, strength=s)
            w4a8_targets.append(module)
        else:
            parent_path, _, leaf = mod_name.rpartition(".")
            parent = dit_model.get_submodule(parent_path) if parent_path else dit_model
            wrapper = InlineLoRALinear(module, a_t, b_t, strength=s)
            setattr(parent, leaf, wrapper)
            wrapped_targets.append((parent, leaf, module))

    handle = InlineLoRAHandle(w4a8_targets, wrapped_targets)
    return handle, {
        "attached": len(w4a8_targets) + len(wrapped_targets),
        "w4a8_inline": len(w4a8_targets),
        "linear_wrapped": len(wrapped_targets),
        "hooks_registered": 0,
        "unmatched": unmatched,
        "skipped_shape": len(skipped_shape),
    }


def detach_inline_lora(handle: InlineLoRAHandle | None) -> None:
    """Restore all modules modified by ``attach_inline_lora()``."""
    if handle is not None:
        handle.remove()
