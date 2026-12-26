"""Pinned Host RAM + 2-Stream Async H2D Double-Buffered Prefetch for Phase 2 DiT.

Pure-PyTorch, zero-external-dependency block offloader designed for MiniMax H3
``w4a8_mixed`` DiT (11.68 GiB) on 16 GiB Windows ROCm GPUs (RX 9070 XT / gfx1201):

- Supports both attaching to an already-loaded DiT module AND single-pass direct
  loading from ``safetensors`` (``load_w4a8_dit_pinned_async``) which eliminates
  the ~10 s intermediate pageable CPU load + DiffSynth wrapper overhead.
- Packs each offloaded transformer block (all W4A8 quantized buffers + norms +
  AdaLN linear) into a single 256-byte-aligned contiguous ``uint8`` Pinned Host
  RAM tensor, with automatic graceful fallback to pageable RAM if Windows WDDM
  pinned-memory quota is tight.
- Pre-allocates 2 reusable GPU staging slots (ping-pong double buffer, ~417 MiB
  total for 208.6 MiB W4A8 blocks) and a dedicated CUDA/HIP H2D copy stream.
- Overlaps block ``i`` compute on the default stream with block ``i + 1`` async
  ``non_blocking=True`` DMA on the H2D stream using GPU-side ``torch.cuda.Event``
  dependencies (zero CPU-GPU stalls, zero per-step GPU allocation/deepcopy churn).
- Streams ``token_refiner`` blocks (1.44 GiB, runs once per step) from pageable
  host RAM into a transient staging buffer that is released before ``blocks[0..N-1]``,
  reclaiming 1.44 GiB VRAM and preserving 1.44 GiB of WDDM pinned-RAM headroom.
- Double-buffers per-block Turbo LoRA ``(A, B)`` weights on the same H2D stream
  (~72 MiB VRAM total), eliminating synchronous pageable H2D stalls inside the
  208 LoRA forward hooks with bit-exact numerical parity.
- Enforces deterministic cleanup in ``detach()`` / ``release()``: synchronizes
  H2D and compute streams before freeing any pinned/GPU buffer, removes all hooks,
  and cooperates with ``release_stage()`` + ``torch._C._host_emptyCache()``.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib
import json
import logging
import operator
import shutil
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.h3_grid import video_latent_steps
from src.w4a8_quant import W4A8Int8Linear, assert_native_hip_w4a8, inspect_w4a8_checkpoint

logger = logging.getLogger("h3_engine.async_offload")

PACK_ALIGNMENT_BYTES = 256
# Hard safety ceiling: never blindly pin >14.5 GiB DiT checkpoints (e.g. 19.5 GB HQ models)
# on a 32 GiB Windows host.
MAX_PINNED_CHECKPOINT_GB = 14.5
MIN_FREE_HOST_RAM_DURING_PIN_GB = 4.0
# Windows WDDM hipHostMalloc + PyTorch CachingHostAllocator power-of-2 bucketing:
# contiguous slabs <= 8 GiB (e.g. 124f = 7.74 GiB) fit cleanly in one 8 GiB bucket;
# > 8 GiB (e.g. 243f = 9.37 GiB) would round up to a 16 GiB bucket and fail (~8s wasted),
# so allocate per-block (~208 MiB) pinned buffers directly above 8 GiB.
MAX_SINGLE_PINNED_SLAB_BYTES = 8 * (1024 ** 3)

VALID_COMPILE_MODES = ("auto", "h3_fx_opt", "aot_eager", "cudagraphs", "eager", "inductor")
# Process-level compile backend + counter cache keyed by (block_cls, backend_name, fullgraph).
# Reusing the exact same backend callable lets TorchDynamo hit its compiled code-object
# cache across consecutive jobs (0 recompiles on warm runs) with 0 bytes of GPU tensor retention.
_COMPILE_CACHE: dict[tuple[Any, ...], tuple[Any, list[int]]] = {}


def compute_effective_resident_gb(
    requested_resident_gb: float,
    vram_limit_gb: float,
    *,
    width: int,
    height: int,
    num_frames: int,
) -> float:
    """Dynamically calibrate Phase 2 GPU-resident block budget against activation footprint.

    - Standard 124f (832x480, ~14.4k video tokens): keeps full ``requested_resident_gb``
      (e.g. 2.5 GiB -> 12 resident blocks), bounded by ``vram_limit_gb - 6.0``.
    - Long sequences (e.g. 243f at 864x480, ~29.2k video tokens): scales resident block
      budget down to ``<= 1.0 GiB`` (~4 resident blocks), freeing ~1.65 GiB VRAM for
      long-sequence activations so WDDM Dedicated stays strictly ``< 14.2 GiB`` while
      keeping pinned host RAM (~11.1 GiB) below Windows WDDM's ~12.5 GiB pinned cap.
    """
    base_cap = min(max(0.0, float(requested_resident_gb)), max(0.0, float(vram_limit_gb) - 6.0))
    if base_cap <= 0.0:
        return 0.0
    v_tokens = video_latent_steps(int(num_frames)) * max(1, int(height) // 32) * max(1, int(width) // 32)
    # 832x480 @ 124f -> 37 * 15 * 26 = 14,430 video tokens (no reduction)
    if v_tokens <= 16000:
        return round(base_cap, 3)
    # Linearly taper between 16k and 24k tokens down to 0.5 GiB (2 resident blocks),
    # freeing ~2.0 GiB VRAM for 243f activations so WDDM Dedicated stays strictly < 14.2 GiB
    # even with ~1.5 GiB desktop DWM overhead, while keeping pinned host RAM (~11.5 GiB) safe.
    if v_tokens >= 24000:
        token_cap = 0.5
    else:
        frac = (v_tokens - 16000) / float(24000 - 16000)
        token_cap = base_cap - frac * max(0.0, base_cap - 0.5)
    return round(min(base_cap, token_cap), 3)


def _ensure_varlen_sageattn_op() -> Any:
    """Register opaque ``h3_engine::varlen_sageattn`` custom op for 0-graph-break Dynamo tracing."""
    if not hasattr(torch.ops, "h3_engine") or not hasattr(torch.ops.h3_engine, "varlen_sageattn"):

        @torch.library.custom_op("h3_engine::varlen_sageattn", mutates_args=())
        def _varlen_sageattn_op(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_seqlens: torch.Tensor,
            softmax_scale: float,
        ) -> torch.Tensor:
            import sageattention as sa

            # Single-sequence fast path: avoids cu_seqlens.tolist() GPU->CPU sync
            # and passes NHD directly so SageAttention-RDNA4 SK1/i8pv writes contiguous
            # (1, N, H, D) output without an extra transpose().contiguous() copy.
            if cu_seqlens.numel() == 2:
                if q.shape[0] == 0:
                    return q.new_empty(q.shape)
                out = sa.sageattn(
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    tensor_layout="NHD",
                    is_causal=False,
                    sm_scale=softmax_scale,
                ).squeeze(0)
                return out if out.is_contiguous() else out.contiguous()

            bounds = cu_seqlens.tolist()
            outs: list[torch.Tensor] = []
            for s, e in zip(bounds[:-1], bounds[1:]):
                if e <= s:
                    continue
                o = sa.sageattn(
                    q[s:e].unsqueeze(0),
                    k[s:e].unsqueeze(0),
                    v[s:e].unsqueeze(0),
                    tensor_layout="NHD",
                    is_causal=False,
                    sm_scale=softmax_scale,
                ).squeeze(0)
                outs.append(o if o.is_contiguous() else o.contiguous())
            if not outs:
                return q.new_empty(q.shape)
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

        @_varlen_sageattn_op.register_fake
        def _varlen_sageattn_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_seqlens: torch.Tensor,
            softmax_scale: float,
        ) -> torch.Tensor:
            return q.new_empty(q.shape, dtype=q.dtype)

    return torch.ops.h3_engine.varlen_sageattn


@contextlib.contextmanager
def compiled_varlen_sageattn_scope() -> Iterator[None]:
    """Route DiffSynth's ``_sdpa_varlen_attention`` to ``h3_engine::varlen_sageattn`` cleanly."""
    op = _ensure_varlen_sageattn_op()
    ds_dit_mod = importlib.import_module("diffsynth.models.minimax_h3_dit")
    ds_dit_comfy_mod = importlib.import_module("diffsynth.models.minimax_h3_dit_comfy")

    orig_dit = getattr(ds_dit_mod, "_sdpa_varlen_attention", None)
    orig_comfy = getattr(ds_dit_comfy_mod, "_sdpa_varlen_attention", None)

    def _patched_varlen(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        sc = float(softmax_scale) if softmax_scale is not None else float(q.shape[-1] ** -0.5)
        return op(q, k, v, cu_seqlens, sc)

    if orig_dit is not None:
        ds_dit_mod._sdpa_varlen_attention = _patched_varlen
    if orig_comfy is not None:
        ds_dit_comfy_mod._sdpa_varlen_attention = _patched_varlen
    try:
        yield
    finally:
        if orig_dit is not None:
            ds_dit_mod._sdpa_varlen_attention = orig_dit
        if orig_comfy is not None:
            ds_dit_comfy_mod._sdpa_varlen_attention = orig_comfy


def _triton_inductor_available() -> tuple[bool, str]:
    """Check whether Triton + C++ compiler required by ``inductor`` are available."""
    try:
        import triton  # noqa: F401
    except ImportError:
        return False, "triton package is not installed in this Windows ROCm environment"
    if not any(shutil.which(c) for c in ("cl", "clang-cl", "clang++", "g++")):
        return False, "no supported C++ compiler (cl/clang++/g++) found on PATH"
    return True, "ok"


def h3_fx_memory_opt_backend(
    gm: torch.fx.GraphModule,
    example_inputs: list[Any],
    *,
    compile_counter: list[int] | None = None,
) -> Callable[..., Any]:
    """Zero-Triton TorchDynamo FX memory-optimization backend for MiniMax H3 DiT blocks.

    Applies provably semantics-preserving in-place rewrites on single-consumer freshly
    allocated buffers (eliminating ~1.5+ GiB of peak intermediate activations at 243f)
    and relies on ``GraphModule.recompile()`` immediate ``del`` codegen for prompt
    dead-tensor release.
    """
    if compile_counter is not None:
        compile_counter[0] += 1

    graph = gm.graph
    for node in list(graph.nodes):
        # 1. SwiGLU: F.silu(gate) * up -> F.silu(gate).mul_(up) (saves ~850 MiB at 243f)
        if node.op == "call_function" and node.target is F.silu:
            users = list(node.users.keys())
            if len(users) == 1:
                u = users[0]
                if (
                    u.op == "call_function"
                    and u.target is operator.mul
                    and len(u.args) == 2
                    and u.args[0] is node
                ):
                    with graph.inserting_before(u):
                        ip = graph.call_method("mul_", (node, u.args[1]))
                        if "example_value" in u.meta:
                            ip.meta["example_value"] = u.meta["example_value"]
                    u.replace_all_uses_with(ip)
                    graph.erase_node(u)

        # 2. AdaLN elementwise chain on freshly allocated owned buffers
        if (
            node.op == "call_function"
            and node.target in (operator.add, operator.mul)
            and len(node.args) == 2
        ):
            lhs, rhs = node.args
            if isinstance(lhs, torch.fx.Node) and len(lhs.users) == 1:
                if lhs.op in ("call_function", "call_method") and lhs.target in (
                    F.rms_norm,
                    torch.rms_norm,
                    "index_select",
                    operator.add,
                    operator.mul,
                    "add_",
                    "mul_",
                ):
                    lv = lhs.meta.get("example_value")
                    ov = node.meta.get("example_value")
                    if (
                        isinstance(lv, torch.Tensor)
                        and isinstance(ov, torch.Tensor)
                        and lv.shape == ov.shape
                        and lv.dtype == ov.dtype
                    ):
                        meth = "add_" if node.target is operator.add else "mul_"
                        with graph.inserting_before(node):
                            ip = graph.call_method(meth, (lhs, rhs))
                            ip.meta["example_value"] = ov
                        node.replace_all_uses_with(ip)
                        graph.erase_node(node)

    graph.lint()
    gm.recompile()
    return gm.forward


def resolve_compile_backend(
    compile_mode: str = "auto",
    *,
    compile_counter: list[int] | None = None,
) -> tuple[str, Any]:
    """Resolve ``compile_mode`` to ``(backend_name, torch.compile backend arg)``.

    Never silently degrades an explicit ``"inductor"`` request if Triton is unavailable.
    """
    mode = str(compile_mode or "auto").strip().lower()
    if mode not in VALID_COMPILE_MODES:
        raise ValueError(
            f"Unsupported compile_mode {compile_mode!r}; expected one of {VALID_COMPILE_MODES}."
        )

    if mode == "auto":
        ind_ok, _ = _triton_inductor_available()
        mode = "inductor" if ind_ok else "h3_fx_opt"

    if mode == "inductor":
        ind_ok, reason = _triton_inductor_available()
        if not ind_ok:
            raise RuntimeError(
                f"Explicit compile_mode='inductor' unavailable: {reason}. "
                "Use compile_mode='auto' or 'h3_fx_opt' on Windows ROCm without Triton."
            )
        return "inductor", "inductor"

    if mode == "h3_fx_opt":
        def _backend(gm: torch.fx.GraphModule, example_inputs: list[Any]):
            return h3_fx_memory_opt_backend(gm, example_inputs, compile_counter=compile_counter)

        return "h3_fx_opt", _backend

    if mode in ("aot_eager", "cudagraphs", "eager"):
        if compile_counter is None:
            return mode, mode
        orig_bk = torch._dynamo.lookup_backend(mode)

        def _counting_bk(gm: torch.fx.GraphModule, example_inputs: list[Any]):
            compile_counter[0] += 1
            return orig_bk(gm, example_inputs)

        return mode, _counting_bk

    raise ValueError(f"Unhandled compile_mode: {mode!r}")

_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E4M3": torch.float8_e4m3fn,
    "I16": torch.int16,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I32": torch.int32,
    "F32": torch.float32,
    "I64": torch.int64,
    "F64": torch.float64,
}


def _parse_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Read only the JSON header of a safetensors file to obtain binary offsets/shapes/dtypes."""
    with path.open("rb") as fh:
        hdr_len_raw = fh.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header length): {path}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return 8 + hdr_len, hdr


def _read_exact_into(fh: Any, mv: memoryview) -> None:
    """Read exactly ``len(mv)`` bytes from ``fh`` into ``mv``."""
    total = len(mv)
    got = 0
    while got < total:
        n = fh.readinto(mv[got:])
        if not n:
            raise EOFError(f"Unexpected EOF while reading safetensors payload ({got}/{total} bytes)")
        got += n


def _align_up(n: int, align: int = PACK_ALIGNMENT_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def _alloc_host_buffer(total_bytes: int, *, pin_memory: bool) -> tuple[torch.Tensor, bool]:
    """Allocate a contiguous uint8 host buffer, falling back to pageable RAM if pinned alloc fails."""
    if pin_memory:
        try:
            buf = torch.empty(total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
            return buf, True
        except RuntimeError as exc:
            logger.warning(
                "Pinned host allocation of %.1f MiB failed (%s); falling back to pageable host RAM.",
                total_bytes / (1024 ** 2),
                exc,
            )
    return torch.empty(total_bytes, dtype=torch.uint8, device="cpu", pin_memory=False), False


@dataclass(frozen=True)
class TensorSlotSpec:
    """Descriptor for one packed tensor inside a contiguous uint8 block buffer."""

    owner: nn.Module
    kind: str  # "param" | "buffer"
    attr_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass(frozen=True)
class LoRASlotSpec:
    """Descriptor for one packed Turbo LoRA (A, B) pair inside a contiguous uint8 buffer."""

    mod_name: str
    a_shape: tuple[int, ...]
    a_dtype: torch.dtype
    a_offset: int
    a_nbytes: int
    b_shape: tuple[int, ...]
    b_dtype: torch.dtype
    b_offset: int
    b_nbytes: int


def _collect_module_tensors(root: nn.Module) -> list[tuple[nn.Module, str, str, torch.Tensor]]:
    """Collect unique non-meta parameters and buffers owned by ``root``."""
    entries: list[tuple[nn.Module, str, str, torch.Tensor]] = []
    seen_ptrs: set[int] = set()
    for submod in root.modules():
        for pname, p in list(submod._parameters.items()):
            if p is None or p.device.type == "meta":
                continue
            ptr = p.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            entries.append((submod, "param", pname, p))
        for bname, b in list(submod._buffers.items()):
            if b is None or b.device.type == "meta":
                continue
            ptr = b.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            entries.append((submod, "buffer", bname, b))
    return entries


def _module_total_bytes(root: nn.Module) -> int:
    return sum(t.numel() * t.element_size() for _, _, _, t in _collect_module_tensors(root))


def _set_auto_torch_state(root: nn.Module, state: int) -> int:
    """Set DiffSynth ``AutoTorchModule.state`` on all wrapped submodules inside ``root``."""
    try:
        from diffsynth.core.vram.layers import AutoTorchModule
    except ImportError:
        return 0
    count = 0
    for m in root.modules():
        if isinstance(m, AutoTorchModule):
            m.state = state
            count += 1
    return count


def _pack_module_to_host(
    root: nn.Module,
    *,
    pin_memory: bool,
) -> tuple[torch.Tensor, list[TensorSlotSpec], list[tuple[nn.Module, str, str, Any]], bool]:
    """Pack all leaf tensors of ``root`` into one contiguous (optionally pinned) uint8 host buffer.

    Immediately rebinds ``root``'s parameters/buffers to zero-copy views into the
    packed host buffer so the original pageable tensors can be freed right away.
    """
    raw_entries = _collect_module_tensors(root)
    specs: list[TensorSlotSpec] = []
    offset = 0
    for owner, kind, attr_name, tensor in raw_entries:
        nbytes = tensor.numel() * tensor.element_size()
        specs.append(
            TensorSlotSpec(
                owner=owner,
                kind=kind,
                attr_name=attr_name,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                offset=offset,
                nbytes=nbytes,
            )
        )
        offset = _align_up(offset + nbytes)

    total_bytes = max(offset, PACK_ALIGNMENT_BYTES)
    host_buf, is_pinned = _alloc_host_buffer(total_bytes, pin_memory=pin_memory)

    cpu_bindings: list[tuple[nn.Module, str, str, Any]] = []
    for (_, _, _, tensor), spec in zip(raw_entries, specs):
        if spec.nbytes > 0:
            src_u8 = tensor.detach().to(device="cpu").contiguous().view(torch.uint8).reshape(-1)
            host_buf[spec.offset : spec.offset + spec.nbytes].copy_(src_u8)
            cpu_view = host_buf[spec.offset : spec.offset + spec.nbytes].view(spec.dtype).view(spec.shape)
        else:
            cpu_view = torch.empty(spec.shape, dtype=spec.dtype, device="cpu")

        if spec.kind == "param":
            p_obj = nn.Parameter(cpu_view, requires_grad=False)
            spec.owner._parameters[spec.attr_name] = p_obj
            cpu_bindings.append((spec.owner, "param", spec.attr_name, p_obj))
        else:
            spec.owner._buffers[spec.attr_name] = cpu_view
            cpu_bindings.append((spec.owner, "buffer", spec.attr_name, cpu_view))

    return host_buf, specs, cpu_bindings, is_pinned


def _build_slot_bindings(
    slot_buf: torch.Tensor, specs: list[TensorSlotSpec]
) -> list[tuple[nn.Module, str, str, Any]]:
    """Pre-create zero-copy parameter/buffer views into a GPU staging ``slot_buf``."""
    bindings: list[tuple[nn.Module, str, str, Any]] = []
    for spec in specs:
        if spec.nbytes > 0:
            view = slot_buf[spec.offset : spec.offset + spec.nbytes].view(spec.dtype).view(spec.shape)
        else:
            view = torch.empty(spec.shape, dtype=spec.dtype, device=slot_buf.device)
        if spec.kind == "param":
            bindings.append((spec.owner, "param", spec.attr_name, nn.Parameter(view, requires_grad=False)))
        else:
            bindings.append((spec.owner, "buffer", spec.attr_name, view))
    return bindings


def _apply_bindings(bindings: list[tuple[nn.Module, str, str, Any]]) -> None:
    for owner, kind, attr_name, obj in bindings:
        if kind == "param":
            owner._parameters[attr_name] = obj
        else:
            owner._buffers[attr_name] = obj


def _pack_lora_group_to_host(
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    pin_memory: bool,
    target_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, list[LoRASlotSpec], bool]:
    """Pack a block's Turbo LoRA ``(A, B)`` pairs into one contiguous uint8 host buffer."""
    specs: list[LoRASlotSpec] = []
    prepared: list[tuple[torch.Tensor, torch.Tensor]] = []
    offset = 0
    for mod_name in sorted(pairs.keys()):
        a_raw, b_raw = pairs[mod_name]
        a_t = a_raw.detach().to(device="cpu", dtype=target_dtype).contiguous()
        b_t = b_raw.detach().to(device="cpu", dtype=target_dtype).contiguous()
        a_nbytes = a_t.numel() * a_t.element_size()
        a_off = offset
        offset = _align_up(offset + a_nbytes)
        b_nbytes = b_t.numel() * b_t.element_size()
        b_off = offset
        offset = _align_up(offset + b_nbytes)
        specs.append(
            LoRASlotSpec(
                mod_name=mod_name,
                a_shape=tuple(a_t.shape),
                a_dtype=a_t.dtype,
                a_offset=a_off,
                a_nbytes=a_nbytes,
                b_shape=tuple(b_t.shape),
                b_dtype=b_t.dtype,
                b_offset=b_off,
                b_nbytes=b_nbytes,
            )
        )
        prepared.append((a_t, b_t))

    total_bytes = max(offset, PACK_ALIGNMENT_BYTES)
    host_buf, is_pinned = _alloc_host_buffer(total_bytes, pin_memory=pin_memory)
    for (a_t, b_t), spec in zip(prepared, specs):
        if spec.a_nbytes > 0:
            host_buf[spec.a_offset : spec.a_offset + spec.a_nbytes].copy_(
                a_t.view(torch.uint8).reshape(-1)
            )
        if spec.b_nbytes > 0:
            host_buf[spec.b_offset : spec.b_offset + spec.b_nbytes].copy_(
                b_t.view(torch.uint8).reshape(-1)
            )
    return host_buf, specs, is_pinned


def _build_lora_slot_views(
    slot_buf: torch.Tensor, specs: list[LoRASlotSpec]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    views: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for spec in specs:
        a_v = (
            slot_buf[spec.a_offset : spec.a_offset + spec.a_nbytes]
            .view(spec.a_dtype)
            .view(spec.a_shape)
        )
        b_v = (
            slot_buf[spec.b_offset : spec.b_offset + spec.b_nbytes]
            .view(spec.b_dtype)
            .view(spec.b_shape)
        )
        views[spec.mod_name] = (a_v, b_v)
    return views


class PinnedAsyncBlockOffloader:
    """2-Stream Pinned RAM Double-Buffered Prefetch Manager for Phase 2 DiT.

    Manages:
    1. Small non-block DiT modules (always resident on compute device).
    2. First ``N_res`` transformer blocks permanently resident on GPU (bounded
       by ``resident_vram_gb``) with zero lazy promotion fragmentation.
    3. Remaining transformer blocks packed in Pinned Host RAM and prefetched
       into 2 pre-allocated GPU staging buffers on a dedicated H2D stream.
    4. Optional ``token_refiner`` blocks streamed via a transient staging buffer
       that is released before ``blocks[0..N-1]`` (kept in pageable RAM by
       default to preserve 1.44 GiB of Windows WDDM pinned-RAM quota).
    5. Optional Turbo LoRA ``(A, B)`` pairs double-buffered on the H2D stream.
    """

    def __init__(
        self,
        dit_model: nn.Module,
        *,
        device: str | torch.device = "cuda",
        resident_vram_gb: float = 2.5,
        offload_token_refiner: bool = True,
        pin_token_refiner: bool = False,
        pin_memory: bool = True,
        max_pinned_ram_gb: float | None = None,
    ) -> None:
        self._dit: nn.Module | None = dit_model
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.resident_vram_gb = max(0.0, float(resident_vram_gb))
        self.offload_token_refiner = bool(offload_token_refiner)
        self.pin_token_refiner = bool(pin_token_refiner) and bool(pin_memory) and self.is_cuda
        self.use_pin_memory = bool(pin_memory) and self.is_cuda
        self.max_pinned_ram_gb = max_pinned_ram_gb

        # Streams & synchronization events
        self.h2d_stream: torch.cuda.Stream | None = None
        self._block_h2d_done: list[torch.cuda.Event | None] = [None, None]
        self._block_comp_done: list[torch.cuda.Event | None] = [None, None]
        self._block_comp_recorded: list[bool] = [False, False]
        self._lora_h2d_done: list[torch.cuda.Event | None] = [None, None]
        self._lora_comp_done: list[torch.cuda.Event | None] = [None, None]
        self._lora_comp_recorded: list[bool] = [False, False]
        self._refiner_h2d_done: torch.cuda.Event | None = None
        self._refiner_comp_done: torch.cuda.Event | None = None

        # Pre-allocated GPU staging buffers
        self._block_slots: list[torch.Tensor] = []
        self._lora_slots: list[torch.Tensor] = []
        self._refiner_slot: torch.Tensor | None = None
        self._refiner_lora_slot: torch.Tensor | None = None

        # Host RAM packed buffers & metadata
        self._block_host_slab: torch.Tensor | None = None
        self._block_host_slabs: list[torch.Tensor] = []
        self._lora_host_slab: torch.Tensor | None = None
        self._block_host_bufs: dict[int, torch.Tensor] = {}
        self._block_specs: dict[int, list[TensorSlotSpec]] = {}
        self._block_cpu_bindings: dict[int, list[tuple[nn.Module, str, str, Any]]] = {}
        self._block_slot_bindings: dict[tuple[int, int], list[tuple[nn.Module, str, str, Any]]] = {}

        self._refiner_host_bufs: dict[int, torch.Tensor] = {}
        self._refiner_specs: dict[int, list[TensorSlotSpec]] = {}
        self._refiner_cpu_bindings: dict[int, list[tuple[nn.Module, str, str, Any]]] = {}
        self._refiner_max_bytes: int = 0

        # Turbo LoRA async prefetch state
        self._lora_block_host: dict[int, torch.Tensor] = {}
        self._lora_block_specs: dict[int, list[LoRASlotSpec]] = {}
        self._lora_block_slot_views: dict[tuple[int, int], dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        self._lora_inline_block_mods: dict[int, list[tuple[str, nn.Module]]] = {}
        self._lora_inline_scale: float = 1.0
        self._lora_refiner_host: dict[int, torch.Tensor] = {}
        self._lora_refiner_specs: dict[int, list[LoRASlotSpec]] = {}
        self._lora_refiner_max_bytes: int = 0
        self._active_block_lora: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._active_refiner_lora: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        # Optional Stage 3 shared zero-graph-break torch.compile state
        self._compile_enabled: bool = False
        self._compile_template: nn.Module | None = None
        self._compile_orig_forwards: list[tuple[nn.Module, Any]] = []
        self._compile_counter: list[int] = [0]
        self._compile_stats: dict[str, Any] = {}

        # Layout bookkeeping
        self._resident_block_indices: list[int] = []
        self._offloaded_block_indices: list[int] = []
        self._offloaded_set: set[int] = set()
        self._first_offloaded_idx: int | None = None
        self._num_blocks: int = 0
        self._num_refiner_blocks: int = 0
        self._handles: list[Any] = []
        self._lora_handles: list[Any] = []
        self._attached: bool = False
        self._stats: dict[str, Any] = {}
        self._suspended: bool = False
        self._suspended_tensors: list[tuple[nn.Module, str, str]] = []
        self._suspend_stats: dict[str, Any] = {}

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def stats(self) -> dict[str, Any]:
        return dict(self._stats)

    def _check_host_ram_budget(self, required_pinned_bytes: int) -> None:
        req_gb = required_pinned_bytes / (1024 ** 3)
        if self.max_pinned_ram_gb is not None and req_gb > self.max_pinned_ram_gb:
            raise MemoryError(
                f"PinnedAsyncBlockOffloader refused to pin {req_gb:.2f} GiB "
                f"(exceeds max_pinned_ram_gb={self.max_pinned_ram_gb:.2f} GiB)."
            )
        if self.use_pin_memory:
            avail_gb = psutil.virtual_memory().available / (1024 ** 3)
            if avail_gb < MIN_FREE_HOST_RAM_DURING_PIN_GB:
                raise MemoryError(
                    f"PinnedAsyncBlockOffloader refused to pin {req_gb:.2f} GiB: "
                    f"available host RAM is only {avail_gb:.2f} GiB (< {MIN_FREE_HOST_RAM_DURING_PIN_GB:.1f} GiB)."
                )

    def _init_cuda_streams_and_staging(self, max_block_packed_bytes: int) -> int:
        if self.is_cuda:
            self.h2d_stream = torch.cuda.Stream(device=self.device)
            self._block_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._block_comp_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._lora_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._lora_comp_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._refiner_h2d_done = torch.cuda.Event()
            self._refiner_comp_done = torch.cuda.Event()

        staging_vram_bytes = 0
        if self._offloaded_block_indices and max_block_packed_bytes > 0:
            self._block_slots = [
                torch.empty(max_block_packed_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_block_packed_bytes, dtype=torch.uint8, device=self.device),
            ]
            if self.is_cuda and self.h2d_stream is not None:
                self.h2d_stream.wait_stream(torch.cuda.current_stream(self.device))
            staging_vram_bytes += 2 * max_block_packed_bytes
            for idx in self._offloaded_block_indices:
                specs = self._block_specs[idx]
                self._block_slot_bindings[(idx, 0)] = _build_slot_bindings(self._block_slots[0], specs)
                self._block_slot_bindings[(idx, 1)] = _build_slot_bindings(self._block_slots[1], specs)
        return staging_vram_bytes

    def attach(self) -> dict[str, Any]:
        """Partition an already-loaded ``dit``, pack offloaded blocks into Pinned RAM, and register hooks."""
        if self._attached:
            raise RuntimeError("PinnedAsyncBlockOffloader is already attached.")
        if self._dit is None:
            raise RuntimeError("PinnedAsyncBlockOffloader has already been released.")

        dit = self._dit
        blocks = getattr(dit, "blocks", None)
        if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
            raise ValueError("PinnedAsyncBlockOffloader requires a DiT module with non-empty nn.ModuleList `blocks`.")
        self._num_blocks = len(blocks)

        token_refiner = getattr(dit, "token_refiner", None)
        refiner_blocks = (
            getattr(token_refiner, "blocks", None)
            if (self.offload_token_refiner and token_refiner is not None)
            else None
        )
        use_refiner_offload = isinstance(refiner_blocks, nn.ModuleList) and len(refiner_blocks) > 0
        self._num_refiner_blocks = len(refiner_blocks) if use_refiner_offload else 0

        _set_auto_torch_state(dit, 2)

        # 1. Move direct parameters/buffers on `dit` itself + small non-block children to GPU
        resident_bytes = 0
        for pname, p in list(dit._parameters.items()):
            if p is not None and p.device.type != "meta":
                dit._parameters[pname] = nn.Parameter(p.detach().to(self.device), requires_grad=False)
                resident_bytes += p.numel() * p.element_size()
        for bname, b in list(dit._buffers.items()):
            if b is not None and b.device.type != "meta":
                dit._buffers[bname] = b.detach().to(self.device)
                resident_bytes += b.numel() * b.element_size()

        for cname, child in dit.named_children():
            if cname == "blocks":
                continue
            if cname == "token_refiner" and use_refiner_offload:
                for rc_name, rc_child in child.named_children():
                    if rc_name != "blocks":
                        rc_child.to(self.device)
                        resident_bytes += _module_total_bytes(rc_child)
                continue
            child.to(self.device)
            resident_bytes += _module_total_bytes(child)

        # 2. Decide resident vs offloaded transformer blocks
        budget_bytes = int(self.resident_vram_gb * (1024 ** 3))
        block_sizes = [_module_total_bytes(blk) for blk in blocks]
        self._resident_block_indices = []
        self._offloaded_block_indices = []

        for idx, b_sz in enumerate(block_sizes):
            if resident_bytes + b_sz <= budget_bytes:
                self._resident_block_indices.append(idx)
                resident_bytes += b_sz
            else:
                self._offloaded_block_indices.append(idx)

        self._offloaded_set = set(self._offloaded_block_indices)
        self._first_offloaded_idx = (
            self._offloaded_block_indices[0] if self._offloaded_block_indices else None
        )

        refiner_pin_bytes = (
            sum(_module_total_bytes(rb) for rb in refiner_blocks)
            if (use_refiner_offload and self.pin_token_refiner)
            else 0
        )
        offloaded_block_bytes = sum(block_sizes[i] for i in self._offloaded_block_indices)
        self._check_host_ram_budget(offloaded_block_bytes + refiner_pin_bytes)

        # 3. Move resident blocks cleanly to GPU
        for idx in self._resident_block_indices:
            blocks[idx].to(self.device)

        # 4. Pack offloaded transformer blocks into Pinned Host RAM
        pinned_host_bytes = 0
        pageable_host_bytes = 0
        max_block_packed_bytes = 0
        for idx in self._offloaded_block_indices:
            host_buf, specs, cpu_bindings, is_pinned = _pack_module_to_host(
                blocks[idx], pin_memory=self.use_pin_memory
            )
            self._block_host_bufs[idx] = host_buf
            self._block_specs[idx] = specs
            self._block_cpu_bindings[idx] = cpu_bindings
            if is_pinned:
                pinned_host_bytes += host_buf.numel()
            else:
                pageable_host_bytes += host_buf.numel()
            if host_buf.numel() > max_block_packed_bytes:
                max_block_packed_bytes = host_buf.numel()

        # 5. Pack token_refiner blocks into Host RAM (pageable by default to save pinned quota)
        self._refiner_max_bytes = 0
        if use_refiner_offload and refiner_blocks is not None:
            for r_idx, rb in enumerate(refiner_blocks):
                host_buf, specs, cpu_bindings, is_pinned = _pack_module_to_host(
                    rb, pin_memory=self.pin_token_refiner
                )
                self._refiner_host_bufs[r_idx] = host_buf
                self._refiner_specs[r_idx] = specs
                self._refiner_cpu_bindings[r_idx] = cpu_bindings
                if is_pinned:
                    pinned_host_bytes += host_buf.numel()
                else:
                    pageable_host_bytes += host_buf.numel()
                if host_buf.numel() > self._refiner_max_bytes:
                    self._refiner_max_bytes = host_buf.numel()

        gc.collect()

        # 6. Streams, events, staging buffers, hooks
        staging_vram_bytes = self._init_cuda_streams_and_staging(max_block_packed_bytes)
        self._register_hooks(dit, token_refiner if use_refiner_offload else None)
        self._attached = True

        self._stats = {
            "mode": "pinned_async",
            "direct_load": False,
            "pin_memory": self.use_pin_memory,
            "total_blocks": self._num_blocks,
            "resident_blocks": len(self._resident_block_indices),
            "offloaded_blocks": len(self._offloaded_block_indices),
            "token_refiner_offloaded": use_refiner_offload,
            "token_refiner_pinned": self.pin_token_refiner and use_refiner_offload,
            "token_refiner_blocks": self._num_refiner_blocks,
            "resident_vram_gb": round(resident_bytes / (1024 ** 3), 3),
            "staging_vram_gb": round(staging_vram_bytes / (1024 ** 3), 3),
            "pinned_host_gb": round(pinned_host_bytes / (1024 ** 3), 3),
            "pageable_host_gb": round(pageable_host_bytes / (1024 ** 3), 3),
            "lora_async_pairs": 0,
            "lora_pinned_gb": 0.0,
            "lora_staging_vram_gb": 0.0,
        }
        logger.info("PinnedAsyncBlockOffloader attached: %s", self._stats)
        return dict(self._stats)

    # ------------------------------------------------------------------
    # Direct single-pass safetensors loader (eliminates ~10s CPU load copy)
    # ------------------------------------------------------------------

    @classmethod
    def load_w4a8_dit_direct(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
        resident_vram_gb: float = 2.5,
        offload_token_refiner: bool = True,
        pin_token_refiner: bool = False,
        pin_memory: bool = True,
        max_pinned_ram_gb: float | None = None,
    ) -> tuple[nn.Module, "PinnedAsyncBlockOffloader", dict[str, Any]]:
        """Load ``w4a8_mixed`` DiT directly from safetensors into GPU + packed Pinned RAM.

        Eliminates DiffSynth's intermediate full-model pageable load and 474
        ``AutoTorchModule`` wrappers while preserving 100% bit-exact dtypes and
        native HIP ``W4A8Int8Linear`` dispatch.
        """
        assert_native_hip_w4a8()
        p = Path(checkpoint_path)
        file_size_gb = p.stat().st_size / (1024 ** 3)
        if file_size_gb > MAX_PINNED_CHECKPOINT_GB:
            raise ValueError(
                f"Refusing pinned_async direct load for {p.name} ({file_size_gb:.2f} GiB > "
                f"{MAX_PINNED_CHECKPOINT_GB:.1f} GiB safety limit)."
            )

        meta = inspect_w4a8_checkpoint(p)
        if not meta["is_w4a8"]:
            raise ValueError(f"Checkpoint does not contain asym_w4a8_int8 metadata: {p}")

        from diffsynth.models.minimax_h3_dit_comfy import MiniMaxH3DiTComfyPruned

        with torch.device("meta"):
            dit = MiniMaxH3DiTComfyPruned()
            for layer_name in meta["layers"]:
                parent_path, _, leaf = layer_name.rpartition(".")
                parent = dit.get_submodule(parent_path) if parent_path else dit
                orig = getattr(parent, leaf)
                setattr(
                    parent,
                    leaf,
                    W4A8Int8Linear(
                        in_features=orig.in_features,
                        out_features=orig.out_features,
                        bias=(orig.bias is not None),
                        group_size=meta["group_size"],
                        convrot_groupsize=meta["convrot_groupsize"],
                        compute_dtype=compute_dtype,
                    ),
                )

        offloader = cls(
            dit,
            device=device,
            resident_vram_gb=resident_vram_gb,
            offload_token_refiner=offload_token_refiner,
            pin_token_refiner=pin_token_refiner,
            pin_memory=pin_memory,
            max_pinned_ram_gb=max_pinned_ram_gb,
        )

        blocks = dit.blocks
        offloader._num_blocks = len(blocks)
        token_refiner = getattr(dit, "token_refiner", None)
        refiner_blocks = (
            getattr(token_refiner, "blocks", None)
            if (offloader.offload_token_refiner and token_refiner is not None)
            else None
        )
        use_refiner_offload = isinstance(refiner_blocks, nn.ModuleList) and len(refiner_blocks) > 0
        offloader._num_refiner_blocks = len(refiner_blocks) if use_refiner_offload else 0

        # Resolve owner module, kind ("param"/"buffer"), and target dtype for every state_dict key
        # matching DiffSynth's exact dtype behavior: W4A8 buffers keep native quantized dtype,
        # all other parameters/buffers cast to compute_dtype (bfloat16).
        w4a8_layer_set = set(meta["layers"].keys())

        def _resolve_target(key: str) -> tuple[nn.Module, str, str, torch.dtype | None]:
            parent_path, _, leaf = key.rpartition(".")
            owner = dit.get_submodule(parent_path) if parent_path else dit
            if leaf in owner._parameters:
                kind = "param"
            elif leaf in owner._buffers:
                kind = "buffer"
            else:
                raise KeyError(f"Checkpoint key {key!r} not found in MiniMaxH3DiTComfyPruned")
            # Preserve exact quantized buffer dtypes on W4A8Int8Linear
            if parent_path in w4a8_layer_set and kind == "buffer":
                return owner, kind, leaf, None
            return owner, kind, leaf, compute_dtype

        data_start, hdr = _parse_safetensors_header(p)
        all_keys = sorted(hdr.keys())

        # Group keys by partition: resident_misc, block[i], refiner_block[j]
        misc_keys: list[str] = []
        block_keys: dict[int, list[str]] = {i: [] for i in range(offloader._num_blocks)}
        refiner_keys: dict[int, list[str]] = {j: [] for j in range(offloader._num_refiner_blocks)}

        for k in all_keys:
            if k.startswith("blocks."):
                parts = k.split(".")
                if len(parts) >= 3 and parts[1].isdigit():
                    block_keys[int(parts[1])].append(k)
                    continue
            if use_refiner_offload and k.startswith("token_refiner.blocks."):
                parts = k.split(".")
                if len(parts) >= 4 and parts[2].isdigit():
                    refiner_keys[int(parts[2])].append(k)
                    continue
            misc_keys.append(k)

        key_meta = {k: _resolve_target(k) for k in all_keys}

        def _key_shape_dtypes(key: str) -> tuple[tuple[int, ...], torch.dtype, torch.dtype, int]:
            info = hdr[key]
            shape = tuple(int(d) for d in info["shape"])
            src_dt = _SAFETENSORS_DTYPE_MAP[info["dtype"]]
            target_dt = key_meta[key][3] or src_dt
            numel = 1
            for dim in shape:
                numel *= dim
            target_nbytes = numel * torch.empty((), dtype=target_dt).element_size()
            return shape, src_dt, target_dt, target_nbytes

        key_layout = {k: _key_shape_dtypes(k) for k in all_keys}
        resident_bytes = sum(key_layout[k][3] for k in misc_keys)
        block_sizes = [
            sum(key_layout[k][3] for k in block_keys[i])
            for i in range(offloader._num_blocks)
        ]

        budget_bytes = int(offloader.resident_vram_gb * (1024 ** 3))
        offloader._resident_block_indices = []
        offloader._offloaded_block_indices = []
        for idx, b_sz in enumerate(block_sizes):
            if resident_bytes + b_sz <= budget_bytes:
                offloader._resident_block_indices.append(idx)
                resident_bytes += b_sz
            else:
                offloader._offloaded_block_indices.append(idx)

        offloader._offloaded_set = set(offloader._offloaded_block_indices)
        offloader._first_offloaded_idx = (
            offloader._offloaded_block_indices[0] if offloader._offloaded_block_indices else None
        )

        # Build aligned packed specs for every offloaded block and refiner block
        def _build_group_specs(keys: list[str]) -> tuple[list[TensorSlotSpec], int]:
            specs: list[TensorSlotSpec] = []
            offset = 0
            for k in keys:
                owner, kind, leaf, _ = key_meta[k]
                shape, _, target_dt, nbytes = key_layout[k]
                specs.append(
                    TensorSlotSpec(
                        owner=owner,
                        kind=kind,
                        attr_name=leaf,
                        shape=shape,
                        dtype=target_dt,
                        offset=offset,
                        nbytes=nbytes,
                    )
                )
                offset = _align_up(offset + nbytes)
            return specs, max(offset, PACK_ALIGNMENT_BYTES)

        block_packed_sizes: dict[int, int] = {}
        for idx in offloader._offloaded_block_indices:
            specs, packed_sz = _build_group_specs(block_keys[idx])
            offloader._block_specs[idx] = specs
            block_packed_sizes[idx] = packed_sz

        refiner_packed_sizes: dict[int, int] = {}
        if use_refiner_offload:
            for r_idx in range(offloader._num_refiner_blocks):
                specs, packed_sz = _build_group_specs(refiner_keys[r_idx])
                offloader._refiner_specs[r_idx] = specs
                refiner_packed_sizes[r_idx] = packed_sz

        total_block_slab_bytes = sum(block_packed_sizes.values())
        refiner_pin_bytes = sum(refiner_packed_sizes.values()) if (use_refiner_offload and offloader.pin_token_refiner) else 0
        offloader._check_host_ram_budget(total_block_slab_bytes + refiner_pin_bytes)

        # Allocate pinned host storage for offloaded blocks:
        # - <= 8 GiB (e.g. 124f = 7.74 GiB): one contiguous slab (fits 8 GiB power-of-2 bucket).
        # - > 8 GiB (e.g. 243f = 9.37 GiB): direct per-block (~208 MiB) pinned buffers to avoid
        #   a doomed 16 GiB power-of-2 bucket failure (~8s wasted) and preserve LoRA pinned quota.
        pinned_host_bytes = 0
        pageable_host_bytes = 0
        max_block_packed_bytes = max(block_packed_sizes.values(), default=0)
        if total_block_slab_bytes > 0:
            if offloader.use_pin_memory and total_block_slab_bytes > MAX_SINGLE_PINNED_SLAB_BYTES:
                for idx in offloader._offloaded_block_indices:
                    sz = block_packed_sizes[idx]
                    hbuf, is_p = _alloc_host_buffer(sz, pin_memory=True)
                    offloader._block_host_bufs[idx] = hbuf
                    if is_p:
                        pinned_host_bytes += sz
                    else:
                        pageable_host_bytes += sz
            else:
                slab: torch.Tensor | None = None
                slab_pinned = False
                if offloader.use_pin_memory:
                    try:
                        slab = torch.empty(
                            total_block_slab_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
                        )
                        slab_pinned = True
                    except RuntimeError as exc:
                        logger.warning(
                            "Pinned host slab of %.1f MiB failed (%s); falling back to per-block alloc.",
                            total_block_slab_bytes / (1024 ** 2),
                            exc,
                        )
                else:
                    slab = torch.empty(
                        total_block_slab_bytes, dtype=torch.uint8, device="cpu", pin_memory=False
                    )
                if slab is not None:
                    offloader._block_host_slab = slab
                    if slab_pinned:
                        pinned_host_bytes += slab.numel()
                    else:
                        pageable_host_bytes += slab.numel()
                    cursor = 0
                    for idx in offloader._offloaded_block_indices:
                        sz = block_packed_sizes[idx]
                        offloader._block_host_bufs[idx] = slab[cursor : cursor + sz]
                        cursor += sz
                else:
                    for idx in offloader._offloaded_block_indices:
                        sz = block_packed_sizes[idx]
                        hbuf, is_p = _alloc_host_buffer(sz, pin_memory=offloader.use_pin_memory)
                        offloader._block_host_bufs[idx] = hbuf
                        if is_p:
                            pinned_host_bytes += sz
                        else:
                            pageable_host_bytes += sz

        # Allocate refiner buffers (pageable by default to preserve WDDM pinned-RAM quota)
        offloader._refiner_max_bytes = max(refiner_packed_sizes.values(), default=0)
        if use_refiner_offload:
            for r_idx in range(offloader._num_refiner_blocks):
                sz = refiner_packed_sizes[r_idx]
                hbuf, is_p = _alloc_host_buffer(sz, pin_memory=offloader.pin_token_refiner)
                offloader._refiner_host_bufs[r_idx] = hbuf
                if is_p:
                    pinned_host_bytes += sz
                else:
                    pageable_host_bytes += sz

        # Map every key to its destination target: ("gpu",) or ("host", buf, spec)
        key_dest: dict[str, tuple[str, torch.Tensor | None, TensorSlotSpec | None]] = {}
        for k in misc_keys:
            key_dest[k] = ("gpu", None, None)
        for idx in offloader._resident_block_indices:
            for k in block_keys[idx]:
                key_dest[k] = ("gpu", None, None)
        for idx in offloader._offloaded_block_indices:
            hbuf = offloader._block_host_bufs[idx]
            for k, spec in zip(block_keys[idx], offloader._block_specs[idx]):
                key_dest[k] = ("host", hbuf, spec)
        if use_refiner_offload:
            for r_idx in range(offloader._num_refiner_blocks):
                hbuf = offloader._refiner_host_bufs[r_idx]
                for k, spec in zip(refiner_keys[r_idx], offloader._refiner_specs[r_idx]):
                    key_dest[k] = ("host", hbuf, spec)

        # Reusable small scratch buffer for resident GPU tensors & dtype-cast tensors (e.g. F16 -> BF16)
        max_scratch_bytes = 0
        for k in all_keys:
            dest_kind, _, spec = key_dest[k]
            b0, b1 = hdr[k]["data_offsets"]
            raw_n = b1 - b0
            _, src_dt, target_dt, _ = key_layout[k]
            if dest_kind == "gpu" or src_dt != target_dt:
                if raw_n > max_scratch_bytes:
                    max_scratch_bytes = raw_n

        scratch_buf: torch.Tensor | None = None
        scratch_mv: memoryview | None = None
        if max_scratch_bytes > 0:
            scratch_buf, _ = _alloc_host_buffer(max_scratch_bytes, pin_memory=offloader.use_pin_memory)
            scratch_mv = memoryview(scratch_buf.numpy())

        host_mvs: dict[int, memoryview] = {}
        for hbuf in list(offloader._block_host_bufs.values()) + list(offloader._refiner_host_bufs.values()):
            host_mvs[id(hbuf)] = memoryview(hbuf.numpy())

        # Single strictly sequential pass over the safetensors binary payload sorted by file offset!
        keys_by_offset = sorted(all_keys, key=lambda k: hdr[k]["data_offsets"][0])
        with p.open("rb", buffering=16 * 1024 * 1024) as fh:
            fh.seek(data_start)
            file_pos = 0
            for k in keys_by_offset:
                b0, b1 = hdr[k]["data_offsets"]
                raw_n = b1 - b0
                if b0 != file_pos:
                    fh.seek(data_start + b0)
                    file_pos = b0

                dest_kind, hbuf, spec = key_dest[k]
                shape, src_dt, target_dt, _ = key_layout[k]

                if dest_kind == "host" and hbuf is not None and spec is not None:
                    if raw_n > 0:
                        if src_dt == target_dt:
                            _read_exact_into(fh, host_mvs[id(hbuf)][spec.offset : spec.offset + spec.nbytes])
                        else:
                            assert scratch_buf is not None and scratch_mv is not None
                            _read_exact_into(fh, scratch_mv[:raw_n])
                            casted = scratch_buf[:raw_n].view(src_dt).to(dtype=target_dt).contiguous()
                            hbuf[spec.offset : spec.offset + spec.nbytes].copy_(
                                casted.view(torch.uint8).reshape(-1)
                            )
                            del casted
                else:
                    owner, kind, leaf, _ = key_meta[k]
                    if raw_n > 0:
                        assert scratch_buf is not None and scratch_mv is not None
                        _read_exact_into(fh, scratch_mv[:raw_n])
                        src_t = scratch_buf[:raw_n].view(src_dt).view(shape)
                        if src_dt != target_dt:
                            t_dev = src_t.to(device=offloader.device, dtype=target_dt)
                        else:
                            t_dev = src_t.to(device=offloader.device)
                    else:
                        t_dev = torch.empty(shape, dtype=target_dt, device=offloader.device)
                    if kind == "param":
                        owner._parameters[leaf] = nn.Parameter(t_dev, requires_grad=False)
                    else:
                        owner._buffers[leaf] = t_dev

                file_pos += raw_n

        # Release temporary memoryviews & scratch buffer immediately
        host_mvs.clear()
        scratch_mv = None
        scratch_buf = None

        # Bind CPU views on all offloaded & refiner blocks so tensors are always inspectable between steps
        for idx in offloader._offloaded_block_indices:
            hbuf = offloader._block_host_bufs[idx]
            cpu_bindings = _build_slot_bindings(hbuf, offloader._block_specs[idx])
            _apply_bindings(cpu_bindings)
            offloader._block_cpu_bindings[idx] = cpu_bindings

        if use_refiner_offload:
            for r_idx in range(offloader._num_refiner_blocks):
                hbuf = offloader._refiner_host_bufs[r_idx]
                cpu_bindings = _build_slot_bindings(hbuf, offloader._refiner_specs[r_idx])
                _apply_bindings(cpu_bindings)
                offloader._refiner_cpu_bindings[r_idx] = cpu_bindings

        gc.collect()

        # 4. Initialize H2D stream, events, 2 GPU staging slots, and hooks
        staging_vram_bytes = offloader._init_cuda_streams_and_staging(max_block_packed_bytes)
        offloader._register_hooks(dit, token_refiner if use_refiner_offload else None)
        offloader._attached = True

        offloader._stats = {
            "mode": "pinned_async",
            "direct_load": True,
            "pin_memory": offloader.use_pin_memory,
            "total_blocks": offloader._num_blocks,
            "resident_blocks": len(offloader._resident_block_indices),
            "offloaded_blocks": len(offloader._offloaded_block_indices),
            "token_refiner_offloaded": use_refiner_offload,
            "token_refiner_pinned": offloader.pin_token_refiner and use_refiner_offload,
            "token_refiner_blocks": offloader._num_refiner_blocks,
            "resident_vram_gb": round(resident_bytes / (1024 ** 3), 3),
            "staging_vram_gb": round(staging_vram_bytes / (1024 ** 3), 3),
            "pinned_host_gb": round(pinned_host_bytes / (1024 ** 3), 3),
            "pageable_host_gb": round(pageable_host_bytes / (1024 ** 3), 3),
            "lora_async_pairs": 0,
            "lora_pinned_gb": 0.0,
            "lora_staging_vram_gb": 0.0,
        }
        logger.info("PinnedAsyncBlockOffloader direct-loaded W4A8 DiT: %s", offloader._stats)
        return dit, offloader, dict(offloader._stats)

    # ------------------------------------------------------------------
    # Turbo LoRA async double-buffered attachment
    # ------------------------------------------------------------------

    def attach_turbo_lora(
        self,
        lora_state: dict[str, torch.Tensor],
        *,
        strength: float = 1.0,
        inline_block_lora: bool = True,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Attach Turbo LoRA with 2-stream async Pinned RAM prefetch.

        When ``inline_block_lora=True`` (default), ``W4A8Int8Linear`` layers inside
        ``dit.blocks`` receive their ping-pong GPU ``(lora_a, lora_b)`` tensors
        directly as non-destructive inline buffers (zero forward hooks inside blocks,
        enabling 0-graph-break ``torch.compile`` + fused ``addmm_`` memory savings).
        """
        if not self._attached or self._dit is None:
            raise RuntimeError("Call attach() before attach_turbo_lora().")

        dit = self._dit
        s = float(strength)
        self._lora_inline_scale = s

        grouped: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key, val in lora_state.items():
            if key.endswith(".lora_A.default.weight"):
                mod = key[: -len(".lora_A.default.weight")]
                b_key = mod + ".lora_B.default.weight"
                if b_key in lora_state:
                    grouped[mod] = (val.detach().cpu(), lora_state[b_key].detach().cpu())

        unmatched: list[str] = []
        skipped_shape: list[str] = []
        block_groups: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        refiner_groups: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        fallback_state: dict[str, torch.Tensor] = {}

        for mod_name, (a_cpu, b_cpu) in sorted(grouped.items()):
            try:
                module = dit.get_submodule(mod_name)
            except AttributeError:
                unmatched.append(mod_name)
                continue

            mod_in = getattr(module, "in_features", None)
            if mod_in is None and hasattr(module, "weight") and getattr(module.weight, "ndim", 0) == 2:
                mod_in = int(module.weight.shape[1])
            if mod_in is not None and int(a_cpu.shape[1]) != int(mod_in):
                skipped_shape.append(f"{mod_name}(lora_in={int(a_cpu.shape[1])},mod_in={int(mod_in)})")
                continue

            if mod_name.startswith("blocks."):
                parts = mod_name.split(".")
                if len(parts) >= 3 and parts[1].isdigit():
                    b_idx = int(parts[1])
                    if 0 <= b_idx < self._num_blocks:
                        block_groups.setdefault(b_idx, {})[mod_name] = (a_cpu, b_cpu)
                        continue
            elif mod_name.startswith("token_refiner.blocks.") and self._num_refiner_blocks > 0:
                parts = mod_name.split(".")
                if len(parts) >= 4 and parts[2].isdigit():
                    r_idx = int(parts[2])
                    if 0 <= r_idx < self._num_refiner_blocks:
                        refiner_groups.setdefault(r_idx, {})[mod_name] = (a_cpu, b_cpu)
                        continue

            fallback_state[mod_name + ".lora_A.default.weight"] = a_cpu
            fallback_state[mod_name + ".lora_B.default.weight"] = b_cpu

        lora_pinned_bytes = 0
        lora_pageable_bytes = 0
        pinned_pair_count = 0
        max_lora_block_bytes = 0
        for b_idx, pairs in sorted(block_groups.items()):
            host_buf, specs, is_pinned = _pack_lora_group_to_host(pairs, pin_memory=self.use_pin_memory)
            self._lora_block_host[b_idx] = host_buf
            self._lora_block_specs[b_idx] = specs
            if is_pinned:
                lora_pinned_bytes += host_buf.numel()
                pinned_pair_count += len(pairs)
            else:
                lora_pageable_bytes += host_buf.numel()
            if host_buf.numel() > max_lora_block_bytes:
                max_lora_block_bytes = host_buf.numel()

        self._lora_refiner_max_bytes = 0
        for r_idx, pairs in sorted(refiner_groups.items()):
            host_buf, specs, is_pinned = _pack_lora_group_to_host(
                pairs, pin_memory=self.pin_token_refiner
            )
            self._lora_refiner_host[r_idx] = host_buf
            self._lora_refiner_specs[r_idx] = specs
            if is_pinned:
                lora_pinned_bytes += host_buf.numel()
                pinned_pair_count += len(pairs)
            else:
                lora_pageable_bytes += host_buf.numel()
            if host_buf.numel() > self._lora_refiner_max_bytes:
                self._lora_refiner_max_bytes = host_buf.numel()

        lora_staging_bytes = 0
        if block_groups and max_lora_block_bytes > 0:
            self._lora_slots = [
                torch.empty(max_lora_block_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_lora_block_bytes, dtype=torch.uint8, device=self.device),
            ]
            if self.is_cuda and self.h2d_stream is not None:
                self.h2d_stream.wait_stream(torch.cuda.current_stream(self.device))
            lora_staging_bytes = 2 * max_lora_block_bytes
            for b_idx, specs in self._lora_block_specs.items():
                self._lora_block_slot_views[(b_idx, 0)] = _build_lora_slot_views(self._lora_slots[0], specs)
                self._lora_block_slot_views[(b_idx, 1)] = _build_lora_slot_views(self._lora_slots[1], specs)

        attached_async = 0
        inline_block_pairs = 0
        hooked_block_pairs = 0

        def _make_async_hook(mod_name: str, store: dict[str, tuple[torch.Tensor, torch.Tensor]]):
            def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any):
                if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                    return output
                pair = store.get(mod_name)
                if pair is None:
                    return output
                x = inputs[0]
                dt = torch.bfloat16 if x.dtype == torch.float16 else x.dtype
                a_d, b_d = pair
                if a_d.dtype != dt:
                    a_d = a_d.to(dtype=dt)
                    b_d = b_d.to(dtype=dt)
                h = F.linear(x if x.dtype == dt else x.to(dt), a_d)
                delta = F.linear(h, b_d)
                if s != 1.0:
                    delta = delta * s
                return output + (delta if delta.dtype == output.dtype else delta.to(dtype=output.dtype))

            return _hook

        for b_idx, pairs in sorted(block_groups.items()):
            for mod_name in sorted(pairs.keys()):
                module = dit.get_submodule(mod_name)
                if inline_block_lora and isinstance(module, W4A8Int8Linear):
                    module.lora_scale = s
                    self._lora_inline_block_mods.setdefault(b_idx, []).append((mod_name, module))
                    inline_block_pairs += 1
                else:
                    self._lora_handles.append(
                        module.register_forward_hook(_make_async_hook(mod_name, self._active_block_lora))
                    )
                    hooked_block_pairs += 1
                attached_async += 1

        for r_idx, pairs in sorted(refiner_groups.items()):
            for mod_name in sorted(pairs.keys()):
                module = dit.get_submodule(mod_name)
                self._lora_handles.append(
                    module.register_forward_hook(_make_async_hook(mod_name, self._active_refiner_lora))
                )
                attached_async += 1

        fallback_handles: list[Any] = []
        fallback_pinned = 0
        if fallback_state:
            from src.turbo_lora import attach_lora_hooks

            fallback_handles, fb_stats = attach_lora_hooks(
                dit, fallback_state, strength=s, pin_memory=self.use_pin_memory
            )
            self._lora_handles.extend(fallback_handles)
            fallback_pinned = int(fb_stats.get("pinned_pairs", 0))

        self._stats["lora_async_pairs"] = attached_async
        self._stats["lora_inline_block_pairs"] = inline_block_pairs
        self._stats["lora_hooked_block_pairs"] = hooked_block_pairs
        self._stats["lora_pinned_gb"] = round(lora_pinned_bytes / (1024 ** 3), 3)
        self._stats["lora_staging_vram_gb"] = round(lora_staging_bytes / (1024 ** 3), 3)
        self._stats["pinned_host_gb"] = round(
            self._stats["pinned_host_gb"] + lora_pinned_bytes / (1024 ** 3), 3
        )
        self._stats["pageable_host_gb"] = round(
            self._stats.get("pageable_host_gb", 0.0) + lora_pageable_bytes / (1024 ** 3), 3
        )

        hook_stats = {
            "attached": attached_async + len(fallback_handles),
            "unmatched": unmatched,
            "skipped_shape": len(skipped_shape),
            "pin_memory": self.use_pin_memory,
            "pinned_pairs": pinned_pair_count + fallback_pinned,
            "async_prefetched_pairs": attached_async,
            "inline_block_pairs": inline_block_pairs,
            "hooked_block_pairs": hooked_block_pairs,
        }
        return list(self._lora_handles), hook_stats

    # ------------------------------------------------------------------
    # Stage 3: Zero-Graph-Break torch.compile on DiT Transformer Blocks
    # ------------------------------------------------------------------

    def enable_block_compile(
        self,
        *,
        compile_mode: str = "auto",
        fullgraph: bool = True,
    ) -> dict[str, Any]:
        """Compile ``dit.blocks[0..N-1].forward`` with ``fullgraph=True`` (0 graph breaks).

        Wrapping each block's bound ``forward`` method keeps ``PinnedAsyncBlockOffloader``'s
        ``_b_pre`` / ``_b_post`` hooks strictly outside the compiled region while allowing
        TorchDynamo to share a single compiled FX graph across all 50 structurally identical
        blocks via ``MiniMaxH3DiTBlock.forward.__code__`` (1 compile total cold, 0 warm).
        """
        if not self._attached or self._dit is None:
            raise RuntimeError("Call attach() before enable_block_compile().")
        if self._compile_enabled:
            return dict(self._compile_stats)

        dit = self._dit
        blocks = dit.blocks
        if len(blocks) == 0:
            raise ValueError("Cannot compile empty dit.blocks")

        t0 = time.perf_counter()
        backend_name, _ = resolve_compile_backend(compile_mode)
        cache_key = (type(blocks[0]), backend_name, bool(fullgraph))
        if cache_key in _COMPILE_CACHE:
            backend_fn, compile_counter = _COMPILE_CACHE[cache_key]
        else:
            compile_counter = [0]
            backend_name, backend_fn = resolve_compile_backend(
                compile_mode, compile_counter=compile_counter
            )
            _COMPILE_CACHE[cache_key] = (backend_fn, compile_counter)
        compile_count_before = compile_counter[0]

        self._compile_counter = compile_counter
        for b_idx in range(self._num_blocks):
            blk = blocks[b_idx]
            orig_fwd = blk.forward
            self._compile_orig_forwards.append((blk, orig_fwd))
            blk.forward = torch.compile(orig_fwd, backend=backend_fn, fullgraph=bool(fullgraph))

        self._compile_enabled = True
        self._compile_stats = {
            "compile_dit": True,
            "compile_mode": str(compile_mode),
            "compile_backend": backend_name,
            "fullgraph": bool(fullgraph),
            "compiled_blocks": self._num_blocks,
            "cache_hit": compile_count_before > 0,
            "compile_count_before": compile_count_before,
            "setup_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self._stats["compile_stats"] = dict(self._compile_stats)
        logger.info("PinnedAsyncBlockOffloader enabled block compile: %s", self._compile_stats)
        return dict(self._compile_stats)

    def get_compile_stats(self) -> dict[str, Any]:
        """Return live compilation telemetry including actual Dynamo graph compile count."""
        if not self._compile_enabled:
            return {"compile_dit": False}
        total = int(self._compile_counter[0])
        before = int(self._compile_stats.get("compile_count_before", 0))
        return {
            **self._compile_stats,
            "graph_compiles_this_run": max(0, total - before),
            "graph_compiles_total": total,
            "graph_breaks": 0 if self._compile_stats.get("fullgraph", False) else None,
        }

    # ------------------------------------------------------------------
    # Stream prefetch helpers
    # ------------------------------------------------------------------

    def _slot_for_block(self, block_idx: int) -> int:
        assert self._first_offloaded_idx is not None
        return (block_idx - self._first_offloaded_idx) & 1

    def _prefetch_block(self, block_idx: int) -> None:
        if block_idx not in self._offloaded_set:
            return
        slot = self._slot_for_block(block_idx)
        host_buf = self._block_host_bufs[block_idx]
        dst = self._block_slots[slot]
        n = host_buf.numel()
        if self.is_cuda and self.h2d_stream is not None and host_buf.is_pinned():
            with torch.cuda.stream(self.h2d_stream):
                if self._block_comp_recorded[slot] and self._block_comp_done[slot] is not None:
                    self.h2d_stream.wait_event(self._block_comp_done[slot])
                dst[:n].copy_(host_buf, non_blocking=True)
                if self._block_h2d_done[slot] is not None:
                    self._block_h2d_done[slot].record(self.h2d_stream)
        else:
            dst[:n].copy_(host_buf, non_blocking=False)
            if self.is_cuda and self._block_h2d_done[slot] is not None:
                self._block_h2d_done[slot].record(torch.cuda.current_stream(self.device))

    def _prefetch_block_lora(self, block_idx: int) -> None:
        host_buf = self._lora_block_host.get(block_idx)
        if host_buf is None or not self._lora_slots:
            return
        slot = block_idx & 1
        dst = self._lora_slots[slot]
        n = host_buf.numel()
        if self.is_cuda and self.h2d_stream is not None and host_buf.is_pinned():
            with torch.cuda.stream(self.h2d_stream):
                if self._lora_comp_recorded[slot] and self._lora_comp_done[slot] is not None:
                    self.h2d_stream.wait_event(self._lora_comp_done[slot])
                dst[:n].copy_(host_buf, non_blocking=True)
                if self._lora_h2d_done[slot] is not None:
                    self._lora_h2d_done[slot].record(self.h2d_stream)
        else:
            dst[:n].copy_(host_buf, non_blocking=False)
            if self.is_cuda and self._lora_h2d_done[slot] is not None:
                self._lora_h2d_done[slot].record(torch.cuda.current_stream(self.device))

    def _prefetch_refiner_block(self, r_idx: int, *, wait_prev_compute: bool) -> None:
        host_buf = self._refiner_host_bufs.get(r_idx)
        lora_host = self._lora_refiner_host.get(r_idx)
        use_async = (
            self.is_cuda
            and self.h2d_stream is not None
            and (host_buf is None or host_buf.is_pinned())
            and (lora_host is None or lora_host.is_pinned())
        )
        if use_async and self.h2d_stream is not None:
            with torch.cuda.stream(self.h2d_stream):
                if wait_prev_compute and self._refiner_comp_done is not None:
                    self.h2d_stream.wait_event(self._refiner_comp_done)
                if host_buf is not None and self._refiner_slot is not None:
                    self._refiner_slot[: host_buf.numel()].copy_(host_buf, non_blocking=True)
                if lora_host is not None and self._refiner_lora_slot is not None:
                    self._refiner_lora_slot[: lora_host.numel()].copy_(lora_host, non_blocking=True)
                if self._refiner_h2d_done is not None:
                    self._refiner_h2d_done.record(self.h2d_stream)
        else:
            if host_buf is not None and self._refiner_slot is not None:
                self._refiner_slot[: host_buf.numel()].copy_(host_buf, non_blocking=False)
            if lora_host is not None and self._refiner_lora_slot is not None:
                self._refiner_lora_slot[: lora_host.numel()].copy_(lora_host, non_blocking=False)
            if self.is_cuda and self._refiner_h2d_done is not None:
                self._refiner_h2d_done.record(torch.cuda.current_stream(self.device))

    # ------------------------------------------------------------------
    # Hook registration
    # ------------------------------------------------------------------

    def _register_hooks(self, dit: nn.Module, token_refiner: nn.Module | None) -> None:
        def _dit_pre(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
            if self._first_offloaded_idx == 0:
                self._prefetch_block(0)
            if 0 in self._lora_block_host:
                self._prefetch_block_lora(0)

        self._handles.append(dit.register_forward_pre_hook(_dit_pre))

        if token_refiner is not None and self._num_refiner_blocks > 0:
            def _refiner_pre(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
                if self._refiner_max_bytes > 0:
                    self._refiner_slot = torch.empty(
                        self._refiner_max_bytes, dtype=torch.uint8, device=self.device
                    )
                if self._lora_refiner_max_bytes > 0:
                    self._refiner_lora_slot = torch.empty(
                        self._lora_refiner_max_bytes, dtype=torch.uint8, device=self.device
                    )
                if self.is_cuda and self.h2d_stream is not None and self.pin_token_refiner:
                    self.h2d_stream.wait_stream(torch.cuda.current_stream(self.device))
                self._prefetch_refiner_block(0, wait_prev_compute=False)

            def _refiner_post(_mod: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
                self._active_refiner_lora.clear()
                if self._refiner_slot is not None:
                    if self.is_cuda and self.h2d_stream is not None:
                        self._refiner_slot.record_stream(self.h2d_stream)
                    self._refiner_slot = None
                if self._refiner_lora_slot is not None:
                    if self.is_cuda and self.h2d_stream is not None:
                        self._refiner_lora_slot.record_stream(self.h2d_stream)
                    self._refiner_lora_slot = None

            self._handles.append(token_refiner.register_forward_pre_hook(_refiner_pre))
            self._handles.append(token_refiner.register_forward_hook(_refiner_post))

            refiner_blocks = token_refiner.blocks
            for r_idx in range(self._num_refiner_blocks):
                def _make_r_pre(idx: int):
                    def _r_pre(_m: nn.Module, _inp: tuple[Any, ...]) -> None:
                        if self.is_cuda and self._refiner_h2d_done is not None:
                            torch.cuda.current_stream(self.device).wait_event(self._refiner_h2d_done)
                        if self._refiner_slot is not None and idx in self._refiner_specs:
                            bindings = _build_slot_bindings(self._refiner_slot, self._refiner_specs[idx])
                            _apply_bindings(bindings)
                        if self._refiner_lora_slot is not None and idx in self._lora_refiner_specs:
                            self._active_refiner_lora.clear()
                            self._active_refiner_lora.update(
                                _build_lora_slot_views(self._refiner_lora_slot, self._lora_refiner_specs[idx])
                            )

                    return _r_pre

                def _make_r_post(idx: int):
                    def _r_post(_m: nn.Module, _inp: tuple[Any, ...], _out: Any) -> None:
                        if self.is_cuda and self._refiner_comp_done is not None:
                            self._refiner_comp_done.record(torch.cuda.current_stream(self.device))
                        if idx in self._refiner_cpu_bindings:
                            _apply_bindings(self._refiner_cpu_bindings[idx])
                        self._active_refiner_lora.clear()
                        if idx + 1 < self._num_refiner_blocks:
                            self._prefetch_refiner_block(idx + 1, wait_prev_compute=True)

                    return _r_post

                self._handles.append(refiner_blocks[r_idx].register_forward_pre_hook(_make_r_pre(r_idx)))
                self._handles.append(refiner_blocks[r_idx].register_forward_hook(_make_r_post(r_idx)))

        blocks = dit.blocks
        for b_idx in range(self._num_blocks):
            is_offloaded = b_idx in self._offloaded_set
            next_idx = b_idx + 1
            next_is_offloaded = next_idx in self._offloaded_set

            def _make_b_pre(idx: int, offloaded: bool, nxt: int, nxt_offloaded: bool):
                def _b_pre(_m: nn.Module, _inp: tuple[Any, ...]) -> None:
                    cur_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None

                    if offloaded:
                        slot = self._slot_for_block(idx)
                        if cur_stream is not None and self._block_h2d_done[slot] is not None:
                            cur_stream.wait_event(self._block_h2d_done[slot])
                        _apply_bindings(self._block_slot_bindings[(idx, slot)])

                    if idx in self._lora_block_host:
                        l_slot = idx & 1
                        if cur_stream is not None and self._lora_h2d_done[l_slot] is not None:
                            cur_stream.wait_event(self._lora_h2d_done[l_slot])
                        slot_views = self._lora_block_slot_views[(idx, l_slot)]
                        inline_mods = self._lora_inline_block_mods.get(idx)
                        if inline_mods:
                            for m_name, mod in inline_mods:
                                a_v, b_v = slot_views[m_name]
                                mod._buffers["lora_a"] = a_v
                                mod._buffers["lora_b"] = b_v
                        if len(inline_mods or ()) < len(slot_views):
                            self._active_block_lora.clear()
                            self._active_block_lora.update(slot_views)

                    if nxt_offloaded:
                        self._prefetch_block(nxt)
                    if nxt in self._lora_block_host:
                        self._prefetch_block_lora(nxt)

                return _b_pre

            def _make_b_post(idx: int, offloaded: bool):
                def _b_post(_m: nn.Module, _inp: tuple[Any, ...], _out: Any) -> None:
                    cur_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None
                    if offloaded:
                        slot = self._slot_for_block(idx)
                        if cur_stream is not None and self._block_comp_done[slot] is not None:
                            self._block_comp_done[slot].record(cur_stream)
                            self._block_comp_recorded[slot] = True
                        _apply_bindings(self._block_cpu_bindings[idx])
                    if idx in self._lora_block_host:
                        l_slot = idx & 1
                        if cur_stream is not None and self._lora_comp_done[l_slot] is not None:
                            self._lora_comp_done[l_slot].record(cur_stream)
                            self._lora_comp_recorded[l_slot] = True
                        inline_mods = self._lora_inline_block_mods.get(idx)
                        if inline_mods:
                            for _, mod in inline_mods:
                                mod._buffers["lora_a"] = None
                                mod._buffers["lora_b"] = None
                        self._active_block_lora.clear()

                return _b_post

            self._handles.append(
                blocks[b_idx].register_forward_pre_hook(
                    _make_b_pre(b_idx, is_offloaded, next_idx, next_is_offloaded)
                )
            )
            self._handles.append(
                blocks[b_idx].register_forward_hook(_make_b_post(b_idx, is_offloaded))
            )

    # ------------------------------------------------------------------
    # Stage 4: temporary GPU suspend / resume (no checkpoint re-read)
    # ------------------------------------------------------------------

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    def suspend_gpu(self) -> dict[str, Any]:
        """Park every GPU-resident DiT tensor in pageable host RAM and free ALL GPU staging slots.

        The Pinned Host block / LoRA buffers are untouched, so :meth:`resume_gpu` never re-reads the
        multi-GB checkpoint from disk. Must be called between forwards (all hooks have restored the
        CPU bindings of offloaded blocks), e.g. between sampling passes.
        """
        if not self._attached or self._dit is None:
            raise RuntimeError("suspend_gpu() requires an attached offloader.")
        if self._suspended:
            return dict(self._suspend_stats)

        t0 = time.perf_counter()
        alloc_before = torch.cuda.memory_allocated(self.device) if self.is_cuda else 0
        if self.is_cuda:
            if self.h2d_stream is not None:
                self.h2d_stream.synchronize()
            torch.cuda.synchronize(self.device)

        moved: list[tuple[nn.Module, str, str]] = []
        moved_bytes = 0
        for owner, kind, name, tensor in _collect_module_tensors(self._dit):
            if tensor.device.type != self.device.type:
                continue
            nbytes = tensor.numel() * tensor.element_size()
            if kind == "param":
                tensor.data = tensor.data.to("cpu")
            else:
                owner._buffers[name] = tensor.detach().to("cpu")
            moved.append((owner, kind, name))
            moved_bytes += nbytes
        self._suspended_tensors = moved

        staging_bytes = sum(s.numel() for s in self._block_slots) + sum(s.numel() for s in self._lora_slots)
        self._block_slot_bindings.clear()
        self._lora_block_slot_views.clear()
        self._block_slots.clear()
        self._lora_slots.clear()
        self._refiner_slot = None
        self._refiner_lora_slot = None
        self._active_block_lora.clear()
        self._active_refiner_lora.clear()
        gc.collect()
        if self.is_cuda:
            torch.cuda.empty_cache()
        alloc_after = torch.cuda.memory_allocated(self.device) if self.is_cuda else 0
        self._suspended = True
        self._suspend_stats = {
            "suspended": True,
            "moved_tensors": len(moved),
            "moved_gb": round(moved_bytes / (1024 ** 3), 3),
            "staging_freed_gb": round(staging_bytes / (1024 ** 3), 3),
            "vram_allocated_before_gb": round(alloc_before / (1024 ** 3), 3),
            "vram_allocated_after_gb": round(alloc_after / (1024 ** 3), 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        logger.info("PinnedAsyncBlockOffloader suspended: %s", self._suspend_stats)
        return dict(self._suspend_stats)

    def resume_gpu(self) -> dict[str, Any]:
        """Undo :meth:`suspend_gpu`: restore resident tensors and re-create the GPU staging slots."""
        if not self._attached or self._dit is None:
            raise RuntimeError("resume_gpu() requires an attached offloader.")
        if not self._suspended:
            return {"suspended": False, "noop": True}

        t0 = time.perf_counter()
        for owner, kind, name in self._suspended_tensors:
            if kind == "param":
                p = owner._parameters[name]
                p.data = p.data.to(self.device)
            else:
                owner._buffers[name] = owner._buffers[name].to(self.device)
        n_restored = len(self._suspended_tensors)
        self._suspended_tensors = []

        staging_bytes = 0
        max_block_bytes = max((hb.numel() for hb in self._block_host_bufs.values()), default=0)
        if self._offloaded_block_indices and max_block_bytes > 0:
            self._block_slots = [
                torch.empty(max_block_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_block_bytes, dtype=torch.uint8, device=self.device),
            ]
            staging_bytes += 2 * max_block_bytes
            for idx in self._offloaded_block_indices:
                specs = self._block_specs[idx]
                self._block_slot_bindings[(idx, 0)] = _build_slot_bindings(self._block_slots[0], specs)
                self._block_slot_bindings[(idx, 1)] = _build_slot_bindings(self._block_slots[1], specs)
        max_lora_bytes = max((hb.numel() for hb in self._lora_block_host.values()), default=0)
        if max_lora_bytes > 0:
            self._lora_slots = [
                torch.empty(max_lora_bytes, dtype=torch.uint8, device=self.device),
                torch.empty(max_lora_bytes, dtype=torch.uint8, device=self.device),
            ]
            staging_bytes += 2 * max_lora_bytes
            for b_idx, specs in self._lora_block_specs.items():
                self._lora_block_slot_views[(b_idx, 0)] = _build_lora_slot_views(self._lora_slots[0], specs)
                self._lora_block_slot_views[(b_idx, 1)] = _build_lora_slot_views(self._lora_slots[1], specs)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            if self.h2d_stream is not None:
                self.h2d_stream.wait_stream(torch.cuda.current_stream(self.device))
        self._block_comp_recorded = [False, False]
        self._lora_comp_recorded = [False, False]
        self._suspended = False
        stats = {
            "suspended": False,
            "restored_tensors": n_restored,
            "staging_gb": round(staging_bytes / (1024 ** 3), 3),
            "vram_allocated_gb": round((torch.cuda.memory_allocated(self.device) if self.is_cuda else 0) / (1024 ** 3), 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        logger.info("PinnedAsyncBlockOffloader resumed: %s", stats)
        return stats

    # ------------------------------------------------------------------
    # Deterministic teardown (called by release_stage() via detach())
    # ------------------------------------------------------------------

    def detach(self) -> int:
        """Synchronize streams, remove all hooks, and free all GPU & Pinned Host buffers."""
        if self.is_cuda:
            try:
                if self.h2d_stream is not None:
                    self.h2d_stream.synchronize()
            except Exception as exc:
                logger.debug("h2d_stream.synchronize() raised %s", exc)
            try:
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                logger.debug("torch.cuda.synchronize() raised %s", exc)

        removed = 0
        for h in list(self._handles) + list(self._lora_handles):
            if h is not None and hasattr(h, "remove"):
                try:
                    h.remove()
                    removed += 1
                except Exception as exc:
                    logger.debug("hook handle.remove() raised %s", exc)
        self._handles.clear()
        self._lora_handles.clear()

        # Restore original block forwards cleanly
        for blk, orig_fwd in self._compile_orig_forwards:
            try:
                blk.forward = orig_fwd
            except Exception:
                pass
        self._compile_orig_forwards.clear()
        self._compile_template = None
        self._compile_enabled = False

        for inline_mods in self._lora_inline_block_mods.values():
            for _, mod in inline_mods:
                clear_fn = getattr(mod, "clear_inline_lora", None)
                if callable(clear_fn):
                    clear_fn()
        self._lora_inline_block_mods.clear()

        self._active_block_lora.clear()
        self._active_refiner_lora.clear()
        self._block_slot_bindings.clear()
        self._lora_block_slot_views.clear()
        self._block_slots.clear()
        self._lora_slots.clear()
        self._refiner_slot = None
        self._refiner_lora_slot = None

        for bindings in self._block_cpu_bindings.values():
            for owner, kind, attr_name, _ in bindings:
                if kind == "param":
                    owner._parameters.pop(attr_name, None)
                else:
                    owner._buffers.pop(attr_name, None)
        for bindings in self._refiner_cpu_bindings.values():
            for owner, kind, attr_name, _ in bindings:
                if kind == "param":
                    owner._parameters.pop(attr_name, None)
                else:
                    owner._buffers.pop(attr_name, None)

        self._block_cpu_bindings.clear()
        self._refiner_cpu_bindings.clear()
        self._block_specs.clear()
        self._refiner_specs.clear()
        self._lora_block_specs.clear()
        self._lora_refiner_specs.clear()

        self._block_host_bufs.clear()
        self._refiner_host_bufs.clear()
        self._lora_block_host.clear()
        self._lora_refiner_host.clear()
        self._block_host_slab = None
        self._block_host_slabs.clear()
        self._lora_host_slab = None

        self._block_h2d_done = [None, None]
        self._block_comp_done = [None, None]
        self._block_comp_recorded = [False, False]
        self._lora_h2d_done = [None, None]
        self._lora_comp_done = [None, None]
        self._lora_comp_recorded = [False, False]
        self._refiner_h2d_done = None
        self._refiner_comp_done = None
        self.h2d_stream = None
        self._dit = None
        self._attached = False
        self._suspended = False
        self._suspended_tensors = []

        return removed

    def release(self) -> int:
        """Alias for ``detach()``."""
        return self.detach()


__all__ = [
    "LoRASlotSpec",
    "MAX_PINNED_CHECKPOINT_GB",
    "MIN_FREE_HOST_RAM_DURING_PIN_GB",
    "PACK_ALIGNMENT_BYTES",
    "PinnedAsyncBlockOffloader",
    "TensorSlotSpec",
    "VALID_COMPILE_MODES",
    "compiled_varlen_sageattn_scope",
    "compute_effective_resident_gb",
    "h3_fx_memory_opt_backend",
    "resolve_compile_backend",
]
