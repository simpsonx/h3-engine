"""DiT compilation, attention dispatch and shared TorchDynamo backends."""

from __future__ import annotations

import contextlib
import importlib
import operator
import shutil
from typing import Any, Callable, Iterator

import torch
import torch.nn.functional as F

VALID_COMPILE_MODES = ("auto", "h3_fx_opt", "aot_eager", "cudagraphs", "eager", "inductor")
# Process-level compile backend + counter cache keyed by (block_cls, backend_name, fullgraph).
# Reusing the exact same backend callable lets TorchDynamo hit its compiled code-object
# cache across consecutive jobs (0 recompiles on warm runs) with 0 bytes of GPU tensor retention.
_COMPILE_CACHE: dict[tuple[type, str, bool], tuple[Any, list[int]]] = {}


@contextlib.contextmanager
def static_shape_compile_scope(enabled: bool) -> Iterator[None]:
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
    triton_checker: Callable[[], tuple[bool, str]] | None = None,
) -> tuple[str, Any]:
    """Resolve ``compile_mode`` to ``(backend_name, torch.compile backend arg)``.

    Never silently degrades an explicit ``"inductor"`` request if Triton is unavailable.
    """
    mode = str(compile_mode or "auto").strip().lower()
    if mode not in VALID_COMPILE_MODES:
        raise ValueError(
            f"Unsupported compile_mode {compile_mode!r}; expected one of {VALID_COMPILE_MODES}."
        )

    checker = triton_checker if triton_checker is not None else _triton_inductor_available
    if mode in ("auto", "inductor"):
        available, reason = checker()
        if available:
            return "inductor", "inductor"
        if mode == "inductor":
            raise RuntimeError(
                f"Explicit compile_mode='inductor' unavailable: {reason}. "
                "Use compile_mode='auto' or 'h3_fx_opt' on Windows ROCm without Triton."
            )
        mode = "h3_fx_opt"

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


def block_compile_backend(
    block_type: type,
    compile_mode: str,
    fullgraph: bool,
    *,
    triton_checker: Callable[[], tuple[bool, str]] | None = None,
) -> tuple[str, Any, list[int]]:
    """Resolve ``compile_mode`` before caching so ``auto`` shares the explicit backend's Dynamo identity."""
    name, _ = resolve_compile_backend(compile_mode, triton_checker=triton_checker)
    cache_key = (block_type, name, bool(fullgraph))
    cached = _COMPILE_CACHE.get(cache_key)
    if cached is None:
        counter = [0]
        _, backend = resolve_compile_backend(
            name,
            compile_counter=counter,
            triton_checker=triton_checker,
        )
        cached = (backend, counter)
        _COMPILE_CACHE[cache_key] = cached
    backend, counter = cached
    return name, backend, counter


__all__ = [
    "VALID_COMPILE_MODES",
    "_COMPILE_CACHE",
    "_ensure_varlen_sageattn_op",
    "_triton_inductor_available",
    "block_compile_backend",
    "compiled_varlen_sageattn_scope",
    "h3_fx_memory_opt_backend",
    "resolve_compile_backend",
    "static_shape_compile_scope",
]
