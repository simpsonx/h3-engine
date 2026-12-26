"""Unit tests for Stage 2 Pinned RAM + 2-Stream Async H2D Block Offloader."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import src.engine_worker as ew  # noqa: E402
import src.validator as validator  # noqa: E402
from src.async_offload import (  # noqa: E402
    PinnedAsyncBlockOffloader,
    _alloc_host_buffer,
)


class _DummyQuantLinear(nn.Module):
    """Minimal quantized-style module with int8 + float8_e4m3fn + float32 buffers."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.in_features = dim
        self.out_features = dim
        self.register_buffer("weight", torch.randint(-8, 8, (dim, dim), dtype=torch.int8))
        self.register_buffer("weight_s_rel", torch.ones((dim, 1), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_s_channel", torch.full((dim,), 0.05, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            self.weight.to(torch.float32)
            * self.weight_s_rel.to(torch.float32)
            * self.weight_s_channel.unsqueeze(1)
        ).to(x.dtype)
        return F.linear(x, w, self.bias.to(x.dtype))


class _DummyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, dtype=torch.bfloat16)
        self.proj = _DummyQuantLinear(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(self.norm(x))


class _DummyRefinerBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.fc(x)


class _DummyRefiner(nn.Module):
    def __init__(self, dim: int, n_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_DummyRefinerBlock(dim) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return self.final_norm(x)


class _DummyDiT(nn.Module):
    def __init__(self, dim: int = 64, n_blocks: int = 6) -> None:
        super().__init__()
        self.condition_proj = nn.Linear(dim, dim, dtype=torch.bfloat16)
        self.token_refiner = _DummyRefiner(dim, n_blocks=2)
        self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(n_blocks)])
        self.final_layer = nn.Linear(dim, dim, dtype=torch.bfloat16)
        self.register_buffer("adaln_t_table", torch.ones(4, dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = self.token_refiner(self.condition_proj(cond))
        h = x + c.mean(dim=1, keepdim=True) + self.adaln_t_table[0]
        for b in self.blocks:
            h = b(h)
        return self.final_layer(h)


def _make_dummy_lora_state(dim: int, n_blocks: int, rank: int = 8) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(77)
    state: dict[str, torch.Tensor] = {}
    for i in range(n_blocks):
        state[f"blocks.{i}.proj.lora_A.default.weight"] = (
            torch.randn(rank, dim, generator=g, dtype=torch.bfloat16) * 0.05
        )
        state[f"blocks.{i}.proj.lora_B.default.weight"] = (
            torch.randn(dim, rank, generator=g, dtype=torch.bfloat16) * 0.05
        )
    for j in range(2):
        state[f"token_refiner.blocks.{j}.fc.lora_A.default.weight"] = (
            torch.randn(rank, dim, generator=g, dtype=torch.bfloat16) * 0.05
        )
        state[f"token_refiner.blocks.{j}.fc.lora_B.default.weight"] = (
            torch.randn(dim, rank, generator=g, dtype=torch.bfloat16) * 0.05
        )
    return state


def test_pinned_async_offloader_parity_and_cleanup():
    torch.manual_seed(123)
    dim = 64
    n_blocks = 6
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ref_model = _DummyDiT(dim=dim, n_blocks=n_blocks)
    cand_model = copy.deepcopy(ref_model)
    lora_state = _make_dummy_lora_state(dim=dim, n_blocks=n_blocks)

    # Reference model on target device with standard LoRA hooks
    ref_model.to(dev)
    from src.turbo_lora import attach_lora_hooks

    ref_handles, _ = attach_lora_hooks(ref_model, lora_state, strength=0.85, pin_memory=False)

    # Candidate model with PinnedAsyncBlockOffloader: force all 6 blocks + 2 refiner blocks offloaded
    offloader = PinnedAsyncBlockOffloader(
        cand_model,
        device=dev,
        resident_vram_gb=0.0,
        offload_token_refiner=True,
        pin_token_refiner=False,
        pin_memory=True,
    )
    stats = offloader.attach()
    assert stats["mode"] == "pinned_async"
    assert stats["resident_blocks"] == 0
    assert stats["offloaded_blocks"] == n_blocks
    assert stats["token_refiner_offloaded"] is True
    assert stats["token_refiner_pinned"] is False
    if dev == "cuda":
        assert offloader.h2d_stream is not None
        assert len(offloader._block_slots) == 2
        assert all(buf.is_pinned() for buf in offloader._block_host_bufs.values())
        assert all(not buf.is_pinned() for buf in offloader._refiner_host_bufs.values())

    _, lora_stats = offloader.attach_turbo_lora(lora_state, strength=0.85)
    assert lora_stats["attached"] == n_blocks + 2
    assert lora_stats["async_prefetched_pairs"] == n_blocks + 2

    # Run 3 consecutive forward steps to verify cross-step event reuse & refiner slot lifecycle
    with torch.no_grad():
        for step in range(3):
            x = torch.randn(2, 8, dim, device=dev, dtype=torch.bfloat16)
            c = torch.randn(2, 4, dim, device=dev, dtype=torch.bfloat16)
            y_ref = ref_model(x, c)
            y_cand = cand_model(x, c)
            if dev == "cuda":
                torch.cuda.synchronize()
            assert torch.allclose(y_ref, y_cand, atol=1e-2, rtol=1e-2), (
                f"Step {step} mismatch: max_diff={(y_ref - y_cand).abs().max().item()}"
            )
            # Refiner staging slot must be freed after each forward
            assert offloader._refiner_slot is None
            assert offloader._refiner_lora_slot is None

    # Cleanup reference handles
    for h in ref_handles:
        h.remove()

    # Deterministic cleanup via detach()
    removed = offloader.detach()
    assert removed > 0
    assert offloader.is_attached is False
    assert offloader.h2d_stream is None
    assert offloader._block_slots == []
    assert offloader._lora_slots == []
    assert offloader._block_host_bufs == {}
    assert offloader._refiner_host_bufs == {}
    assert offloader._lora_block_host == {}
    assert offloader._block_host_slab is None


def test_release_stage_detaches_offloader_before_severing_pipeline_and_flushes_host_cache(monkeypatch):
    events: list[str] = []

    class _FakeOffloader:
        def detach(self) -> int:
            events.append("offloader_detach")
            return 12

    class _FakeModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.disk_map = SimpleNamespace(close=lambda: events.append("pipe_disk_map_close"))
            self.w = nn.Parameter(torch.zeros(2, 2), requires_grad=False)

    fake_pipe = SimpleNamespace(
        text_encoder=None,
        dit=_FakeModule(),
        video_vae=None,
        audio_vae=None,
        controlnet=None,
        pi_h3_dwd=None,
        processor=None,
        tokenizer=None,
    )

    host_cache_calls = {"n": 0}
    if torch.cuda.is_available() and hasattr(torch._C, "_host_emptyCache"):
        orig_host_empty = torch._C._host_emptyCache

        def _spy_host_empty():
            host_cache_calls["n"] += 1
            events.append("host_empty_cache")
            return orig_host_empty()

        monkeypatch.setattr(torch._C, "_host_emptyCache", _spy_host_empty)

    # Deliberately pass fake_pipe BEFORE offloader to verify release_stage orders detach() first!
    diag = ew.release_stage([], [fake_pipe, _FakeOffloader()], min_free_ram_gb=None, stage_name="test_order")
    assert diag["handles_removed"] == 12
    assert events.index("offloader_detach") < events.index("pipe_disk_map_close")
    if torch.cuda.is_available() and hasattr(torch._C, "_host_emptyCache"):
        assert host_cache_calls["n"] == 1
        assert events.index("pipe_disk_map_close") < events.index("host_empty_cache")


def test_alloc_host_buffer_graceful_fallback_on_pinned_oom(monkeypatch):
    orig_empty = torch.empty

    def _failing_pin_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("CUDA error: out of memory (simulated hipErrorOutOfMemory)")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _failing_pin_empty)
    buf, is_pinned = _alloc_host_buffer(4096, pin_memory=True)
    assert is_pinned is False
    assert buf.shape == (4096,)
    assert buf.dtype == torch.uint8


def test_offloader_max_pinned_ram_budget_guard():
    model = _DummyDiT(dim=64, n_blocks=4)
    off = PinnedAsyncBlockOffloader(
        model,
        device="cpu",
        resident_vram_gb=0.0,
        pin_memory=False,
        max_pinned_ram_gb=1e-9,
    )
    with pytest.raises(MemoryError, match="exceeds max_pinned_ram_gb"):
        off.attach()


def test_validator_offload_mode_gating_and_hq_safety():
    # fast_w4a8_4step defaults to pinned_async with 2.5 GiB resident budget
    r_fast = validator.validate_request(
        {
            "preset": "fast_w4a8_4step",
            "prompt": "A sunlit courtyard.",
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert r_fast["ok"] is True, r_fast["errors"]
    assert r_fast["normalized"]["offload_mode"] == "pinned_async"
    assert r_fast["normalized"]["offload_resident_gb"] == 2.5

    # All 19.5 GB HQ presets stay on safe auto_vram by default
    for hq_preset in (
        "prod_8step_v12_768p",
        "ref_dope_8step_v12_768p",
        "long_continue_8step_v12",
        "closeup_fullvae_8step",
    ):
        r_hq = validator.validate_request(
            {"preset": hq_preset, "prompt": "HQ test."},
            skip_gpu_guard=True,
        )
        assert r_hq["ok"] is True, r_hq["errors"]
        assert r_hq["normalized"]["offload_mode"] == "auto_vram"

    # Forcing pinned_async on 19.5 GB HQ checkpoint is blocked by the >14.5 GiB safety guardrail
    r_blocked = validator.validate_request(
        {
            "preset": "prod_8step_v12_768p",
            "prompt": "Should fail safety guard.",
            "offload_mode": "pinned_async",
        },
        allow_overrides=True,
        skip_gpu_guard=True,
    )
    assert r_blocked["ok"] is False
    assert any("14.5 GiB" in e for e in r_blocked["errors"])

    # Invalid offload_mode or negative offload_resident_gb rejected
    r_bad_mode = validator.validate_request(
        {"preset": "fast_w4a8_4step", "prompt": "test", "offload_mode": "invalid_mode"},
        allow_overrides=True,
        skip_gpu_guard=True,
    )
    assert r_bad_mode["ok"] is False
    assert any("offload_mode" in e for e in r_bad_mode["errors"])

    r_bad_res = validator.validate_request(
        {"preset": "fast_w4a8_4step", "prompt": "test", "offload_resident_gb": -1.0},
        skip_gpu_guard=True,
    )
    assert r_bad_res["ok"] is False
    assert any("offload_resident_gb" in e for e in r_bad_res["errors"])


def test_stage3_compute_effective_resident_gb_dynamic_calibration():
    from src.async_offload import compute_effective_resident_gb

    # Standard 832x480 / 124f (14,430 video tokens <= 16,000) keeps full 2.5 GiB
    assert (
        compute_effective_resident_gb(2.5, 12.0, width=832, height=480, num_frames=124)
        == 2.5
    )
    # 864x480 / 243f (29,160 video tokens >= 24,000) scales down to 0.5 GiB
    assert (
        compute_effective_resident_gb(2.5, 12.0, width=864, height=480, num_frames=243)
        == 0.5
    )
    # Mid-range 175f tapers smoothly between 2.5 and 0.5 GiB
    mid = compute_effective_resident_gb(2.5, 12.0, width=832, height=480, num_frames=175)
    assert 0.5 < mid < 2.5
    # Low vram_limit_gb still caps cleanly
    assert (
        compute_effective_resident_gb(2.5, 7.0, width=832, height=480, num_frames=124)
        == 1.0
    )


def test_stage3_resolve_compile_backend_and_inductor_guard(monkeypatch):
    import src.async_offload as ao

    # When Triton is unavailable, 'auto' selects 'h3_fx_opt' and explicit 'inductor' fails fast
    monkeypatch.setattr(ao, "_triton_inductor_available", lambda: (False, "triton missing"))
    name_auto, fn_auto = ao.resolve_compile_backend("auto")
    assert name_auto == "h3_fx_opt"
    assert callable(fn_auto)

    with pytest.raises(RuntimeError, match="Explicit compile_mode='inductor' unavailable"):
        ao.resolve_compile_backend("inductor")

    # Invalid compile_mode rejected
    with pytest.raises(ValueError, match="Unsupported compile_mode"):
        ao.resolve_compile_backend("nonexistent_mode")

    # Standard backends resolve cleanly
    for mode in ("h3_fx_opt", "aot_eager", "eager", "cudagraphs"):
        bname, bfn = ao.resolve_compile_backend(mode)
        assert bname == mode
        assert bfn is not None


def test_stage3_inline_lora_zero_hooks_reversible_and_block_compile():
    from src.turbo_lora import (
        InlineLoRALinear,
        attach_inline_lora,
        attach_lora_hooks,
        detach_inline_lora,
    )

    torch.manual_seed(321)
    dim = 64
    n_blocks = 4

    # 1. Verify attach_inline_lora on nn.Linear has 0 hooks, exact parity, and full reversibility
    class _SmallNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    net_hook = _SmallNet()
    net_inline = copy.deepcopy(net_hook)
    lora_state = {
        "fc.lora_A.default.weight": torch.randn(8, dim, dtype=torch.bfloat16) * 0.05,
        "fc.lora_B.default.weight": torch.randn(dim, 8, dtype=torch.bfloat16) * 0.05,
    }
    handles, _ = attach_lora_hooks(net_hook, lora_state, strength=0.85, pin_memory=False)
    inline_handle, inline_stats = attach_inline_lora(net_inline, lora_state, strength=0.85)
    assert inline_stats["attached"] == 1
    assert inline_stats["hooks_registered"] == 0
    assert isinstance(net_inline.fc, InlineLoRALinear)
    assert len(net_inline.fc._forward_hooks) == 0

    x = torch.randn(4, dim, dtype=torch.bfloat16)
    with torch.no_grad():
        y_hook = net_hook(x)
        y_inline = net_inline(x)
    assert torch.allclose(y_hook, y_inline, atol=1e-2, rtol=1e-2)

    for h in handles:
        h.remove()
    detach_inline_lora(inline_handle)
    assert isinstance(net_inline.fc, nn.Linear)
    with torch.no_grad():
        assert torch.equal(net_hook(x), net_inline(x))

    # 2. Verify PinnedAsyncBlockOffloader.enable_block_compile with h3_fx_opt (0 graph breaks)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ref_dit = _DummyDiT(dim=dim, n_blocks=n_blocks).to(dev)
    cmp_dit = copy.deepcopy(ref_dit)
    off = PinnedAsyncBlockOffloader(
        cmp_dit,
        device=dev,
        resident_vram_gb=0.0,
        offload_token_refiner=True,
        pin_token_refiner=False,
        pin_memory=False,
    )
    off.attach()
    cstats = off.enable_block_compile(compile_mode="h3_fx_opt", fullgraph=True)
    assert cstats["compile_dit"] is True
    assert cstats["compile_backend"] == "h3_fx_opt"
    assert cstats["fullgraph"] is True
    assert cstats["compiled_blocks"] == n_blocks

    with torch.no_grad():
        inp_x = torch.randn(2, 8, dim, device=dev, dtype=torch.bfloat16)
        inp_c = torch.randn(2, 4, dim, device=dev, dtype=torch.bfloat16)
        y_ref = ref_dit(inp_x, inp_c)
        y_cmp1 = cmp_dit(inp_x, inp_c)
        compiles_after_1 = off.get_compile_stats()["graph_compiles_total"]
        y_cmp2 = cmp_dit(inp_x, inp_c)
        compiles_after_2 = off.get_compile_stats()["graph_compiles_total"]
        if dev == "cuda":
            torch.cuda.synchronize()
    assert torch.allclose(y_ref, y_cmp1, atol=1e-2, rtol=1e-2)
    assert torch.allclose(y_ref, y_cmp2, atol=1e-2, rtol=1e-2)
    assert off.get_compile_stats()["graph_breaks"] == 0
    assert compiles_after_2 == compiles_after_1  # zero recompiles on step 2

    off.detach()
    assert off.is_attached is False
    assert off._compile_enabled is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU")
def test_stage3_real_minimax_block_zero_graph_breaks_gpu():
    """Verify real MiniMaxH3DiTBlock + W4A8Int8Linear inline LoRA + varlen_sageattn has 0 graph breaks."""
    from diffsynth.models.minimax_h3_dit_comfy import MiniMaxH3DiTComfyPruned
    from src.async_offload import compiled_varlen_sageattn_scope
    from src.w4a8_quant import W4A8Int8Linear

    with torch.device("meta"):
        dit = MiniMaxH3DiTComfyPruned()
    blk = dit.blocks[0]
    del dit

    def _mat(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and name in ("qkv_proj", "out_proj", "fc1", "fc2"):
                w4 = W4A8Int8Linear(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    group_size=16,
                    convrot_groupsize=256,
                    compute_dtype=torch.bfloat16,
                ).to("cuda")
                w4.weight.zero_()
                w4.weight_s_rel.fill_(1.0)
                w4.weight_s_channel.fill_(0.01)
                w4.weight_codebook.copy_(torch.linspace(-1.0, 1.0, 16, device="cuda"))
                r = 192 if name == "qkv_proj" else 64
                w4.set_inline_lora(
                    torch.zeros((r, child.in_features), device="cuda", dtype=torch.bfloat16),
                    torch.zeros((child.out_features, r), device="cuda", dtype=torch.bfloat16),
                    strength=0.85,
                )
                setattr(mod, name, w4)
            else:
                _mat(child)
        for pn, p in list(mod._parameters.items()):
            if p is not None and p.device.type == "meta":
                mod._parameters[pn] = nn.Parameter(
                    torch.zeros(p.shape, dtype=torch.bfloat16, device="cuda"), requires_grad=False
                )
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                mod._buffers[bn] = torch.zeros(b.shape, dtype=b.dtype, device="cuda")

    _mat(blk)
    blk.eval()

    L = 256
    x = torch.randn(L, 5376, device="cuda", dtype=torch.bfloat16)
    t_emb = torch.randn(3, 8, device="cuda", dtype=torch.bfloat16)
    cidx = torch.zeros(L, dtype=torch.long, device="cuda")
    rope = torch.zeros(L, 64, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, L], dtype=torch.int32, device="cuda")

    with torch.no_grad(), compiled_varlen_sageattn_scope():
        exp = torch._dynamo.explain(blk)(
            x, t_emb=t_emb, combined_indices=cidx, rope_freqs=rope, cu_seqlens=cu, max_seqlen=L
        )
    assert exp.graph_count == 1
    assert exp.graph_break_count == 0
    del blk, x, t_emb, cidx, rope, cu
    torch.cuda.empty_cache()
