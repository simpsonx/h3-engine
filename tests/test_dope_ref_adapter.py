"""Tests for src/dope_ref_adapter.py (C1 .diff/.diff_b runtime hooks)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.env_guard as env_guard  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import pytest  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

env_guard.apply_torch_guards()

import comfy_kitchen as ck  # noqa: E402
from src.dope_ref_adapter import DopeRefAdapter  # noqa: E402


class _TinyDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 32, bias=True).to(torch.bfloat16)
        self.norm = nn.RMSNorm(32, eps=1e-6).to(torch.bfloat16)


def test_doperef_linear_and_norm_hooks_exact_and_reversible(tmp_path: Path):
    torch.manual_seed(0)
    model = _TinyDiT()
    orig_proj_w = model.proj.weight.detach().clone()
    orig_norm_w = model.norm.weight.detach().clone()

    dw = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
    db = torch.randn(32, dtype=torch.bfloat16) * 0.01
    dn = torch.randn(32, dtype=torch.bfloat16) * 0.05

    diff_path = tmp_path / "tiny_diff.safetensors"
    save_file(
        {
            "diffusion_model.proj.diff": dw,
            "diffusion_model.proj.diff_b": db,
            "diffusion_model.norm.diff": dn,
        },
        str(diff_path),
    )

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        base_out = model.norm(model.proj(x))

    adapter = DopeRefAdapter(diff_path)
    with adapter.applied(model, strength=1.0, base_model_name="minimax_h3_fl2va_pruned.safetensors") as stats:
        assert stats["attached_modules"] == 2
        assert stats["attached_tensors"] == 3
        assert stats["unmatched_keys"] == []
        with torch.no_grad():
            hooked_out = model.norm(model.proj(x))

    # Base weights untouched
    assert torch.equal(model.proj.weight, orig_proj_w)
    assert torch.equal(model.norm.weight, orig_norm_w)
    # Hooked output differs from base and matches manual delta
    with torch.no_grad():
        expected_proj = F.linear(x, orig_proj_w + dw, model.proj.bias + db)
        expected_out = F.rms_norm(expected_proj, (32,), orig_norm_w + dn, eps=1e-6)
    assert not torch.allclose(hooked_out, base_out)
    assert torch.allclose(hooked_out, expected_out, atol=2e-2, rtol=2e-2)

    # Cleanly reverted after detach
    assert adapter.is_attached is False
    with torch.no_grad():
        after_out = model.norm(model.proj(x))
    assert torch.equal(after_out, base_out)


def test_doperef_fp8_lazy_hook_on_int8_convrot_gpu(tmp_path: Path):
    torch.manual_seed(7)
    k, n = 256, 256
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    qt = ck.tensor.QuantizedTensor.from_float(
        w, "TensorWiseINT8Layout", is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256
    )

    class _Int8LinearMod(nn.Module):
        def __init__(self, qdata, scale):
            super().__init__()
            self.register_buffer("qdata", qdata)
            self.register_buffer("scale", scale)

        def forward(self, inp):
            return ck.int8_linear(
                inp, self.qdata, self.scale, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
            )

    mod = _Int8LinearMod(qt._qdata.to("cuda"), qt._params.scale.to("cuda"))
    orig_qdata = mod.qdata.clone()

    dw_fp8 = (torch.randn(n, k, dtype=torch.bfloat16) * 0.02).to(torch.float8_e5m2)
    diff_path = tmp_path / "fp8_diff.safetensors"
    save_file({"diffusion_model.diff": dw_fp8}, str(diff_path))

    # Wrap inside a parent module so get_submodule("attn") matches
    parent = nn.Module()
    parent.add_module("attn", mod)
    save_file({"diffusion_model.attn.diff": dw_fp8}, str(diff_path))

    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y_base = parent.attn(x)

    adapter = DopeRefAdapter(diff_path)
    with adapter.applied(parent, strength=1.0, base_model_name="fl2va") as stats:
        assert stats["fp8_tensors"] == 1
        assert adapter.deltas["attn"]["weight"].device.type == "cpu"
        assert adapter.deltas["attn"]["weight"].dtype == torch.float8_e5m2
        with torch.no_grad():
            y_hook = parent.attn(x)

    torch.cuda.synchronize()
    assert torch.isfinite(y_hook).all()
    assert torch.equal(mod.qdata, orig_qdata)
    expected = y_base + F.linear(x, dw_fp8.to(device="cuda", dtype=torch.bfloat16))
    assert torch.allclose(y_hook, expected, atol=2e-2, rtol=2e-2)


def test_doperef_refuses_ref2va_base_by_default(tmp_path: Path):
    diff_path = tmp_path / "empty.safetensors"
    save_file({"diffusion_model.proj.diff": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(diff_path))
    adapter = DopeRefAdapter(diff_path)
    with pytest.raises(ValueError, match="ref2va"):
        adapter.attach(_TinyDiT(), base_model_name="minimax_h3_ref2va_pruned_int8_convrot.safetensors")


def test_doperef_svd_lora_pair_hook_exact(tmp_path: Path):
    torch.manual_seed(3)
    model = _TinyDiT()
    a = torch.randn(8, 64, dtype=torch.bfloat16) * 0.05
    b = torch.randn(32, 8, dtype=torch.bfloat16) * 0.05
    bias = torch.randn(32, dtype=torch.bfloat16) * 0.01

    svd_path = tmp_path / "svd_diff.safetensors"
    save_file(
        {
            "diffusion_model.proj.diff_lora_a": a,
            "diffusion_model.proj.diff_lora_b": b,
            "diffusion_model.proj.diff_b": bias,
        },
        str(svd_path),
    )

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        base_out = model.proj(x)
        expected = base_out + F.linear(x, b @ a, bias)

    adapter = DopeRefAdapter(svd_path)
    with adapter.applied(model, strength=1.0, base_model_name="fl2va") as stats:
        assert stats["attached_modules"] == 1
        assert stats["fp8_tensors"] == 0
        with torch.no_grad():
            hooked_out = model.proj(x)
    assert torch.allclose(hooked_out, expected, atol=2e-2, rtol=2e-2)


def test_pin_memory_policy_respected_by_doperef_and_turbo_lora(tmp_path: Path):
    from src.turbo_lora import attach_lora_hooks

    assert env_guard.PIN_MEMORY is False
    diff_path = tmp_path / "pin_test.safetensors"
    save_file({"diffusion_model.proj.diff": torch.randn(32, 64, dtype=torch.bfloat16)}, str(diff_path))

    # Default (env_guard.PIN_MEMORY == False) must NOT pin host memory
    adapter_default = DopeRefAdapter(diff_path)
    assert adapter_default.pin_memory is False
    adapter_default.load_diff_state()
    assert adapter_default.deltas["proj"]["weight"].is_pinned() is False

    # Explicit pin_memory=False must NOT pin host memory
    adapter_off = DopeRefAdapter(diff_path, pin_memory=False)
    adapter_off.load_diff_state()
    assert adapter_off.deltas["proj"]["weight"].is_pinned() is False

    # Turbo LoRA hooks default (pin_memory=False) must NOT pin host memory
    model = _TinyDiT()
    lora_state = {
        "proj.lora_A.default.weight": torch.randn(4, 64, dtype=torch.bfloat16),
        "proj.lora_B.default.weight": torch.randn(32, 4, dtype=torch.bfloat16),
    }
    handles, stats = attach_lora_hooks(model, lora_state, strength=1.0)
    try:
        assert stats["attached"] == 1
        assert stats["pin_memory"] is False
        assert stats["pinned_pairs"] == 0
    finally:
        for h in handles:
            h.remove()

    # Explicit pin_memory=True pins when CUDA/ROCm is available
    if torch.cuda.is_available():
        adapter_on = DopeRefAdapter(diff_path, pin_memory=True)
        adapter_on.load_diff_state()
        assert adapter_on.deltas["proj"]["weight"].is_pinned() is True

        handles_on, stats_on = attach_lora_hooks(model, lora_state, strength=1.0, pin_memory=True)
        try:
            assert stats_on["pin_memory"] is True
            assert stats_on["pinned_pairs"] == 1
        finally:
            for h in handles_on:
                h.remove()
