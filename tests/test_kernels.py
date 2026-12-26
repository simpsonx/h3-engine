"""Phase 2 / Gate 1 kernel & environment guard tests for RX 9070 XT (gfx1201).

Run via:
    python -m pytest tests/test_kernels.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure repo root is importable and import src.env_guard BEFORE torch.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.env_guard as env_guard  # noqa: E402
import torch  # noqa: E402

GUARD_INFO = env_guard.apply_torch_guards()

import comfy_kitchen as ck  # noqa: E402
import pytest  # noqa: E402
import sageattention as sa  # noqa: E402


def test_env_guards_and_rocm_device():
    assert os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] == "sage_attention"
    assert os.environ["MIOPEN_FIND_MODE"] == "2"
    assert os.environ["HSA_ENABLE_SDMA"] == "0"
    assert os.environ["MIMALLOC_PURGE_DELAY"] == "0"
    assert os.environ["MIMALLOC_PURGE_DECOMMITS"] == "1"
    assert "expandable_segments" not in os.environ["PYTORCH_ALLOC_CONF"].lower()
    assert os.environ["PYTORCH_ALLOC_CONF"] == env_guard.PYTORCH_ALLOC_CONF_VALUE
    assert torch.backends.cudnn.enabled is False

    assert torch.cuda.is_available(), "ROCm GPU not detected via torch.cuda.is_available()"
    assert getattr(torch.version, "hip", None) is not None, "Expected ROCm PyTorch build"
    dev_name = torch.cuda.get_device_name(0)
    assert any(k in dev_name for k in ("9070", "AMD", "Radeon")), f"Unexpected GPU: {dev_name}"

    # Verify attention_scope switches cleanly (sdpa maps to DiffSynth's "torch" backend) and restores prior value
    with env_guard.attention_scope("sdpa"):
        assert os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] in ("sdpa", "torch")
    assert os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] == "sage_attention"


def test_rotate_weight_patch_installed():
    # Idempotent: may already have been patched by an earlier test module in the same pytest session.
    env_guard.patch_comfy_kitchen_rotate_weight()
    fn = ck.tensor.int8_utils._rotate_weight
    assert getattr(fn, env_guard._ROTATE_WEIGHT_PATCHED_ATTR, False) is True


def test_sageattention_rdna4_head_dim_128():
    rt = sa.check_runtime()
    assert rt["gfx12_device"] is True
    assert rt["gfx12_native_enabled"] is True

    torch.manual_seed(42)
    b, h, s, d = 1, 24, 512, 128  # MiniMax H3 DiT head_dim=128
    q = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)

    out = sa.sageattn(q, k, v, tensor_layout="HND", is_causal=False)
    torch.cuda.synchronize()

    assert out.shape == (b, h, s, d)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all(), "SageAttention output contains NaN or Inf"

    # Cross-check rough numerical agreement against PyTorch SDPA
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.99, f"SageAttention diverged from SDPA: cosine={cos:.5f}"


def test_comfy_kitchen_int8_convrot_dequant_and_linear():
    backends = ck.registry.list_backends()
    assert backends["hip"]["available"] is True, "comfy-kitchen HIP backend unavailable"

    # Disable CUDA shim just like DiffSynth-Studio does when torch.version.cuda is None,
    # confirming HIP backend remains capable on ROCm.
    torch.manual_seed(123)
    m, k, n = 16, 512, 512  # k divisible by convrot_groupsize=256
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    qt = ck.tensor.QuantizedTensor.from_float(
        w,
        "TensorWiseINT8Layout",
        is_weight=True,
        per_channel=True,
        convrot=True,
        convrot_groupsize=256,
    )
    w_deq = qt.dequantize().to(torch.bfloat16)
    assert w_deq.shape == (n, k)
    assert torch.isfinite(w_deq).all(), "Dequantized INT8 ConvRot weight contains NaN/Inf"

    # Also test comfy_kitchen.int8_linear directly on HIP
    qdata = qt._qdata.to("cuda")
    scale = qt._params.scale.to("cuda")
    out = ck.int8_linear(
        x,
        qdata,
        scale,
        out_dtype=torch.bfloat16,
        convrot=True,
        convrot_groupsize=256,
    )
    torch.cuda.synchronize()

    assert out.shape == (m, n)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all(), "comfy_kitchen.int8_linear output contains NaN/Inf"

    ref = torch.nn.functional.linear(x.float(), w.float())
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    assert cos > 0.95, f"INT8 ConvRot linear diverged from fp32 ref: cosine={cos:.5f}"


def test_f8_e5m2_cast_on_gfx1201():
    """Verify F8_E5M2 -> BF16 cast works cleanly on RX 9070 XT (needed for DopeRef C1)."""
    t_src = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    t_fp8 = t_src.to(torch.float8_e5m2)
    t_back = t_fp8.to(torch.bfloat16)
    torch.cuda.synchronize()
    assert torch.isfinite(t_back).all(), "F8_E5M2 -> BF16 round-trip produced NaN/Inf"


def test_stage1_rocm_env_defaults():
    """Verify Stage 1 A/B-verified ROCm env defaults are set and rejected var is not forced."""
    assert os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"
    assert os.environ["HIP_FORCE_DEV_KERNARG"] == "1"
    assert os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] == "1"
    assert env_guard.APPLIED_ENV["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"
    assert env_guard.APPLIED_ENV["HIP_FORCE_DEV_KERNARG"] == "1"
    assert env_guard.APPLIED_ENV["TORCH_BLAS_PREFER_HIPBLASLT"] == "1"
    assert "SAGEATTENTION_ALLOW_UNVERIFIED_TORCH" not in env_guard.APPLIED_ENV
    assert torch.backends.cudnn.enabled is False


def test_w4a8_native_hip_dispatch_and_fail_fast(monkeypatch):
    """Verify strict native HIP w4a8_int8_linear dispatch and fail-fast on non-HIP fallback."""
    import src.w4a8_quant as w4a8

    # Real runtime must resolve to native HIP comfy_kitchen.backends.hip
    info = w4a8.assert_native_hip_w4a8()
    assert info["available"] is True
    assert info["is_native_hip"] is True
    assert info["backend_module"] == w4a8.EXPECTED_HIP_BACKEND_MODULE

    # Simulated silent eager fallback must fail fast
    monkeypatch.setattr(
        w4a8,
        "get_w4a8_dispatch_info",
        lambda: {
            "available": True,
            "is_native_hip": False,
            "backend_module": "comfy_kitchen.backends.eager",
            "qualname": "w4a8_int8_linear",
            "error": None,
        },
    )
    with pytest.raises(RuntimeError, match="Refusing silent fallback"):
        w4a8.assert_native_hip_w4a8()

    # Simulated unavailable kernel must fail fast
    monkeypatch.setattr(
        w4a8,
        "get_w4a8_dispatch_info",
        lambda: {
            "available": False,
            "is_native_hip": False,
            "backend_module": None,
            "qualname": None,
            "error": "missing op",
        },
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        w4a8.assert_native_hip_w4a8()
