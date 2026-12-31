"""Zero-VRAM unit & boundary regression tests for 20G auto_vram 64 GiB acceleration."""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.auto_vram_accel as ava
from src.batch_scheduler import BatchJobItem, StageState, phase2_bucket_key
from src.validator import (
    RESTRICTED_OVERRIDE_KEYS,
    get_preset_detail_dict,
    list_presets_summary,
    validate_request,
)


def _mock_vm(total_gb: float, avail_gb: float):
    gib = 1024 ** 3
    return types.SimpleNamespace(total=int(total_gb * gib), available=int(avail_gb * gib))


def _base_req(**extra):
    req = {
        "preset": "long_continue_20g_64g",
        "prompt": "Terraced green tea hills at sunrise, wind ambience, no people, no music.",
        "width": 832,
        "height": 480,
        "num_frames": 107,
        "segments": 2,
        "seed": 201,
    }
    req.update(extra)
    return req


def test_existing_presets_remain_default_off(monkeypatch):
    monkeypatch.setattr(ava.psutil, "virtual_memory", lambda: _mock_vm(64.0, 50.0))
    for p in list_presets_summary():
        name = p["name"]
        if name == "long_continue_20g_64g":
            continue
        req = {
            "preset": name,
            "prompt": "test prompt",
            "width": p["default_width"],
            "height": p["default_height"],
            "num_frames": p["default_frames"],
        }
        chk = validate_request(req, allow_overrides=False, skip_gpu_guard=True)
        assert chk["ok"], f"{name} failed validation: {chk['errors']}"
        norm = chk["normalized"]
        assert norm["dit_h2d_ring_mode"] == "none"
        assert norm["dit_linear_tail_copy"] is False

    # Unrequested context manager is a complete no-op
    with ava.AutoVramPhase2AccelContext(ring_mode="none", tail_copy=False) as ctx:
        assert ctx.stats["requested"] is False
        assert ctx.stats["active"] is False


def test_preset_public_projection_and_override_gate():
    names = {p["name"] for p in list_presets_summary()}
    assert "long_continue_20g_64g" in names

    detail = get_preset_detail_dict("long_continue_20g_64g")
    assert detail["default_width"] == 832
    assert detail["default_height"] == 480
    assert detail["default_frames"] == 107
    assert detail["max_frames"] == 107
    assert detail["max_segments"] == 2
    assert detail["supports_keyframes"] is False
    assert detail["supports_ref_image"] is False
    for secret in ("dit_h2d_ring_mode", "dit_linear_tail_copy", "dit_linear_tail_min_m", "dit_linear_tail_bytes", "pin_memory", "vram_limit_gb"):
        assert secret not in detail
    for k in ("dit_h2d_ring_mode", "dit_linear_tail_copy", "dit_linear_tail_min_m", "dit_linear_tail_bytes"):
        assert k in RESTRICTED_OVERRIDE_KEYS


def test_preset_valid_on_64g_win32(monkeypatch):
    monkeypatch.setattr(ava.sys, "platform", "win32")
    monkeypatch.setattr(ava.psutil, "virtual_memory", lambda: _mock_vm(63.9, 51.0))
    chk = validate_request(_base_req(), allow_overrides=False, skip_gpu_guard=True)
    assert chk["ok"], chk["errors"]
    norm = chk["normalized"]
    assert norm["offload_mode"] == "auto_vram"
    assert norm["vram_limit_gb"] == 9.0
    assert norm["pin_memory"] is True
    assert norm["dit_h2d_ring_mode"] == "two_tier_512m"
    assert norm["dit_linear_tail_copy"] is True
    assert norm["dit_linear_tail_min_m"] == 1024
    assert norm["dit_linear_tail_bytes"] == 4096
    assert norm["compile_dit"] is False
    assert norm["resolved_recipe"]["dit"] == "pruned_20g_fl2va"


@pytest.mark.parametrize(
    ("platform_str", "total_gb", "avail_gb", "extra", "allow_overrides", "err_substr"),
    [
        ("linux", 64.0, 50.0, {}, False, "Windows ROCm"),
        ("win32", 32.0, 24.0, {}, False, "64 GiB-class"),
        ("win32", 64.0, 30.0, {}, False, "Insufficient available RAM"),
        ("win32", 64.0, 50.0, {"width": 1024, "height": 576}, False, "832x480"),
        ("win32", 64.0, 50.0, {"num_frames": 124}, False, "107"),
        ("win32", 64.0, 50.0, {"segments": 3}, False, "segments"),
        ("win32", 64.0, 50.0, {"vram_limit_gb": 12.0}, False, "vram_limit_gb=9.0"),
        ("win32", 64.0, 50.0, {"pin_memory": False}, False, "pin_memory=True"),
        ("win32", 64.0, 50.0, {"offload_mode": "pinned_async"}, True, "pinned_async"),
        ("win32", 64.0, 50.0, {"compile_dit": True}, True, "compile_dit=True"),
        ("win32", 64.0, 50.0, {"dit": "w4a8_fl2va"}, True, "pruned_20g_fl2va"),
        ("win32", 64.0, 50.0, {"enable_dope_ref": True}, False, "enable_dope_ref=True"),
    ],
)
def test_preflight_safety_rejections(monkeypatch, platform_str, total_gb, avail_gb, extra, allow_overrides, err_substr):
    monkeypatch.setattr(ava.sys, "platform", platform_str)
    monkeypatch.setattr(ava.psutil, "virtual_memory", lambda: _mock_vm(total_gb, avail_gb))
    chk = validate_request(_base_req(**extra), allow_overrides=allow_overrides, skip_gpu_guard=True)
    assert not chk["ok"], f"Expected rejection for {extra}"
    assert any(err_substr in e for e in chk["errors"]), chk["errors"]


def test_batch_scheduler_phase2_bucket_isolation(tmp_path):
    base_paths = {"dit": "models/dit/20g.safetensors", "turbo_lora": "models/loras/8s.safetensors"}
    j_std = BatchJobItem(
        job_id="std",
        req={
            "paths": base_paths, "turbo_lora_strength": 1.0, "offload_mode": "auto_vram",
            "compile_dit": False, "pin_memory": False, "dit_h2d_ring_mode": "none",
            "dit_linear_tail_copy": False, "num_frames": 107,
        },
        job_dir=tmp_path / "std",
        state=StageState(job_id="std"),
    )
    j_acc1 = BatchJobItem(
        job_id="acc1",
        req={
            "paths": base_paths, "turbo_lora_strength": 1.0, "offload_mode": "auto_vram",
            "compile_dit": False, "pin_memory": True, "dit_h2d_ring_mode": "two_tier_512m",
            "dit_linear_tail_copy": True, "dit_linear_tail_min_m": 1024, "dit_linear_tail_bytes": 4096,
            "num_frames": 107,
        },
        job_dir=tmp_path / "acc1",
        state=StageState(job_id="acc1"),
    )
    j_acc2 = BatchJobItem(
        job_id="acc2",
        req=dict(j_acc1.req),
        job_dir=tmp_path / "acc2",
        state=StageState(job_id="acc2"),
    )
    assert phase2_bucket_key(j_std) != phase2_bucket_key(j_acc1)
    assert phase2_bucket_key(j_acc1) == phase2_bucket_key(j_acc2)


def test_runtime_eligibility_checks(monkeypatch):
    import torch

    ok, reason, _ = ava.check_auto_vram_accel_runtime("cuda:0", platform_str="linux")
    assert (ok, reason) == (False, "unsupported_platform:linux")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    ok, reason, _ = ava.check_auto_vram_accel_runtime("cuda:0", platform_str="win32")
    assert (ok, reason) == (False, "not_rocm_hip")

    monkeypatch.setattr(torch.version, "hip", "7.16")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: types.SimpleNamespace(gcnArchName="gfx1100"))
    ok, reason, arch = ava.check_auto_vram_accel_runtime("cuda:0", platform_str="win32", ram_avail_gb=50.0)
    assert not ok and "gfx1100" in reason and arch == "gfx1100"

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: types.SimpleNamespace(gcnArchName="gfx1201:sramecc-:xnack-"))
    ok, reason, _ = ava.check_auto_vram_accel_runtime("cuda:0", platform_str="win32", ram_avail_gb=12.0)
    assert not ok and "low_runtime_ram" in reason

    ok, reason, arch = ava.check_auto_vram_accel_runtime("cuda:0", platform_str="win32", ram_avail_gb=48.0)
    assert ok and reason is None and arch == "gfx1201:sramecc-:xnack-"


def test_context_fallback_on_alloc_failure(monkeypatch):
    monkeypatch.setattr(ava, "check_auto_vram_accel_runtime", lambda *_a, **_kw: (True, None, "gfx1201"))

    def _boom_ring():
        raise RuntimeError("simulated hipHostMalloc OOM")

    def _boom_scratch(*_a, **_kw):
        raise RuntimeError("simulated scratch OOM")

    monkeypatch.setattr(ava, "TwoTierPinnedRing", _boom_ring)
    monkeypatch.setattr(ava, "TailD2DCopyScratch", _boom_scratch)
    with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", tail_copy=True) as ctx:
        assert ctx.stats["active"] is False
        assert ctx.stats["ring_active"] is False
        assert ctx.stats["tail_copy_active"] is False
        assert "pinned_ring_alloc_failed" in ctx.stats["fallback_reason"]


def test_context_mutex_thread_isolation_and_exception_restore(monkeypatch):
    import torch
    import torch.nn.functional as F

    orig_to = torch.Tensor.to
    orig_flin = F.linear

    fake_ring = MagicMock()
    fake_ring.large_hits = 0
    fake_ring.small_hits = 0
    fake_ring.hit_bytes = 0
    fake_ring.wait_s = 0.0
    fake_ring.event_record_calls = 0
    fake_ring.event_query_calls = 0
    fake_ring.event_sync_calls = 0
    fake_ring.transfer.side_effect = lambda t, _dev: t

    fake_scratch = MagicMock()
    monkeypatch.setattr(ava, "TwoTierPinnedRing", lambda **_kw: fake_ring)
    monkeypatch.setattr(ava, "TailD2DCopyScratch", lambda *_a, **_kw: fake_scratch)

    with pytest.raises(RuntimeError, match="forced boom"):
        with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", tail_copy=True, _skip_runtime_check=True) as ctx:
            # Non-reentrant mutex rejects concurrent nested entry
            with pytest.raises(RuntimeError, match="already active"):
                with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", _skip_runtime_check=True):
                    pass

            # Another thread is NOT affected by owner thread's active scope
            other_saw_orig = []
            def _worker():
                t = torch.zeros((4,), dtype=torch.float32)
                other_saw_orig.append(torch.Tensor.to(t, torch.float32).shape == (4,))
            th = threading.Thread(target=_worker)
            th.start()
            th.join()
            assert other_saw_orig == [True]
            fake_ring.transfer.assert_not_called()

            ctx.set_cfg_active(True)
            raise RuntimeError("forced boom")

    assert torch.Tensor.to is orig_to
    assert F.linear is orig_flin
    fake_ring.release.assert_called_once()
    fake_scratch.release.assert_called_once()

    # Mutex was released cleanly: next scope can enter normally
    with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", tail_copy=True, _skip_runtime_check=True) as ctx2:
        assert ctx2.stats["active"] is True
    assert torch.Tensor.to is orig_to
    assert F.linear is orig_flin


def test_context_quantized_shell_passthrough_and_inner_leaf_hit(monkeypatch):
    import torch

    orig_to = torch.Tensor.to
    inner_hits = []

    class _FakeRing:
        large_hits = 0
        small_hits = 0
        hit_bytes = 0
        wait_s = 0.0
        event_record_calls = 0
        event_query_calls = 0
        event_sync_calls = 0

        def __init__(self, **_kw):
            pass

        def transfer(self, t, _dev):
            inner_hits.append(tuple(t.shape))
            self.small_hits += 1
            self.hit_bytes += int(t.numel() * t.element_size())
            return t

        def release(self):
            pass

    monkeypatch.setattr(ava, "TwoTierPinnedRing", _FakeRing)
    # Pretend a non-plain Tensor subclass shell calls .to(cuda) on its inner plain leaf
    orig_subclass_call = [0]

    class _DummyQuantShell(torch.Tensor):
        pass

    inner_leaf = torch.zeros((16,), dtype=torch.float32)
    shell = inner_leaf.as_subclass(_DummyQuantShell)

    def _fake_orig_to(t_self, *args, **kwargs):
        if type(t_self) is _DummyQuantShell:
            orig_subclass_call[0] += 1
            # Simulate comfy_kitchen QuantizedTensor delegating to inner plain leaf Tensor.to(cuda:0)
            torch.Tensor.to(inner_leaf, *args, **kwargs)
            return t_self
        return orig_to(t_self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _fake_orig_to)
    with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", tail_copy=False, _skip_runtime_check=True) as ctx:
        ctx.set_cfg_active(True)
        # Forwarded inner leaf on a real CUDA device arg
        _ = shell.to(torch.device("cuda:0"))
        # Already-pinned tensor simulation
        t_contig = torch.zeros((8,), dtype=torch.float32)
        monkeypatch.setattr(t_contig, "is_pinned", lambda: True)
        _ = t_contig.to(torch.device("cuda:0"))
        # Non-contiguous fallback
        t_nc = torch.zeros((4, 4), dtype=torch.float32).t()
        _ = t_nc.to(torch.device("cuda:0"))
        # Dtype cast fallback
        t_cast = torch.zeros((8,), dtype=torch.float32)
        _ = t_cast.to(torch.device("cuda:0"), torch.bfloat16)

    assert orig_subclass_call[0] == 1
    assert inner_hits == [(16,)]
    assert ctx.stats["ring_small_hits"] == 1
    assert ctx.stats["already_pinned_forwarded"] == 1
    assert ctx.stats["ring_fallback_reasons"].get("non_contiguous") == 1
    assert ctx.stats["ring_fallback_reasons"].get("dtype_cast") == 1


def test_ring_slot_wraparound_and_sync_wait(monkeypatch):
    import torch

    sync_calls = []

    class _FakeEvent:
        def __init__(self):
            self.recorded = 0
            self.queried = 0

        def record(self, _stream):
            self.recorded += 1

        def query(self):
            self.queried += 1
            # Force first reuse to appear busy -> must call synchronize()
            return self.queried != 1

        def synchronize(self):
            sync_calls.append(1)

    class _FakeBuf:
        def __init__(self):
            self.data = torch.zeros((ava.RING_TOTAL_BYTES,), dtype=torch.uint8)

        def is_pinned(self):
            return True

        def __getitem__(self, sl):
            return self.data[sl]

    def _fake_empty(shape, dtype=None, device=None, pin_memory=False):
        if pin_memory:
            return _FakeBuf()
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    ring = ava.TwoTierPinnedRing()
    # Wrap 128-slot small ring (130 transfers) and 3-slot large ring (4 transfers)
    small_src = torch.ones((64,), dtype=torch.float32)
    for _ in range(130):
        out = ring.transfer(small_src, torch.device("cuda:0"))
        assert torch.equal(out, small_src)
    large_src = torch.ones((200_000,), dtype=torch.int16)  # 400 KiB > 256 KiB
    for _ in range(4):
        out = ring.transfer(large_src, torch.device("cuda:0"))
        assert torch.equal(out, large_src)

    assert ring.small_hits == 130
    assert ring.large_hits == 4
    assert ring.event_record_calls == 134
    assert ring.event_query_calls == 3  # slots 0,1 small + slot 0 large
    assert ring.event_sync_calls == 3
    assert len(sync_calls) == 3
    ring.release()
    assert ring._buf is None


def test_f_linear_keyword_args_same_and_other_thread(monkeypatch):
    import torch
    import torch.nn.functional as F

    orig_flin = F.linear
    fake_scratch = MagicMock()
    monkeypatch.setattr(ava, "TailD2DCopyScratch", lambda *_a, **_kw: fake_scratch)

    x = torch.randn((4, 8), dtype=torch.float32)
    w = torch.randn((6, 8), dtype=torch.float32)
    b = torch.randn((6,), dtype=torch.float32)
    ref = F.linear(input=x, weight=w, bias=b)

    with ava.AutoVramPhase2AccelContext(ring_mode="none", tail_copy=True, device="cuda:0", _skip_runtime_check=True) as ctx:
        ctx.set_cfg_active(True)
        # Owner thread keyword call while cfg active
        y_owner_on = F.linear(input=x, weight=w, bias=b)
        assert torch.equal(y_owner_on, ref)
        # Owner thread keyword call while cfg inactive
        ctx.set_cfg_active(False)
        y_owner_off = F.linear(input=x, weight=w, bias=b)
        assert torch.equal(y_owner_off, ref)
        # Other thread keyword call while cfg active
        ctx.set_cfg_active(True)
        other_res = []
        def _worker():
            other_res.append(F.linear(input=x, weight=w, bias=b))
        th = threading.Thread(target=_worker)
        th.start()
        th.join()
        assert len(other_res) == 1 and torch.equal(other_res[0], ref)
        fake_scratch.emit.assert_not_called()

    assert F.linear is orig_flin
    assert torch.equal(F.linear(input=x, weight=w, bias=b), ref)


def test_to_cross_device_and_unknown_kwargs_forwarded(monkeypatch):
    import torch

    orig_to = torch.Tensor.to
    seen_calls = []

    class _FakeRing:
        large_hits = 0
        small_hits = 0
        hit_bytes = 0
        wait_s = 0.0
        event_record_calls = 0
        event_query_calls = 0
        event_sync_calls = 0

        def __init__(self, device="cuda:0"):
            self._device = ava._canonical_cuda_device(device)

        def transfer(self, t, dev):
            seen_calls.append(("ring", str(dev)))
            self.small_hits += 1
            return t

        def release(self):
            pass

    def _spy_orig_to(t_self, *args, **kwargs):
        seen_calls.append(("orig", args, kwargs))
        if "bogus_kw" in kwargs:
            raise TypeError("unexpected keyword argument 'bogus_kw'")
        return t_self

    monkeypatch.setattr(ava, "TwoTierPinnedRing", _FakeRing)
    monkeypatch.setattr(torch.Tensor, "to", _spy_orig_to)

    t = torch.zeros((4,), dtype=torch.float32)
    with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", device="cuda:0", _skip_runtime_check=True) as ctx:
        ctx.set_cfg_active(True)
        # Same device via implicit "cuda" hits ring
        _ = t.to(torch.device("cuda"))
        # Cross device forwarded verbatim, never hits ring
        _ = t.to(torch.device("cuda:1"))
        # Unknown kwarg forwarded verbatim and preserves TypeError
        with pytest.raises(TypeError, match="bogus_kw"):
            _ = t.to(device=torch.device("cuda:0"), bogus_kw=True)
        # Unsupported positional arg type forwarded verbatim
        _ = t.to(torch.device("cuda:0"), True)

    assert ("ring", "cuda:0") in seen_calls
    assert not any(c[0] == "ring" and "cuda:1" in c[1] for c in seen_calls)
    assert ctx.stats["ring_small_hits"] == 1
    assert ctx.stats["ring_fallback_reasons"]["cross_device"] == 1
    assert ctx.stats["ring_fallback_reasons"]["unknown_kwargs"] == 1
    assert ctx.stats["ring_fallback_reasons"]["unsupported_args"] == 1
    assert torch.Tensor.to is _spy_orig_to or orig_to is not None


def test_ring_refuses_cross_device_transfer(monkeypatch):
    import torch

    class _FakeBuf:
        def __init__(self):
            self.data = torch.zeros((ava.RING_TOTAL_BYTES,), dtype=torch.uint8)

        def is_pinned(self):
            return True

        def __getitem__(self, sl):
            return self.data[sl]

    monkeypatch.setattr(torch, "empty", lambda shape, dtype=None, device=None, pin_memory=False: _FakeBuf() if pin_memory else torch.zeros(shape, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "Event", lambda: MagicMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ring = ava.TwoTierPinnedRing(device="cuda:0")
    with pytest.raises(ValueError, match="cross-device"):
        ring.transfer(torch.ones((4,), dtype=torch.float32), torch.device("cuda:1"))
    ring.release()


def test_tail_emit_cross_device_guarded_and_error_propagates(monkeypatch):
    import torch
    import torch.nn.functional as F

    orig_flin = F.linear
    dummy_in = torch.ones((4, 4), dtype=torch.float32)

    class _FakeCudaOut(torch.Tensor):
        _fake_dev: str = "cuda:0"

        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self):
            return torch.device(self._fake_dev)

    out_dev1 = torch.ones((1024, 4), dtype=torch.float32).as_subclass(_FakeCudaOut)
    out_dev1._fake_dev = "cuda:1"
    out_dev0 = torch.ones((1024, 4), dtype=torch.float32).as_subclass(_FakeCudaOut)
    out_dev0._fake_dev = "cuda:0"

    mode = {"out": out_dev1}

    def _fake_flin(*_a, **_kw):
        return mode["out"]

    fake_scratch = MagicMock()
    fake_scratch.emit.side_effect = RuntimeError("simulated tail copy gpu fault")
    monkeypatch.setattr(ava, "TailD2DCopyScratch", lambda *_a, **_kw: fake_scratch)
    monkeypatch.setattr(F, "linear", _fake_flin)

    # Cross-device output on cuda:1 is ignored
    with ava.AutoVramPhase2AccelContext(ring_mode="none", tail_copy=True, device="cuda:0", _skip_runtime_check=True) as ctx1:
        ctx1.set_cfg_active(True)
        _ = F.linear(dummy_in, dummy_in)
    assert ctx1.stats["tail_copy_hits"] == 0
    assert ctx1.stats["tail_copy_misses"] == 1
    fake_scratch.emit.assert_not_called()

    # Same-device output on cuda:0 triggers emit and MUST propagate emit error + restore hooks
    mode["out"] = out_dev0
    with pytest.raises(RuntimeError, match="simulated tail copy gpu fault"):
        with ava.AutoVramPhase2AccelContext(ring_mode="none", tail_copy=True, device="cuda:0", _skip_runtime_check=True) as ctx2:
            ctx2.set_cfg_active(True)
            _ = F.linear(dummy_in, dummy_in)
    assert ctx2.stats["tail_copy_errors"] == 1
    assert F.linear is _fake_flin
    fake_scratch.release.assert_called()
    monkeypatch.setattr(F, "linear", orig_flin)


def test_exit_cleanup_error_propagates_without_masking(monkeypatch):
    import torch
    import torch.nn.functional as F

    orig_to = torch.Tensor.to
    orig_flin = F.linear

    class _FaultyRing:
        large_hits = 1
        small_hits = 0
        hit_bytes = 16
        wait_s = 0.0
        event_record_calls = 1
        event_query_calls = 0
        event_sync_calls = 0

        def __init__(self, **_kw):
            pass

        def release(self):
            raise RuntimeError("async hip error on sync")

    fake_scratch = MagicMock()
    monkeypatch.setattr(ava, "TwoTierPinnedRing", _FaultyRing)
    monkeypatch.setattr(ava, "TailD2DCopyScratch", lambda *_a, **_kw: fake_scratch)

    # Normal exit: cleanup/sync error MUST propagate (not swallowed)
    with pytest.raises(RuntimeError, match="async hip error on sync"):
        with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", tail_copy=True, _skip_runtime_check=True) as ctx_norm:
            pass
    assert torch.Tensor.to is orig_to
    assert F.linear is orig_flin
    assert len(ctx_norm.stats["cleanup_errors"]) == 1
    assert "ring_release" in ctx_norm.stats["cleanup_errors"][0]
    fake_scratch.release.assert_called_once()

    # Body exception active: cleanup error MUST NOT mask the original exception
    with pytest.raises(ValueError, match="primary failure"):
        with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", tail_copy=True, _skip_runtime_check=True) as ctx_err:
            raise ValueError("primary failure")
    assert torch.Tensor.to is orig_to
    assert F.linear is orig_flin
    assert len(ctx_err.stats["cleanup_errors"]) == 1

    # Lock was properly released in both cases
    monkeypatch.setattr(ava, "TwoTierPinnedRing", lambda **_kw: MagicMock(large_hits=0, small_hits=0, hit_bytes=0, wait_s=0.0, event_record_calls=0, event_query_calls=0, event_sync_calls=0))
    with ava.AutoVramPhase2AccelContext(ring_mode="two_tier_512m", _skip_runtime_check=True) as ctx_next:
        assert ctx_next.stats["active"] is True
