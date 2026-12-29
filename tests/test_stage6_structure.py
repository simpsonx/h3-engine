"""Targeted Stage 6A structural regression tests.

Covers:
- Monkeypatch compatibility on ``_triton_inductor_available`` across both
  ``src.async_offload`` and ``src.compile_backend``.
- Cross-job compile cache reuse via ``block_compile_backend`` / ``_COMPILE_CACHE``.
- Post-split module dependency boundaries & legacy re-exports.
- CLI ``engine_worker.main()`` default request construction contract.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_triton_monkeypatch_works_on_both_async_offload_and_compile_backend(monkeypatch):
    import src.async_offload as ao
    import src.compile_backend as cb

    # Patch on async_offload -> honored by ao.resolve_compile_backend
    monkeypatch.setattr(ao, "_triton_inductor_available", lambda: (True, "ok"))
    assert ao.resolve_compile_backend("auto") == ("inductor", "inductor")
    assert ao.resolve_compile_backend("inductor") == ("inductor", "inductor")

    monkeypatch.setattr(ao, "_triton_inductor_available", lambda: (False, "custom ao reason"))
    name, fn = ao.resolve_compile_backend("auto")
    assert name == "h3_fx_opt" and callable(fn)
    with pytest.raises(RuntimeError, match="custom ao reason"):
        ao.resolve_compile_backend("inductor")

    # Restore ao binding; patch on compile_backend -> honored by BOTH cb and ao
    monkeypatch.undo()
    monkeypatch.setattr(cb, "_triton_inductor_available", lambda: (False, "custom cb reason"))
    assert ao.resolve_compile_backend("auto")[0] == "h3_fx_opt"
    with pytest.raises(RuntimeError, match="custom cb reason"):
        ao.resolve_compile_backend("inductor")
    with pytest.raises(RuntimeError, match="custom cb reason"):
        cb.resolve_compile_backend("inductor")


def test_block_compile_cache_reused_across_jobs_and_modes(monkeypatch):
    import src.async_offload as ao
    import src.compile_backend as cb

    assert ao._COMPILE_CACHE is cb._COMPILE_CACHE
    monkeypatch.setattr(cb, "_triton_inductor_available", lambda: (False, "no triton"))

    class _DummyBlock:
        pass

    try:
        name1, fn1, cnt1 = cb.block_compile_backend(_DummyBlock, "auto", True)
        name2, fn2, cnt2 = cb.block_compile_backend(_DummyBlock, "h3_fx_opt", True)
        assert name1 == "h3_fx_opt"
        assert name2 == "h3_fx_opt"
        assert fn1 is fn2
        assert cnt1 is cnt2

        cnt1[0] += 1
        _, _, cnt3 = cb.block_compile_backend(_DummyBlock, "auto", True)
        assert cnt3[0] == 1
    finally:
        cb._COMPILE_CACHE.pop((_DummyBlock, "h3_fx_opt", True), None)


def test_split_modules_preserve_reexports_and_leaf_boundaries():
    import src.async_offload as ao
    import src.compile_backend as cb
    import src.engine_worker as ew
    import src.model_loading as ml
    import src.stage_resources as sr

    # Legacy re-exports on engine_worker
    assert ew.release_stage is sr.release_stage
    assert ew.InsufficientRAMError is sr.InsufficientRAMError
    assert ew._memory_snapshot is sr.memory_snapshot
    assert ew._sever_module_graph is sr._sever_module_graph
    assert ew._PIPELINE_MODEL_ATTRS is sr._PIPELINE_MODEL_ATTRS
    assert ew._sample_driver_used_gb is sr.sample_driver_used_gb
    assert ew._count_dit_layer_states is sr.count_dit_layer_states
    assert ew._load_comfy_vae is ml.load_comfy_vae
    assert ew._load_w4a8_dit is ml.load_w4a8_dit
    assert ew._vram_cfg is ml.vram_config
    assert ew.compiled_varlen_sageattn_scope is cb.compiled_varlen_sageattn_scope
    assert ew._static_shape_compile_scope is cb.static_shape_compile_scope

    # Legacy re-exports on async_offload
    assert ao.VALID_COMPILE_MODES is cb.VALID_COMPILE_MODES
    assert ao.compiled_varlen_sageattn_scope is cb.compiled_varlen_sageattn_scope
    assert ao.h3_fx_memory_opt_backend is cb.h3_fx_memory_opt_backend
    assert ao._ensure_varlen_sageattn_op is cb._ensure_varlen_sageattn_op

    # Leaf modules do not import engine_worker or async_offload
    for mod_name in ("src.compile_backend", "src.model_loading", "src.stage_resources"):
        code = (
            f"import sys, {mod_name}; "
            "assert 'src.engine_worker' not in sys.modules; "
            "assert 'src.async_offload' not in sys.modules"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


def test_engine_worker_cli_defaults_and_forwarding(monkeypatch):
    import src.engine_worker as ew

    captured: dict[str, object] = {}

    def _fake_validate(req, *, allow_overrides=False, skip_gpu_guard=False, **kwargs):
        captured["req"] = dict(req)
        captured["allow_overrides"] = allow_overrides
        captured["skip_gpu_guard"] = skip_gpu_guard
        return {"ok": True, "normalized": {"preset": req["preset"], "prompt": req["prompt"]}}

    class _FakeWorker:
        def run_job_sync(self, norm):
            captured["ran"] = norm
            return {"status": "completed", "job_id": "cli_test"}

    monkeypatch.setattr(ew, "validate_request", _fake_validate)
    monkeypatch.setattr(ew, "H3EngineWorker", _FakeWorker)

    rc = ew.main(["--prompt", "hello world", "--skip-gpu-guard"])
    assert rc == 0
    assert captured["allow_overrides"] is True
    assert captured["skip_gpu_guard"] is True
    assert captured["req"] == {
        "preset": "prod_8step_v12_768p",
        "prompt": "hello world",
        "width": 832,
        "height": 480,
        "seed": 42,
        "segments": 1,
        "first_frame": None,
        "last_frame": None,
        "ref_image": None,
        "enable_dope_ref": None,
    }
    assert captured["ran"] == {"preset": "prod_8step_v12_768p", "prompt": "hello world"}
