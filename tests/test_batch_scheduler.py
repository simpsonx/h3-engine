"""Full-mock tests for BatchScheduler and H3EngineWorker batch orchestration."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.batch_scheduler as bs  # noqa: E402
import src.engine_worker as ew  # noqa: E402


def _make_req(
    *,
    preset: str = "fast_w4a8_4step",
    dit: str = "models/dit/w4a8.safetensors",
    te: str = "models/te/qwen3_32b.safetensors",
    proc: str = "proc/fl2va",
    vvae: str = "models/vae/fp16.safetensors",
    vvae_int8: str | None = "models/vae/int8.safetensors",
    avae: str = "models/vae/audio_fp32.safetensors",
    turbo: str | None = "models/loras/turbo_4s.safetensors",
    turbo_strength: float = 0.85,
    dope: bool = False,
    dope_path: str | None = None,
    dope_strength: float = 0.0,
    offload_mode: str = "pinned_async",
    compile_dit: bool = True,
    compile_mode: str = "auto",
    accelerator: Any = None,
    vae: str = "int8_convrot",
    width: int = 832,
    height: int = 480,
    num_frames: int = 124,
    segments: int = 1,
    refine_enabled: bool = False,
    first_frame: str | None = None,
    ref_image: str | None = None,
) -> dict[str, Any]:
    return {
        "preset": preset,
        "prompt": "mock prompt",
        "width": width,
        "height": height,
        "out_width": width * 2 if refine_enabled else width,
        "out_height": height * 2 if refine_enabled else height,
        "num_frames": num_frames,
        "segments": segments,
        "seed": 42,
        "vram_limit_gb": 12.0,
        "offload_mode": offload_mode,
        "offload_resident_gb": 2.5,
        "compile_dit": compile_dit,
        "compile_mode": compile_mode,
        "accelerator": accelerator if accelerator is not None else {"type": "none"},
        "vae": vae,
        "turbo_lora_strength": turbo_strength if turbo else 0.0,
        "enable_dope_ref": dope,
        "dope_ref_strength": dope_strength if dope else 0.0,
        "refine": (
            {
                "enabled": True,
                "steps": 3,
                "mid_width": 1248,
                "mid_height": 704,
                "final_width": 1664,
                "final_height": 960,
            }
            if refine_enabled
            else {"enabled": False}
        ),
        "first_frame": first_frame,
        "last_frame": None,
        "ref_image": ref_image,
        "paths": {
            "dit": dit,
            "text_encoder": te,
            "processor": proc,
            "video_vae": vvae,
            "video_vae_int8": vvae_int8,
            "audio_vae": avae,
            "turbo_lora": turbo,
            "dope_ref_lora": dope_path or ("models/loras/dope.safetensors" if dope else None),
        },
    }


class _MockBatchExecutor:
    """Pure in-memory mock implementing ``PhaseBatchExecutor`` with real disk artifacts."""

    def __init__(self, *, fail_map: dict[tuple[str, str], Exception] | None = None) -> None:
        self.fail_map = dict(fail_map or {})
        self.calls: dict[str, list[list[str]]] = {
            "phase0": [],
            "phase1": [],
            "phase2": [],
            "phase3a": [],
            "phase3b": [],
        }
        self.release_calls: list[str] = []

    def _maybe_fail(self, phase: bs.PhaseName, item: bs.BatchJobItem) -> bool:
        exc = self.fail_map.get((phase, item.job_id))
        if exc is None:
            return False
        if isinstance(exc, MemoryError):
            raise exc
        item.mark_failed(phase, f"{type(exc).__name__}: {exc}", {})
        return True

    def _run_phase0_encode_conditions_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        self.calls["phase0"].append([j.job_id for j in jobs])
        for item in jobs:
            if self._maybe_fail("phase0", item):
                continue
            item.cond_anchors_path.write_bytes(b"COND")
            item.state.status = "running"
            item.state.phase0_ok = True
            item.state.current_stage = "phase0_done"
            item.state.phase_metrics["phase0"] = {"skipped": False, "elapsed_s": 0.1}
            item.state.save_atomic(item.state_path)
        self.release_calls.append("phase0")
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase1_text_encode_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        self.calls["phase1"].append([j.job_id for j in jobs])
        for item in jobs:
            if self._maybe_fail("phase1", item):
                continue
            item.text_bundle_path.write_bytes(b"TEXT")
            item.state.status = "running"
            item.state.phase1_ok = True
            item.state.current_stage = "phase1_done"
            item.state.phase_metrics["phase1"] = {"elapsed_s": 0.2}
            item.state.save_atomic(item.state_path)
        self.release_calls.append("phase1")
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase2_dit_sample_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        self.calls["phase2"].append([j.job_id for j in jobs])
        for item in jobs:
            if self._maybe_fail("phase2", item):
                continue
            item.segments_dir.mkdir(parents=True, exist_ok=True)
            seg_files = []
            for s in range(item.segments):
                name = f"seg_{s:03d}.pt"
                (item.segments_dir / name).write_bytes(b"LATENT")
                seg_files.append(name)
            item.state.status = "running"
            item.state.phase2_ok = True
            item.state.current_stage = "phase2_done"
            item.state.phase_metrics["phase2"] = {
                "elapsed_s": 1.0,
                "steady_step_s": 0.5,
                "vram_driver_peak_gb": 11.2,
                "segment_files": seg_files,
            }
            item.state.save_atomic(item.state_path)
        self.release_calls.append("phase2")
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase3a_video_decode_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        self.calls["phase3a"].append([j.job_id for j in jobs])
        for item in jobs:
            if self._maybe_fail("phase3a", item):
                continue
            item.temp_video_path.write_bytes(b"VIDEO")
            item.state.status = "running"
            item.state.phase3a_ok = True
            item.state.current_stage = "phase3a_done"
            item.state.phase_metrics["phase3a"] = {
                "elapsed_s": 0.4,
                "vae_mode": item.req["vae"],
                "total_frames_written": item.req["num_frames"] * item.segments,
                "per_segment_trimmed_frames": {str(i): 0 for i in range(item.segments)},
            }
            item.state.save_atomic(item.state_path)
        self.release_calls.append("phase3a")
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase3b_audio_decode_and_mux_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        self.calls["phase3b"].append([j.job_id for j in jobs])
        for item in jobs:
            if self._maybe_fail("phase3b", item):
                continue
            item.output_path.write_bytes(b"MP4")
            item.temp_video_path.unlink(missing_ok=True)
            item.state.status = "running"
            item.state.phase3b_ok = True
            item.state.current_stage = "phase3b_done"
            item.state.phase_metrics["phase3b"] = {
                "elapsed_s": 0.3,
                "video_packets_copied": 124,
                "total_audio_samples": 32000,
            }
            item.state.save_atomic(item.state_path)
        self.release_calls.append("phase3b")
        return {"succeeded": len(jobs), "failed": 0}


def test_ten_heterogeneous_jobs_bucketing_te_reuse_and_refine_tail(tmp_path: Path):
    # Bucket W4A8 standard (contains refine placed out-of-order + varied shapes)
    reqs = [
        _make_req(width=832, height=480, num_frames=124, refine_enabled=True, vae="int8_convrot"),      # j0: refine (must go LAST in bucket)
        _make_req(width=1024, height=576, num_frames=124, vae="int8_convrot"),                          # j1: std larger shape
        _make_req(width=832, height=480, num_frames=90, first_frame="f.png", vae="int8_convrot"),       # j2: std smallest shape + cond
        _make_req(width=832, height=480, num_frames=124, vae="int8_convrot"),                           # j3: std mid shape
        _make_req(width=832, height=480, num_frames=243, vae="int8_convrot"),                           # j4: long tier (>124f)
        _make_req(dit="models/dit/20g.safetensors", offload_mode="auto_vram", compile_dit=False, vae="full_fp16"),  # j5: 20g auto
        _make_req(dit="models/dit/20g.safetensors", offload_mode="auto_vram", compile_dit=False, segments=3, vae="full_fp16"),  # j6: 20g 3-seg continuation
        _make_req(dope=True, ref_image="r.png", offload_mode="auto_vram", compile_dit=False, vae="full_fp16"),  # j7: doperef
        _make_req(turbo="models/loras/turbo_8s.safetensors", turbo_strength=1.0, vae="int8_convrot"),   # j8: turbo 8s
        _make_req(accelerator={"type": "liteca", "rank_video": 3}, vae="full_fp16"),                    # j9: liteca
    ]
    job_ids = [f"j{i}" for i in range(10)]
    mock = _MockBatchExecutor()
    scheduler = bs.BatchScheduler(mock, outputs_dir=tmp_path)
    items = scheduler.build_items(reqs, job_ids=job_ids, case_ids=[f"c{i}" for i in range(10)])
    summary = scheduler.run_batch(items)

    assert summary.total == 10
    assert summary.completed == 10
    assert summary.failed == 0

    # Phase 0: only j2 (first_frame) and j7 (ref_image)
    assert summary.phase_buckets["phase0"] == 1
    assert mock.calls["phase0"] == [["j2", "j7"]]

    # Phase 1: 32B TextEncoder loaded EXACTLY ONCE across all 10 heterogeneous jobs
    assert summary.phase_buckets["phase1"] == 1
    assert len(mock.calls["phase1"]) == 1
    assert set(mock.calls["phase1"][0]) == set(job_ids)

    # Phase 2: 6 buckets: [j2, j3, j1, j0], [j4], [j5, j6], [j7], [j8], [j9]
    assert summary.phase_buckets["phase2"] == 6
    assert mock.calls["phase2"] == [
        ["j2", "j3", "j1", "j0"],  # sorted by (refine, w, h, f); j0 (refine) strictly LAST
        ["j4"],                    # >124f separated from <=124f
        ["j5", "j6"],              # 20g + segments=3 continuation grouped together
        ["j7"],                    # doperef
        ["j8"],                    # turbo_8s
        ["j9"],                    # liteca
    ]

    # Phase 3A: 2 buckets (int8_convrot vs full_fp16)
    assert summary.phase_buckets["phase3a"] == 2
    assert mock.calls["phase3a"] == [
        ["j0", "j1", "j2", "j3", "j4", "j8"],
        ["j5", "j6", "j7", "j9"],
    ]

    # Phase 3B: 1 bucket for all 10 jobs
    assert summary.phase_buckets["phase3b"] == 1
    assert len(mock.calls["phase3b"]) == 1

    # 3-segment continuation job persisted all 3 segment files
    j6 = next(it for it in items if it.job_id == "j6")
    assert j6.has_all_segment_files() is True
    assert len(list(j6.segments_dir.iterdir())) == 3

    # release_stage fired per bucket across all phases
    assert len(mock.release_calls) == sum(summary.phase_buckets.values())


def test_single_job_failure_isolated_from_remaining_jobs(tmp_path: Path):
    reqs = [_make_req() for _ in range(3)]
    job_ids = ["ok_before", "boom_mid", "ok_after"]
    mock = _MockBatchExecutor(fail_map={("phase2", "boom_mid"): RuntimeError("synthetic boom")})
    scheduler = bs.BatchScheduler(mock, outputs_dir=tmp_path)
    items = scheduler.build_items(reqs, job_ids=job_ids)
    summary = scheduler.run_batch(items)

    assert summary.completed == 2
    assert summary.failed == 1
    by_id = {r["job_id"]: r for r in summary.results}
    assert by_id["ok_before"]["status"] == "completed"
    assert by_id["ok_after"]["status"] == "completed"
    assert by_id["boom_mid"]["status"] == "failed"
    assert by_id["boom_mid"]["failed_phase"] == "phase2"
    assert "synthetic boom" in by_id["boom_mid"]["error"]
    assert mock.calls["phase3a"] == [["ok_before", "ok_after"]]
    assert mock.calls["phase3b"] == [["ok_before", "ok_after"]]


def test_resume_skips_completed_phases_and_reconciles_missing_artifacts(tmp_path: Path):
    req = _make_req(first_frame="f.png")

    # 1) Fail in Phase 2 -> resume skips Phase 0 & 1
    m1 = _MockBatchExecutor(fail_map={("phase2", "r_p2"): RuntimeError("p2 fail")})
    sch1 = bs.BatchScheduler(m1, outputs_dir=tmp_path)
    s1 = sch1.run_batch(sch1.build_items([req], job_ids=["r_p2"]))
    assert s1.failed == 1

    m1_resume = _MockBatchExecutor()
    sch1_r = bs.BatchScheduler(m1_resume, outputs_dir=tmp_path)
    s1_r = sch1_r.run_batch(sch1_r.build_items([req], job_ids=["r_p2"], resume=True), resume=True)
    assert s1_r.completed == 1
    assert m1_resume.calls["phase0"] == []
    assert m1_resume.calls["phase1"] == []
    assert m1_resume.calls["phase2"] == [["r_p2"]]
    assert m1_resume.calls["phase3a"] == [["r_p2"]]
    assert m1_resume.calls["phase3b"] == [["r_p2"]]

    # 2) Fail in Phase 3A -> resume skips Phase 0, 1, 2
    m2 = _MockBatchExecutor(fail_map={("phase3a", "r_p3a"): RuntimeError("p3a fail")})
    sch2 = bs.BatchScheduler(m2, outputs_dir=tmp_path)
    assert sch2.run_batch(sch2.build_items([req], job_ids=["r_p3a"])).failed == 1

    m2_resume = _MockBatchExecutor()
    sch2_r = bs.BatchScheduler(m2_resume, outputs_dir=tmp_path)
    assert sch2_r.run_batch(sch2_r.build_items([req], job_ids=["r_p3a"], resume=True), resume=True).completed == 1
    assert m2_resume.calls["phase0"] == []
    assert m2_resume.calls["phase1"] == []
    assert m2_resume.calls["phase2"] == []
    assert m2_resume.calls["phase3a"] == [["r_p3a"]]
    assert m2_resume.calls["phase3b"] == [["r_p3a"]]

    # 3) Fail in Phase 3B -> resume skips Phase 0, 1, 2, 3A
    m3 = _MockBatchExecutor(fail_map={("phase3b", "r_p3b"): RuntimeError("p3b fail")})
    sch3 = bs.BatchScheduler(m3, outputs_dir=tmp_path)
    assert sch3.run_batch(sch3.build_items([req], job_ids=["r_p3b"])).failed == 1

    m3_resume = _MockBatchExecutor()
    sch3_r = bs.BatchScheduler(m3_resume, outputs_dir=tmp_path)
    assert sch3_r.run_batch(sch3_r.build_items([req], job_ids=["r_p3b"], resume=True), resume=True).completed == 1
    assert m3_resume.calls["phase0"] == []
    assert m3_resume.calls["phase1"] == []
    assert m3_resume.calls["phase2"] == []
    assert m3_resume.calls["phase3a"] == []
    assert m3_resume.calls["phase3b"] == [["r_p3b"]]

    # 4) Delete text_bundle.pt on a phase1_ok=True / phase2_ok=False job -> reconciles and re-runs Phase 1
    m4 = _MockBatchExecutor(fail_map={("phase2", "r_miss"): RuntimeError("p2 fail")})
    sch4 = bs.BatchScheduler(m4, outputs_dir=tmp_path)
    assert sch4.run_batch(sch4.build_items([req], job_ids=["r_miss"])).failed == 1
    (tmp_path / "r_miss" / "text_bundle.pt").unlink()

    m4_resume = _MockBatchExecutor()
    sch4_r = bs.BatchScheduler(m4_resume, outputs_dir=tmp_path)
    assert sch4_r.run_batch(sch4_r.build_items([req], job_ids=["r_miss"], resume=True), resume=True).completed == 1
    assert m4_resume.calls["phase0"] == []
    assert m4_resume.calls["phase1"] == [["r_miss"]]
    assert m4_resume.calls["phase2"] == [["r_miss"]]


def test_cleanup_intermediates_keeps_output_and_segments_base(tmp_path: Path):
    req = _make_req(first_frame="f.png")
    mock = _MockBatchExecutor()
    scheduler = bs.BatchScheduler(mock, outputs_dir=tmp_path, cleanup_intermediates=True)
    items = scheduler.build_items([req], job_ids=["clean_job"])
    (items[0].segments_base_dir).mkdir(parents=True, exist_ok=True)
    (items[0].segments_base_dir / "base.pt").write_bytes(b"BASE")

    summary = scheduler.run_batch(items)
    assert summary.completed == 1
    item = items[0]
    assert item.output_path.is_file()
    assert not item.cond_anchors_path.exists()
    assert not item.text_bundle_path.exists()
    assert not item.segments_dir.exists()
    assert (item.segments_base_dir / "base.pt").is_file()


def test_worker_phase2_bucket_poison_aborts_only_current_bucket(tmp_path: Path, monkeypatch):
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    release_stages: list[str] = []

    def _fake_release(handles, objs, min_free_ram_gb=None, stage_name=""):
        release_stages.append(stage_name)
        handles.clear()
        objs.clear()
        return {"free_ram_gb": 24.0, "stage_name": stage_name}

    monkeypatch.setattr(ew, "release_stage", _fake_release)
    monkeypatch.setattr(ew.env_guard, "attention_scope", lambda _mode: contextlib.nullcontext())

    def _fake_load(jobs, *, stage_ctx):
        fake_pipe = SimpleNamespace(units=[])
        stage_ctx["objs"].append(fake_pipe)
        return fake_pipe, None, {}, False, True, 2.5, 0.1

    ran_single: list[str] = []

    def _fake_single(*, item, **kwargs):
        ran_single.append(item.job_id)
        if item.job_id == "a2":
            raise ew._BucketPoisonError("poisoned cuda state")
        return {"elapsed_s": 0.5, "steady_step_s": 0.2, "vram_driver_peak_gb": 10.0, "segment_files": ["seg_000.pt"]}

    monkeypatch.setattr(worker, "_load_phase2_bucket_models", _fake_load)
    monkeypatch.setattr(worker, "_run_phase2_single_job", _fake_single)

    req_a = _make_req(dit="models/dit/a.safetensors")
    req_b = _make_req(dit="models/dit/b.safetensors")
    items = worker.scheduler.build_items([req_a, req_a, req_a, req_b], job_ids=["a1", "a2", "a3", "b1"])

    res_a = worker._run_phase2_dit_sample_batch(items[:3])
    res_b = worker._run_phase2_dit_sample_batch(items[3:])

    assert res_a["bucket_poisoned"] is True
    assert res_a["succeeded"] == 1
    assert res_a["failed"] == 2
    assert items[0].state.phase2_ok is True
    assert items[1].state.status == "failed"
    assert "poisoned cuda state" in (items[1].state.error or "")
    assert items[2].state.status == "failed"
    assert "Bucket aborted" in (items[2].state.error or "")

    assert res_b["bucket_poisoned"] is False
    assert res_b["succeeded"] == 1
    assert items[3].state.phase2_ok is True
    assert ran_single == ["a1", "a2", "b1"]
    assert release_stages == ["phase2_dit_sample", "phase2_dit_sample"]


def test_worker_insufficient_ram_syncs_both_state_and_status_files(tmp_path: Path, monkeypatch):
    """Trigger InsufficientRAMError from real H3EngineWorker._stage() -> release_stage()."""
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    monkeypatch.setattr(ew.env_guard, "attention_scope", lambda _mode: contextlib.nullcontext())

    def _oom_release(handles, objs, min_free_ram_gb=None, stage_name=""):
        handles.clear()
        objs.clear()
        if stage_name == "phase1_text_encode":
            assert min_free_ram_gb == ew.H3EngineWorker.PHASE1_MIN_FREE_RAM_GB
            raise ew.InsufficientRAMError("free RAM 6GB < 18GB")
        return {"free_ram_gb": 22.0, "stage_name": stage_name}

    monkeypatch.setattr(ew, "release_stage", _oom_release)
    monkeypatch.setitem(sys.modules, "diffsynth", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "diffsynth.core",
        SimpleNamespace(ModelConfig=lambda **kwargs: kwargs),
    )

    class _FakePipe:
        def __init__(self, **kwargs):
            self.dit = None
            self.text_encoder = None
            self.video_vae = None
            self.audio_vae = None

        @classmethod
        def from_pretrained(cls, **kwargs):
            return cls(**kwargs)

    monkeypatch.setitem(
        sys.modules,
        "diffsynth.pipelines.minimax_h3_audio_video",
        SimpleNamespace(
            MiniMaxH3Pipeline=_FakePipe,
            MiniMaxH3Unit_PromptEmbedder=lambda: object(),
        ),
    )
    monkeypatch.setattr(worker, "_run_phase1_single_job", lambda item, *a, **kw: {"elapsed_s": 0.1})

    with pytest.raises(ew.InsufficientRAMError, match="free RAM 6GB"):
        worker.run_batch_sync([_make_req(), _make_req()], job_ids=["ram_boom", "ram_peer"])

    for jid in ("ram_boom", "ram_peer"):
        stage_state = json.loads((tmp_path / jid / "stage_state.json").read_text(encoding="utf-8"))
        status = json.loads((tmp_path / jid / "status.json").read_text(encoding="utf-8"))
        assert stage_state["status"] == "failed"
        assert status["status"] == "failed"
        assert stage_state["failed_phase"] == "phase1"
        assert status["failed_phase"] == "phase1"
        assert "InsufficientRAMError" in stage_state["error"]
        assert "InsufficientRAMError" in status["error"]


def test_worker_enqueue_delegates_to_enqueue_batch(tmp_path: Path, monkeypatch):
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    captured: list[list[dict[str, Any]]] = []

    def _fake_enqueue_batch(reqs):
        captured.append(list(reqs))
        return ["delegated_job_id"]

    monkeypatch.setattr(worker, "enqueue_batch", _fake_enqueue_batch)
    req = _make_req()
    jid = worker.enqueue(req)
    assert jid == "delegated_job_id"
    assert captured == [[req]]


def test_worker_release_stage_and_fault_isolation_across_all_five_phases(tmp_path: Path, monkeypatch):
    """End-to-end BatchScheduler + real H3EngineWorker._run_phase*_batch with strict assertions:
    - Each phase loads its model ONCE per bucket (verified via loader call counts).
    - Every phase succeeds cleanly (no swallowed AttributeError/Exception inside try/except).
    - Single-job exception in real _run_phase2_dit_sample_batch isolates only that job.
    - release_stage receives non-empty objs and exact spec min_free_ram_gb thresholds.
    """
    worker = ew.H3EngineWorker(outputs_dir=tmp_path)
    release_calls: list[tuple[str, float | None, int]] = []
    loader_counts = {"phase0_vae": 0, "phase1_te": 0, "phase2_dit": 0, "phase3a_vae": 0, "phase3b_vae": 0}

    def _fake_release(handles, objs, min_free_ram_gb=None, stage_name=""):
        release_calls.append((stage_name, min_free_ram_gb, len(objs)))
        handles.clear()
        objs.clear()
        return {"free_ram_gb": 22.0, "stage_name": stage_name}

    monkeypatch.setattr(ew, "release_stage", _fake_release)
    monkeypatch.setattr(ew.env_guard, "attention_scope", lambda _mode: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "diffsynth", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "diffsynth.core",
        SimpleNamespace(ModelConfig=lambda **kwargs: kwargs),
    )

    class _FakePipe:
        def __init__(self, **kwargs):
            self.dit = None
            self.text_encoder = None
            self.video_vae = None
            self.audio_vae = None
            self.units = []
            self.loaded_devices: list[list[str]] = []

        @classmethod
        def from_pretrained(cls, **kwargs):
            loader_counts["phase1_te"] += 1
            return cls(**kwargs)

        def check_vram_management_state(self):
            return True

        def load_models_to_device(self, names):
            self.loaded_devices.append(list(names))

    monkeypatch.setitem(
        sys.modules,
        "diffsynth.pipelines.minimax_h3_audio_video",
        SimpleNamespace(
            MiniMaxH3Pipeline=_FakePipe,
            MiniMaxH3Unit_PromptEmbedder=lambda: object(),
        ),
    )

    def _fake_load_vae(kind, *args, **kwargs):
        if kind == "audio":
            loader_counts["phase3b_vae"] += 1
        elif kwargs.get("quantize_int8", False) or loader_counts["phase1_te"] > 0:
            loader_counts["phase3a_vae"] += 1
        else:
            loader_counts["phase0_vae"] += 1
        return object()

    def _fake_load_p2(jobs, *, stage_ctx):
        loader_counts["phase2_dit"] += 1
        pipe = _FakePipe()
        stage_ctx["objs"].append(pipe)
        return pipe, None, {}, False, True, 2.5, 0.05

    def _fake_p0(item, *a, **kw):
        item.cond_anchors_path.write_bytes(b"COND")
        return {"skipped": False, "elapsed_s": 0.1}

    def _fake_p1(item, *a, **kw):
        item.text_bundle_path.write_bytes(b"TEXT")
        return {"elapsed_s": 0.1}

    def _fake_p2(*, item, **kw):
        if item.job_id == "j_bad":
            raise RuntimeError("isolated phase2 boom")
        item.segments_dir.mkdir(parents=True, exist_ok=True)
        (item.segments_dir / "seg_000.pt").write_bytes(b"LAT")
        return {
            "elapsed_s": 0.2,
            "steady_step_s": 0.1,
            "vram_driver_peak_gb": 9.0,
            "segment_files": ["seg_000.pt"],
        }

    def _fake_p3a(item, *a, **kw):
        item.temp_video_path.write_bytes(b"VID")
        return {
            "elapsed_s": 0.1,
            "vae_mode": item.req["vae"],
            "total_frames_written": 124,
            "per_segment_trimmed_frames": {"0": 0},
        }

    def _fake_p3b(item, *a, **kw):
        item.output_path.write_bytes(b"MP4")
        item.temp_video_path.unlink(missing_ok=True)
        return {"elapsed_s": 0.1, "video_packets_copied": 124, "total_audio_samples": 32000}

    monkeypatch.setattr(ew, "_load_comfy_vae", _fake_load_vae)
    monkeypatch.setattr(worker, "_load_phase2_bucket_models", _fake_load_p2)
    monkeypatch.setattr(worker, "_run_phase0_single_job", _fake_p0)
    monkeypatch.setattr(worker, "_run_phase1_single_job", _fake_p1)
    monkeypatch.setattr(worker, "_run_phase2_single_job", _fake_p2)
    monkeypatch.setattr(worker, "_run_phase3a_single_job", _fake_p3a)
    monkeypatch.setattr(worker, "_run_phase3b_single_job", _fake_p3b)

    reqs = [
        _make_req(first_frame="c1.png"),
        _make_req(first_frame="c2.png"),
        _make_req(first_frame="c3.png"),
    ]
    summary = worker.run_batch_sync(reqs, job_ids=["j_ok1", "j_bad", "j_ok2"])

    assert summary.total == 3
    assert summary.completed == 2
    assert summary.failed == 1

    # Every model loader ran ONCE per bucket across the 3 jobs
    assert loader_counts == {
        "phase0_vae": 1,
        "phase1_te": 1,
        "phase2_dit": 1,
        "phase3a_vae": 1,
        "phase3b_vae": 1,
    }

    # Exact release_stage order, min_free_ram_gb redlines, and non-empty objs
    assert [(name, ram) for name, ram, _ in release_calls] == [
        ("phase0_cond_encode", ew.H3EngineWorker.PHASE1_MIN_FREE_RAM_GB),
        ("phase1_text_encode", ew.H3EngineWorker.PHASE1_MIN_FREE_RAM_GB),
        ("phase2_dit_sample", ew.H3EngineWorker.PHASE2_MIN_FREE_RAM_GB),
        ("phase3a_video_decode", ew.H3EngineWorker.PHASE2_MIN_FREE_RAM_GB),
        ("phase3b_audio_decode_mux", None),
    ]
    assert all(obj_count >= 1 for _, _, obj_count in release_calls)

    # Verify both stage_state.json and status.json for succeeded and failed jobs
    for ok_id in ("j_ok1", "j_ok2"):
        st = json.loads((tmp_path / ok_id / "stage_state.json").read_text(encoding="utf-8"))
        status = json.loads((tmp_path / ok_id / "status.json").read_text(encoding="utf-8"))
        assert st["phase0_ok"] and st["phase1_ok"] and st["phase2_ok"] and st["phase3a_ok"] and st["phase3b_ok"]
        assert st["status"] == "completed"
        assert status["status"] == "completed"
        assert (tmp_path / ok_id / "output.mp4").is_file()

    bad_st = json.loads((tmp_path / "j_bad" / "stage_state.json").read_text(encoding="utf-8"))
    bad_status = json.loads((tmp_path / "j_bad" / "status.json").read_text(encoding="utf-8"))
    assert bad_st["status"] == "failed"
    assert bad_st["failed_phase"] == "phase2"
    assert "isolated phase2 boom" in bad_st["error"]
    assert bad_status["status"] == "failed"
    assert bad_status["failed_phase"] == "phase2"


def test_bucket_effective_resident_gb_drops_when_refine_present(tmp_path: Path):
    scheduler = bs.BatchScheduler(_MockBatchExecutor(), outputs_dir=tmp_path)
    items_std = scheduler.build_items([_make_req(num_frames=124)], job_ids=["s1"])
    items_with_refine = scheduler.build_items(
        [_make_req(num_frames=124), _make_req(num_frames=124, refine_enabled=True)],
        job_ids=["s2", "s3"],
    )
    res_std = ew.compute_bucket_effective_resident_gb(items_std)
    res_ref = ew.compute_bucket_effective_resident_gb(items_with_refine)
    assert res_std == 2.5
    assert res_ref == 0.5

