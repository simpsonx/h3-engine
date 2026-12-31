"""Batch-by-Phase scheduler and per-job checkpoint contracts for MiniMax H3.

Implements a strict Model-Resident Serial Queue (B=1) across 5 mutually-exclusive phases:
- Phase 0: VideoVAE condition image encoding (only for jobs with first/last/ref images)
- Phase 1: Disk-streamed 32B TextEncoder (shared across the entire batch)
- Phase 2: DiT sampling (bucketed by model/LoRA/offload/compile/accelerator/frame_tier,
  sorted within each bucket by (refine_enabled, width, height, num_frames) so refine runs last)
- Phase 3A: VideoVAE decode (bucketed by video_vae mode/path)
- Phase 3B: AudioVAE decode + zero-reencode MP4 muxing

This module intentionally does NOT import ``torch`` so it stays lightweight and testable.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence

JobStatus = Literal["queued", "running", "completed", "failed", "skipped"]
PhaseName = Literal["phase0", "phase1", "phase2", "phase3a", "phase3b"]
FrameTier = Literal["standard", "long"]


@dataclass
class StageState:
    """Per-job atomic persistent checkpoint (``outputs/<job_id>/stage_state.json``).

    Hard constraint: JSON primitives only. Never store ``torch.Tensor``, ``PIL.Image``,
    or ``Exception`` objects.
    """

    job_id: str
    status: JobStatus = "queued"
    current_stage: str = "queued"

    phase0_ok: bool = False
    phase1_ok: bool = False
    phase2_ok: bool = False
    phase3a_ok: bool = False
    phase3b_ok: bool = False

    error: str | None = None
    failed_phase: PhaseName | None = None

    phase_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    telemetry: dict[str, float] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageState:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def save_atomic(self, path: Path) -> Path:
        self.updated_at = time.time()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path) -> StageState | None:
        if not path.is_file():
            return None
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass
class BatchJobItem:
    """Minimal schedulable unit (strictly zero Tensor / PIL / model references)."""

    job_id: str
    req: dict[str, Any]
    job_dir: Path
    state: StageState
    case_id: str | None = None
    cleanup_intermediates: bool = False

    @property
    def state_path(self) -> Path:
        return self.job_dir / "stage_state.json"

    @property
    def cond_anchors_path(self) -> Path:
        return self.job_dir / "cond_anchors.pt"

    @property
    def text_bundle_path(self) -> Path:
        return self.job_dir / "text_bundle.pt"

    @property
    def segments_dir(self) -> Path:
        return self.job_dir / "segments"

    @property
    def segments_base_dir(self) -> Path:
        return self.job_dir / "segments_base"

    @property
    def temp_video_path(self) -> Path:
        return self.job_dir / "temp_video.mp4"

    @property
    def output_path(self) -> Path:
        return self.job_dir / "output.mp4"

    @property
    def segments(self) -> int:
        return int(self.req.get("segments", 1))

    @property
    def has_condition_images(self) -> bool:
        return bool(
            self.req.get("first_frame")
            or self.req.get("last_frame")
            or self.req.get("ref_image")
        )

    @property
    def refine_enabled(self) -> bool:
        plan = self.req.get("refine")
        return bool(isinstance(plan, dict) and plan.get("enabled"))

    @property
    def frame_tier(self) -> FrameTier:
        return "long" if int(self.req.get("num_frames", 124)) > 124 else "standard"

    @property
    def is_failed(self) -> bool:
        return self.state.status == "failed"

    @property
    def is_completed(self) -> bool:
        return self.state.status == "completed" and self.state.phase3b_ok

    def has_all_segment_files(self) -> bool:
        """Black-box check for persisted Phase 2 segment files."""
        if not self.segments_dir.is_dir():
            return False
        recorded = self.state.phase_metrics.get("phase2", {}).get("segment_files")
        if isinstance(recorded, list) and recorded:
            return all((self.segments_dir / name).is_file() for name in recorded)
        files = [
            p
            for p in self.segments_dir.iterdir()
            if p.is_file() and not p.name.endswith(".tmp")
        ]
        return len(files) >= self.segments

    def get_per_segment_trimmed_frames(self) -> dict[int, int]:
        """Reconstruct ``dict[int, int]`` from Phase 3A persisted metrics for Phase 3B sync."""
        raw = self.state.phase_metrics.get("phase3a", {}).get(
            "per_segment_trimmed_frames", {}
        )
        return {int(k): int(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def reconcile_checkpoints(self, *, clear_failed: bool = False) -> None:
        """Verify on-disk artifacts against ``StageState`` flags before resuming."""
        if clear_failed and self.state.status == "failed":
            self.state.status = "queued"
            self.state.error = None
            self.state.failed_phase = None

        if self.state.phase3b_ok and self.output_path.is_file():
            self.state.status = "completed"
            return

        if self.state.status == "completed":
            self.state.status = "queued"
        self.state.phase3b_ok = False
        if self.state.phase3a_ok and not (
            self.temp_video_path.is_file() and self.has_all_segment_files()
        ):
            self.state.phase3a_ok = False
        if self.state.phase2_ok and not self.has_all_segment_files():
            self.state.phase2_ok = False
            self.state.phase3a_ok = False
        if (
            (not self.state.phase2_ok)
            and self.state.phase1_ok
            and not self.text_bundle_path.is_file()
        ):
            self.state.phase1_ok = False
        if (
            (not self.state.phase1_ok or not self.state.phase2_ok)
            and self.state.phase0_ok
            and self.has_condition_images
            and not self.cond_anchors_path.is_file()
        ):
            self.state.phase0_ok = False

    def needs_phase(self, phase: PhaseName) -> bool:
        if self.is_failed or self.is_completed:
            return False
        prereq = {
            "phase0": True,
            "phase1": self.state.phase0_ok,
            "phase2": self.state.phase0_ok and self.state.phase1_ok,
            "phase3a": self.state.phase2_ok,
            "phase3b": self.state.phase3a_ok,
        }[phase]
        return prereq and not bool(getattr(self.state, f"{phase}_ok"))

    def mark_failed(
        self, phase: PhaseName, error: str, telemetry: dict[str, float]
    ) -> None:
        self.state.status = "failed"
        self.state.current_stage = "error"
        self.state.failed_phase = phase
        self.state.error = error
        self.state.telemetry = telemetry
        self.state.save_atomic(self.state_path)

    def cleanup_intermediate_files(self) -> None:
        """Remove intermediate artifacts after Phase 3B succeeds (keeps ``segments_base``)."""
        if not (
            self.cleanup_intermediates
            and self.state.phase3b_ok
            and self.output_path.is_file()
        ):
            return
        for p in (self.cond_anchors_path, self.text_bundle_path):
            if p.is_file():
                p.unlink(missing_ok=True)
        if self.segments_dir.is_dir():
            shutil.rmtree(self.segments_dir, ignore_errors=True)


class PhaseBatchExecutor(Protocol):
    """Worker batch execution protocol (implemented by ``H3EngineWorker`` or unit-test mocks)."""

    def _run_phase0_encode_conditions_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]: ...
    def _run_phase1_text_encode_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]: ...
    def _run_phase2_dit_sample_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]: ...
    def _run_phase3a_video_decode_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]: ...
    def _run_phase3b_audio_decode_and_mux_batch(
        self, jobs: list[BatchJobItem]
    ) -> dict[str, Any]: ...


@dataclass
class BatchRunSummary:
    batch_id: str
    total: int
    completed: int
    failed: int
    skipped: int
    elapsed_s: float
    phase_buckets: dict[PhaseName, int]
    results: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Pure deterministic bucketing & sorting keys
# ---------------------------------------------------------------------------


def canonical_accelerator_key(acc: Any) -> tuple[tuple[str, Any], ...]:
    """Normalize ``accelerator`` (None / str / dict) into a hashable canonical tuple."""
    if acc is None or acc == "none":
        return (("type", "none"),)
    if isinstance(acc, str):
        return (("type", acc),)
    if isinstance(acc, dict):
        return tuple(sorted((str(k), v) for k, v in acc.items()))
    return (("value", str(acc)),)


def select_phase3a_video_vae(req: dict[str, Any]) -> tuple[str, bool, str]:
    """Single source of truth for Phase 3A Video VAE routing (property-based, no preset names)."""
    vae_mode = str(req.get("vae", "full_fp16"))
    if vae_mode == "int8_convrot":
        int8_path = req.get("paths", {}).get("video_vae_int8")
        if not int8_path:
            raise ValueError(
                "Request specifies vae='int8_convrot' but paths.video_vae_int8 is missing."
            )
        return str(int8_path), True, "int8_convrot"
    return str(req["paths"]["video_vae"]), False, "full_fp16"


def phase0_bucket_key(item: BatchJobItem) -> str:
    return str(item.req.get("paths", {}).get("video_vae") or "")


def phase1_bucket_key(item: BatchJobItem) -> tuple[str, str]:
    paths = item.req.get("paths", {})
    return (str(paths.get("text_encoder") or ""), str(paths.get("processor") or ""))


def phase2_bucket_key(item: BatchJobItem) -> tuple[Any, ...]:
    req = item.req
    paths = req.get("paths", {})
    turbo_path = str(paths.get("turbo_lora") or "")
    turbo_strength = (
        round(float(req.get("turbo_lora_strength", 1.0)), 6) if turbo_path else 0.0
    )
    enable_dope = bool(req.get("enable_dope_ref", False))
    dope_path = str(paths.get("dope_ref_lora") or "") if enable_dope else ""
    dope_strength = (
        round(float(req.get("dope_ref_strength", 1.0)), 6) if enable_dope else 0.0
    )
    offload_mode = str(req.get("offload_mode", "auto_vram"))
    effective_compile = (
        bool(req.get("compile_dit", False))
        and (not enable_dope)
        and (offload_mode == "pinned_async")
    )
    compile_mode = str(req.get("compile_mode", "auto")) if effective_compile else ""
    auto_pin_lora = (offload_mode == "auto_vram") and bool(req.get("pin_memory", False))
    ring_mode = str(req.get("dit_h2d_ring_mode", "none")) if offload_mode == "auto_vram" else "none"
    tail_copy = bool(req.get("dit_linear_tail_copy", False)) if offload_mode == "auto_vram" else False
    tail_min_m = int(req.get("dit_linear_tail_min_m", 1024)) if tail_copy else 0
    tail_bytes = int(req.get("dit_linear_tail_bytes", 4096)) if tail_copy else 0
    return (
        str(paths.get("dit") or ""),
        turbo_path,
        turbo_strength,
        enable_dope,
        dope_path,
        dope_strength,
        offload_mode,
        effective_compile,
        compile_mode,
        auto_pin_lora,
        ring_mode,
        tail_copy,
        tail_min_m,
        tail_bytes,
        canonical_accelerator_key(req.get("accelerator")),
        item.frame_tier,
    )


def phase2_sort_key(item: BatchJobItem) -> tuple[int, int, int, int]:
    """Within-bucket Phase 2 ordering: group same shapes together and place refine jobs last."""
    req = item.req
    return (
        1 if item.refine_enabled else 0,
        int(req.get("width", 832)),
        int(req.get("height", 480)),
        int(req.get("num_frames", 124)),
    )


def phase3a_bucket_key(item: BatchJobItem) -> tuple[str, str, bool]:
    vae_path, use_int8, vae_mode = select_phase3a_video_vae(item.req)
    return (vae_mode, vae_path, use_int8)


def phase3b_bucket_key(item: BatchJobItem) -> str:
    return str(item.req.get("paths", {}).get("audio_vae") or "")


def _group_by_key(
    items: Sequence[BatchJobItem],
    key_fn: Callable[[BatchJobItem], Any],
) -> list[list[BatchJobItem]]:
    buckets: OrderedDict[Any, list[BatchJobItem]] = OrderedDict()
    for item in items:
        key = key_fn(item)
        buckets.setdefault(key, []).append(item)
    return list(buckets.values())


def build_job_result_payload(item: BatchJobItem) -> dict[str, Any]:
    """Build a result payload compatible with ``H3EngineWorker.run_job_sync()``."""
    req = item.req
    pm = item.state.phase_metrics
    p0 = pm.get("phase0", {})
    p1 = pm.get("phase1", {})
    p2 = pm.get("phase2", {})
    p3a = pm.get("phase3a", {})
    p3b = pm.get("phase3b", {})

    total_elapsed = round(
        sum(float(pm.get(k, {}).get("elapsed_s", 0.0)) for k in ("phase0", "phase1", "phase2", "phase3a", "phase3b")),
        2,
    )
    payload: dict[str, Any] = {
        "job_id": item.job_id,
        "case_id": item.case_id,
        "status": item.state.status,
        "stage": item.state.current_stage,
        "preset": req.get("preset"),
        "vram_limit_gb": req.get("vram_limit_gb"),
        "output_path": str(item.output_path) if item.state.phase3b_ok else None,
        "segments_dir": str(item.segments_dir),
        "elapsed_s": total_elapsed,
        "lora_stats": p2.get("lora_stats", {}),
        "dope_ref_stats": p2.get("dope_ref_stats", {}),
        "w4a8_stats": p2.get("w4a8_stats", {}),
        "offload_stats": p2.get("offload_stats", {"mode": req.get("offload_mode", "auto_vram")}),
        "compile_stats": p2.get("compile_stats", {"compile_dit": False}),
        "refine_stats": p2.get("refine_stats", {}),
        "out_width": req.get("out_width", req.get("width")),
        "out_height": req.get("out_height", req.get("height")),
        "dit_layer_states": p2.get("dit_layer_states", {}),
        "phase0_skipped": bool(p0.get("skipped", True)),
        "phase0_elapsed_s": float(p0.get("elapsed_s", 0.0)),
        "phase0_post_free_ram_gb": p0.get("post_free_ram_gb"),
        "phase1_elapsed_s": float(p1.get("elapsed_s", 0.0)),
        "phase1_post_free_ram_gb": p1.get("post_free_ram_gb"),
        "phase2_elapsed_s": float(p2.get("elapsed_s", 0.0)),
        "phase2_step_times_s": list(p2.get("step_times_s", [])),
        "phase2_steady_step_s": float(p2.get("steady_step_s", 0.0)),
        "phase2_vram_driver_peak_gb": float(p2.get("vram_driver_peak_gb", 0.0)),
        "phase2_post_free_ram_gb": p2.get("post_free_ram_gb"),
        "phase3a_elapsed_s": float(p3a.get("elapsed_s", 0.0)),
        "phase3a_vae_mode": p3a.get("vae_mode", req.get("vae", "full_fp16")),
        "phase3a_frames": int(p3a.get("total_frames_written", 0)),
        "phase3a_freeze_trimmed_frames": int(p3a.get("total_freeze_trimmed_frames", 0)),
        "phase3a_freeze_trim_reports": list(p3a.get("freeze_trim_reports", [])),
        "phase3a_post_free_ram_gb": p3a.get("post_free_ram_gb"),
        "phase3b_elapsed_s": float(p3b.get("elapsed_s", 0.0)),
        "phase3b_video_packets": int(p3b.get("video_packets_copied", 0)),
        "phase3b_audio_samples": int(p3b.get("total_audio_samples", 0)),
        "telemetry": dict(item.state.telemetry),
        "error": item.state.error,
        "failed_phase": item.state.failed_phase,
    }
    return payload


class BatchScheduler:
    """Strict 5-phase bucketed batch scheduler (Model-Resident Serial Queue, B=1)."""

    def __init__(
        self,
        executor: PhaseBatchExecutor,
        *,
        outputs_dir: str | Path,
        cleanup_intermediates: bool = False,
    ) -> None:
        self.executor = executor
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.cleanup_intermediates = bool(cleanup_intermediates)

    def build_items(
        self,
        requests: Sequence[dict[str, Any]],
        *,
        job_ids: Sequence[str | None] | None = None,
        case_ids: Sequence[str | None] | None = None,
        resume: bool = False,
        cleanup_intermediates: bool | None = None,
    ) -> list[BatchJobItem]:
        n = len(requests)
        if job_ids is not None and len(job_ids) != n:
            raise ValueError(f"job_ids length ({len(job_ids)}) != requests length ({n})")
        if case_ids is not None and len(case_ids) != n:
            raise ValueError(f"case_ids length ({len(case_ids)}) != requests length ({n})")

        cleanup = self.cleanup_intermediates if cleanup_intermediates is None else bool(cleanup_intermediates)
        items: list[BatchJobItem] = []
        for idx, req in enumerate(requests):
            jid = (
                job_ids[idx]
                if (job_ids is not None and job_ids[idx])
                else f"h3_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            )
            cid = case_ids[idx] if case_ids is not None else None
            jdir = self.outputs_dir / jid
            jdir.mkdir(parents=True, exist_ok=True)
            state_path = jdir / "stage_state.json"

            loaded_state = StageState.load(state_path) if resume else None
            state = loaded_state if loaded_state is not None else StageState(job_id=jid)
            item = BatchJobItem(
                job_id=jid,
                req=req,
                job_dir=jdir,
                state=state,
                case_id=cid,
                cleanup_intermediates=cleanup,
            )
            if resume:
                item.reconcile_checkpoints(clear_failed=True)
            items.append(item)
        return items

    def run_batch(
        self,
        items: Sequence[BatchJobItem],
        *,
        resume: bool = False,
    ) -> BatchRunSummary:
        t0 = time.perf_counter()
        batch_id = f"batch_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        item_list = list(items)
        phase_buckets: dict[PhaseName, int] = {
            "phase0": 0,
            "phase1": 0,
            "phase2": 0,
            "phase3a": 0,
            "phase3b": 0,
        }

        if resume:
            for item in item_list:
                item.reconcile_checkpoints(clear_failed=True)

        current_phase: PhaseName = "phase0"
        try:
            # --- Phase 0: VideoVAE condition image encoding ---
            current_phase = "phase0"
            p0_candidates: list[BatchJobItem] = []
            for item in item_list:
                if not item.needs_phase("phase0"):
                    continue
                if not item.has_condition_images:
                    item.state.status = "running"
                    item.state.phase0_ok = True
                    item.state.current_stage = "phase0_cond_encode_skipped"
                    item.state.phase_metrics["phase0"] = {
                        "skipped": True,
                        "elapsed_s": 0.0,
                        "job_elapsed_s": 0.0,
                        "bucket_load_s": 0.0,
                        "post_free_ram_gb": None,
                    }
                    item.state.save_atomic(item.state_path)
                else:
                    p0_candidates.append(item)

            for bucket in _group_by_key(p0_candidates, phase0_bucket_key):
                phase_buckets["phase0"] += 1
                self.executor._run_phase0_encode_conditions_batch(bucket)

            # --- Phase 1: 32B TextEncoder ---
            current_phase = "phase1"
            p1_candidates = [item for item in item_list if item.needs_phase("phase1")]
            for bucket in _group_by_key(p1_candidates, phase1_bucket_key):
                phase_buckets["phase1"] += 1
                self.executor._run_phase1_text_encode_batch(bucket)

            # --- Phase 2: DiT sampling ---
            current_phase = "phase2"
            p2_candidates = [item for item in item_list if item.needs_phase("phase2")]
            for bucket in _group_by_key(p2_candidates, phase2_bucket_key):
                bucket.sort(key=phase2_sort_key)
                phase_buckets["phase2"] += 1
                self.executor._run_phase2_dit_sample_batch(bucket)

            # --- Phase 3A: VideoVAE decode ---
            current_phase = "phase3a"
            p3a_candidates = [item for item in item_list if item.needs_phase("phase3a")]
            for bucket in _group_by_key(p3a_candidates, phase3a_bucket_key):
                phase_buckets["phase3a"] += 1
                self.executor._run_phase3a_video_decode_batch(bucket)

            # --- Phase 3B: AudioVAE decode + MP4 mux ---
            current_phase = "phase3b"
            p3b_candidates = [item for item in item_list if item.needs_phase("phase3b")]
            for bucket in _group_by_key(p3b_candidates, phase3b_bucket_key):
                phase_buckets["phase3b"] += 1
                self.executor._run_phase3b_audio_decode_and_mux_batch(bucket)

        except MemoryError as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            for item in item_list:
                if not item.is_completed and not item.is_failed:
                    item.mark_failed(current_phase, err_msg, dict(item.state.telemetry))
            raise

        completed = 0
        failed = 0
        skipped = 0
        results: list[dict[str, Any]] = []
        for item in item_list:
            if item.is_failed:
                failed += 1
            elif item.state.status == "skipped":
                skipped += 1
            elif item.state.phase3b_ok:
                item.state.status = "completed"
                item.state.current_stage = "done"
                item.state.save_atomic(item.state_path)
                item.cleanup_intermediate_files()
                completed += 1
            else:
                failed += 1
            results.append(build_job_result_payload(item))

        return BatchRunSummary(
            batch_id=batch_id,
            total=len(item_list),
            completed=completed,
            failed=failed,
            skipped=skipped,
            elapsed_s=round(time.perf_counter() - t0, 2),
            phase_buckets=phase_buckets,
            results=results,
        )


__all__ = [
    "BatchJobItem",
    "BatchRunSummary",
    "BatchScheduler",
    "FrameTier",
    "JobStatus",
    "PhaseBatchExecutor",
    "PhaseName",
    "StageState",
    "build_job_result_payload",
    "canonical_accelerator_key",
    "phase0_bucket_key",
    "phase1_bucket_key",
    "phase2_bucket_key",
    "phase2_sort_key",
    "phase3a_bucket_key",
    "phase3b_bucket_key",
    "select_phase3a_video_vae",
]
