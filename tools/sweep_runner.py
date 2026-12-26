"""Offline engineering parameter-sweep CLI & preset promotion tool (no MCP, lazy torch).

Usage:
  # Run a JSON/YAML sweep manifest through BatchScheduler
  python tools/sweep_runner.py --manifest temp/sweep.yaml --output-dir outputs/sweep_01

  # Zero-VRAM validation dry run (writes sweep_summary.json without invoking GPU worker)
  python tools/sweep_runner.py --manifest temp/sweep.yaml --output-dir outputs/sweep_01 --dry-run

  # Promote a winning completed case's resolved_recipe back into config/presets.yaml
  python tools/sweep_runner.py --promote case_002 --target-preset prod_8step_v12_768p \
      --summary outputs/sweep_01/sweep_summary.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from src.batch_scheduler import BatchScheduler, PhaseBatchExecutor  # noqa: E402
from src.validator import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_engine_config,
    validate_request,
)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load a sweep manifest from JSON or YAML."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sweep manifest not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Sweep manifest must be a mapping object: {path}")
    return data


def expand_manifest_cases(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a manifest into deterministic ``{case_id, overrides, request}`` entries."""
    base: dict[str, Any]
    if isinstance(manifest.get("base"), dict):
        base = dict(manifest["base"])
    else:
        reserved = {"grid", "cases", "name", "description"}
        base = {k: v for k, v in manifest.items() if k not in reserved}

    cases: list[dict[str, Any]] = []
    idx = 1

    grid = manifest.get("grid")
    if grid:
        if not isinstance(grid, dict):
            raise ValueError("Manifest 'grid' must be a dict mapping param names to lists.")
        keys = list(grid.keys())
        value_lists: list[list[Any]] = []
        for k in keys:
            vals = grid[k]
            if not isinstance(vals, list) or not vals:
                raise ValueError(f"Manifest grid[{k!r}] must be a non-empty list.")
            value_lists.append(vals)
        for combo in itertools.product(*value_lists):
            overrides = dict(zip(keys, combo))
            cases.append(
                {
                    "case_id": f"case_{idx:03d}",
                    "overrides": overrides,
                    "request": {**base, **overrides},
                }
            )
            idx += 1

    explicit_cases = manifest.get("cases")
    if explicit_cases:
        if not isinstance(explicit_cases, list):
            raise ValueError("Manifest 'cases' must be a list of dicts.")
        for entry in explicit_cases:
            if not isinstance(entry, dict):
                raise ValueError("Each entry in manifest 'cases' must be a dict.")
            entry_copy = dict(entry)
            cid = str(entry_copy.pop("case_id", f"case_{idx:03d}"))
            cases.append(
                {
                    "case_id": cid,
                    "overrides": entry_copy,
                    "request": {**base, **entry_copy},
                }
            )
            idx += 1

    if not cases:
        cases.append({"case_id": "case_001", "overrides": {}, "request": dict(base)})

    return cases


def run_sweep(
    manifest_path: str | Path,
    *,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    engine_root: Path | None = None,
    skip_gpu_guard: bool = False,
    dry_run: bool = False,
    resume: bool = False,
    cleanup_intermediates: bool = False,
    executor: PhaseBatchExecutor | None = None,
) -> dict[str, Any]:
    """Validate a parameter sweep grid and execute valid combinations via ``BatchScheduler``."""
    t0 = time.perf_counter()
    manifest_file = Path(manifest_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    root = engine_root if engine_root is not None else ENGINE_ROOT

    manifest = load_manifest(manifest_file)
    expanded = expand_manifest_cases(manifest)

    records_by_case: dict[str, dict[str, Any]] = {}
    ordered_case_ids: list[str] = []
    valid_requests: list[dict[str, Any]] = []
    valid_case_ids: list[str] = []

    for entry in expanded:
        cid = entry["case_id"]
        if cid in records_by_case:
            raise ValueError(f"Duplicate case_id {cid!r} in sweep manifest.")
        ordered_case_ids.append(cid)

        check = validate_request(
            entry["request"],
            allow_overrides=True,
            config_path=cfg_path,
            engine_root=root,
            skip_gpu_guard=skip_gpu_guard or dry_run,
        )
        if not check["ok"]:
            records_by_case[cid] = {
                "case_id": cid,
                "job_id": None,
                "preset": entry["request"].get("preset"),
                "overrides": entry["overrides"],
                "resolved_recipe": None,
                "status": "skipped",
                "skip_reason": "; ".join(check["errors"]),
                "warnings": list(check["warnings"]),
                "elapsed_s": 0.0,
                "steady_step_s": 0.0,
                "vram_driver_peak_gb": 0.0,
                "output_path": None,
                "error": None,
                "failed_phase": None,
            }
            continue

        norm = check["normalized"]
        valid_requests.append(norm)
        valid_case_ids.append(cid)
        records_by_case[cid] = {
            "case_id": cid,
            "job_id": None,
            "preset": norm.get("preset"),
            "overrides": entry["overrides"],
            "resolved_recipe": norm.get("resolved_recipe"),
            "status": "pending_dry_run" if dry_run else "queued",
            "skip_reason": None,
            "warnings": list(check["warnings"]),
            "elapsed_s": 0.0,
            "steady_step_s": 0.0,
            "vram_driver_peak_gb": 0.0,
            "output_path": None,
            "error": None,
            "failed_phase": None,
        }

    batch_id: str | None = None
    phase_buckets: dict[str, int] = {
        "phase0": 0,
        "phase1": 0,
        "phase2": 0,
        "phase3a": 0,
        "phase3b": 0,
    }
    completed = 0
    failed = 0
    skipped = sum(1 for r in records_by_case.values() if r["status"] == "skipped")

    if valid_requests and not dry_run:
        if executor is None:
            # Lazy import so dry-run & --promote never import torch or touch VRAM.
            from src.engine_worker import H3EngineWorker

            exec_obj: PhaseBatchExecutor = H3EngineWorker(outputs_dir=out_dir)
        else:
            exec_obj = executor

        scheduler = BatchScheduler(
            exec_obj,
            outputs_dir=out_dir,
            cleanup_intermediates=cleanup_intermediates,
        )
        items = scheduler.build_items(
            valid_requests,
            case_ids=valid_case_ids,
            resume=resume,
            cleanup_intermediates=cleanup_intermediates,
        )
        batch_summary = scheduler.run_batch(items, resume=resume)
        batch_id = batch_summary.batch_id
        phase_buckets = dict(batch_summary.phase_buckets)
        completed = batch_summary.completed
        failed = batch_summary.failed
        skipped += batch_summary.skipped

        for res in batch_summary.results:
            cid = res["case_id"]
            rec = records_by_case[cid]
            rec["job_id"] = res["job_id"]
            rec["status"] = res["status"]
            rec["elapsed_s"] = float(res.get("elapsed_s", 0.0))
            rec["steady_step_s"] = float(res.get("phase2_steady_step_s", 0.0))
            rec["vram_driver_peak_gb"] = float(res.get("phase2_vram_driver_peak_gb", 0.0))
            rec["output_path"] = res.get("output_path")
            rec["error"] = res.get("error")
            rec["failed_phase"] = res.get("failed_phase")

    summary: dict[str, Any] = {
        "manifest_path": str(manifest_file),
        "config_path": str(cfg_path),
        "dry_run": dry_run,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "batch_id": batch_id,
        "total_cases": len(ordered_case_ids),
        "valid_cases": len(valid_requests),
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "phase_buckets": phase_buckets,
        "cases": [records_by_case[cid] for cid in ordered_case_ids],
    }

    summary_path = out_dir / "sweep_summary.json"
    _atomic_write_json(summary_path, summary)
    summary["summary_path"] = str(summary_path)
    return summary


def promote_case(
    case_id: str,
    target_preset: str,
    *,
    summary_path: str | Path,
    config_path: str | Path | None = None,
    engine_root: Path | None = None,
) -> dict[str, Any]:
    """Atomically promote a completed sweep case's ``resolved_recipe`` into ``presets.yaml``.

    Only updates ``presets.<target_preset>.recipe``; the ``public`` section is strictly preserved.
    """
    sum_path = Path(summary_path)
    if not sum_path.is_file():
        raise FileNotFoundError(f"Sweep summary not found: {sum_path}")
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    cases = summary.get("cases") or []
    match = next((c for c in cases if c.get("case_id") == case_id), None)
    if match is None:
        raise KeyError(f"Case {case_id!r} not found in {sum_path}")
    if match.get("status") != "completed":
        raise ValueError(
            f"Cannot promote case {case_id!r}: status={match.get('status')!r} (must be 'completed')."
        )
    resolved_recipe = match.get("resolved_recipe")
    if not isinstance(resolved_recipe, dict) or not resolved_recipe:
        raise ValueError(f"Case {case_id!r} has no valid resolved_recipe dict to promote.")

    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    root = engine_root if engine_root is not None else ENGINE_ROOT
    cfg = load_engine_config(cfg_path)
    presets = cfg.get("presets") or {}
    if target_preset not in presets:
        raise KeyError(
            f"Unknown target preset {target_preset!r}. Available: {sorted(presets.keys())}"
        )

    entry = presets[target_preset]
    if not isinstance(entry, dict) or "public" not in entry or "recipe" not in entry:
        raise ValueError(
            f"Preset {target_preset!r} in {cfg_path} must use v2 'public'+'recipe' structure."
        )

    public_before = json.loads(json.dumps(entry["public"]))
    existing_recipe = dict(entry["recipe"])
    updated_recipe = {**existing_recipe, **resolved_recipe}

    new_cfg = dict(cfg)
    new_presets = dict(presets)
    new_presets[target_preset] = {
        "public": entry["public"],
        "recipe": updated_recipe,
    }
    new_cfg["presets"] = new_presets

    assert new_cfg["presets"][target_preset]["public"] == public_before, (
        "Invariant violation: public section must never change during --promote"
    )

    tmp_cfg = cfg_path.with_name(f"{cfg_path.name}.promote.tmp")
    try:
        tmp_cfg.write_text(
            yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        # Zero-VRAM validation against the candidate config before swapping
        check = validate_request(
            {
                "preset": target_preset,
                "prompt": "promote validation check",
                "width": int(public_before.get("default_width", 832)),
                "height": int(public_before.get("default_height", 480)),
                "num_frames": int(public_before.get("default_frames", 124)),
            },
            allow_overrides=False,
            config_path=tmp_cfg,
            engine_root=root,
            skip_gpu_guard=True,
        )
        if not check["ok"]:
            raise ValueError(
                f"Promoted recipe failed zero-VRAM validation for {target_preset!r}: "
                + "; ".join(check["errors"])
            )
        os.replace(tmp_cfg, cfg_path)
    except Exception:
        tmp_cfg.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "case_id": case_id,
        "target_preset": target_preset,
        "config_path": str(cfg_path),
        "promoted_keys": sorted(resolved_recipe.keys()),
        "warnings": list(check["warnings"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MiniMax H3 offline parameter sweep runner & preset promoter"
    )
    parser.add_argument("--manifest", help="Path to JSON/YAML sweep manifest")
    parser.add_argument(
        "--output-dir",
        default=str(ENGINE_ROOT / "outputs" / "sweep"),
        help="Directory for job artifacts and sweep_summary.json",
    )
    parser.add_argument("--config", default=None, help="Override path to presets.yaml")
    parser.add_argument("--skip-gpu-guard", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Expand and validate grid without running the GPU worker",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cleanup-intermediates", action="store_true")
    parser.add_argument("--promote", default=None, help="Winning case_id to promote")
    parser.add_argument(
        "--target-preset",
        default=None,
        help="Target preset name in presets.yaml for --promote",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Path to sweep_summary.json (defaults to <output-dir>/sweep_summary.json)",
    )
    args = parser.parse_args(argv)

    if args.promote:
        if not args.target_preset:
            parser.error("--promote requires --target-preset")
        summary_path = args.summary or str(Path(args.output_dir) / "sweep_summary.json")
        result = promote_case(
            args.promote,
            args.target_preset,
            summary_path=summary_path,
            config_path=args.config,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if not args.manifest:
        parser.error("Provide --manifest to run a sweep, or --promote + --target-preset.")

    summary = run_sweep(
        args.manifest,
        output_dir=args.output_dir,
        config_path=args.config,
        skip_gpu_guard=args.skip_gpu_guard,
        dry_run=args.dry_run,
        resume=args.resume,
        cleanup_intermediates=args.cleanup_intermediates,
    )
    print(
        json.dumps(
            {
                "summary_path": summary["summary_path"],
                "total_cases": summary["total_cases"],
                "valid_cases": summary["valid_cases"],
                "completed": summary["completed"],
                "failed": summary["failed"],
                "skipped": summary["skipped"],
                "elapsed_s": summary["elapsed_s"],
                "phase_buckets": summary["phase_buckets"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
