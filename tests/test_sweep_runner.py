"""Zero-VRAM tests for tools/sweep_runner.py (grid expansion, skip handling, --promote)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.batch_scheduler as bs  # noqa: E402
import tools.sweep_runner as sr  # noqa: E402


def _make_sweep_env(tmp_path: Path) -> tuple[Path, Path]:
    engine_root = tmp_path / "engine"
    for rel in (
        "models/dit/fl2va_w4a8.safetensors",
        "models/dit/fl2va_20g.safetensors",
        "models/te/qwen3_32b.safetensors",
        "models/vae/video_fp16.safetensors",
        "models/vae/video_int8.safetensors",
        "models/vae/audio_fp32.safetensors",
        "models/loras/turbo_4s.safetensors",
        "models/loras/turbo_8s.safetensors",
        "models/loras/doperef.safetensors",
    ):
        fp = engine_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"WEIGHT")
    (engine_root / "proc").mkdir(parents=True, exist_ok=True)

    cfg = {
        "version": 2,
        "components": {
            "dit": {
                "w4a8_fl2va": {
                    "path": "models/dit/fl2va_w4a8.safetensors",
                    "family": "fl2va",
                    "precision": "w4a8",
                    "size_gb": 11.7,
                },
                "pruned_20g_fl2va": {
                    "path": "models/dit/fl2va_20g.safetensors",
                    "family": "fl2va",
                    "precision": "int8_pruned",
                    "size_gb": 20.0,
                },
            },
            "text_encoder": {"qwen3_32b_int8": {"path": "models/te/qwen3_32b.safetensors"}},
            "video_vae": {
                "full_fp16": {"path": "models/vae/video_fp16.safetensors", "quantize_int8": False},
                "int8_convrot": {"path": "models/vae/video_int8.safetensors", "quantize_int8": True},
            },
            "audio_vae": {"default_fp32": {"path": "models/vae/audio_fp32.safetensors"}},
            "processor": {"default_fl2va": {"path": "proc"}},
            "turbo_lora": {
                "none": None,
                "turbo_4s": {"path": "models/loras/turbo_4s.safetensors", "default_steps": 4, "default_shift": 6.0},
                "turbo_8s": {"path": "models/loras/turbo_8s.safetensors", "default_steps": 8, "default_shift": 8.0},
            },
            "dope_ref_lora": {"default": {"path": "models/loras/doperef.safetensors"}},
            "accelerator": {
                "none": {"type": "none"},
                "liteca_standard": {"type": "liteca", "rank_video": 3, "rank_audio": 1, "end_percent": 0.7},
            },
        },
        "hardware_defaults": {
            "vram_limit_gb": 12.0,
            "max_area_px": 1032192,
            "max_final_area_px": 1597440,
            "resolution_multiple": 32,
            "fps": 24,
            "audio_sample_rate": 32000,
        },
        "presets": {
            "target_preset": {
                "public": {
                    "description": "Untouchable public card",
                    "default_width": 832,
                    "default_height": 480,
                    "default_frames": 124,
                    "max_frames": 124,
                    "max_segments": 1,
                    "supports_keyframes": True,
                    "supports_ref_image": True,
                },
                "recipe": {
                    "dit": "pruned_20g_fl2va",
                    "text_encoder": "qwen3_32b_int8",
                    "video_vae": "full_fp16",
                    "audio_vae": "default_fp32",
                    "processor": "default_fl2va",
                    "turbo_lora": "turbo_8s",
                    "turbo_lora_strength": 1.0,
                    "dope_ref_lora": "default",
                    "accelerator": "none",
                    "steps": 8,
                    "flow_shift": 8.0,
                    "audio_flow_shift": 3.0,
                    "cfg_scale": 1.0,
                    "vram_limit_gb": 12.0,
                    "offload_mode": "auto_vram",
                    "offload_resident_gb": 2.5,
                    "compile_dit": False,
                    "compile_mode": "auto",
                    "enable_dope_ref": False,
                    "dope_ref_strength": 0.0,
                    "extra_keep_key": "keep_me",
                },
            }
        },
    }
    cfg_path = tmp_path / "presets.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path, engine_root


class _StubExecutor:
    def __init__(self) -> None:
        self.phase1_calls = 0

    def _run_phase0_encode_conditions_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        return {"succeeded": 0, "failed": 0}

    def _run_phase1_text_encode_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        self.phase1_calls += 1
        for j in jobs:
            j.text_bundle_path.write_bytes(b"TE")
            j.state.phase1_ok = True
            j.state.phase_metrics["phase1"] = {"elapsed_s": 0.1}
            j.state.save_atomic(j.state_path)
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase2_dit_sample_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        for j in jobs:
            j.segments_dir.mkdir(parents=True, exist_ok=True)
            (j.segments_dir / "seg_000.pt").write_bytes(b"LAT")
            j.state.phase2_ok = True
            j.state.phase_metrics["phase2"] = {
                "elapsed_s": 0.5,
                "steady_step_s": 0.25,
                "vram_driver_peak_gb": 11.4,
                "segment_files": ["seg_000.pt"],
            }
            j.state.save_atomic(j.state_path)
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase3a_video_decode_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        for j in jobs:
            j.temp_video_path.write_bytes(b"VID")
            j.state.phase3a_ok = True
            j.state.phase_metrics["phase3a"] = {
                "elapsed_s": 0.2,
                "vae_mode": j.req["vae"],
                "total_frames_written": 124,
                "per_segment_trimmed_frames": {"0": 0},
            }
            j.state.save_atomic(j.state_path)
        return {"succeeded": len(jobs), "failed": 0}

    def _run_phase3b_audio_decode_and_mux_batch(self, jobs: list[bs.BatchJobItem]) -> dict[str, Any]:
        for j in jobs:
            j.output_path.write_bytes(b"MP4")
            j.state.phase3b_ok = True
            j.state.phase_metrics["phase3b"] = {
                "elapsed_s": 0.1,
                "video_packets_copied": 124,
                "total_audio_samples": 32000,
            }
            j.state.save_atomic(j.state_path)
        return {"succeeded": len(jobs), "failed": 0}


def test_sweep_runner_skips_invalid_runs_valid_and_promotes_recipe_only(tmp_path: Path):
    cfg_path, engine_root = _make_sweep_env(tmp_path)
    orig_public = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["presets"]["target_preset"]["public"]

    manifest = {
        "base": {
            "preset": "target_preset",
            "prompt": "A serene lakeside dock at sunrise.",
            "seed": 7,
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        "grid": {
            "dit": ["w4a8_fl2va", "pruned_20g_fl2va"],
            "turbo_lora": ["turbo_4s", "none"],
            "video_vae": ["int8_convrot"],
            "steps": [4],
            "offload_mode": ["pinned_async"],
        },
    }
    manifest_path = tmp_path / "sweep.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    stub = _StubExecutor()
    out_dir = tmp_path / "sweep_out"
    summary = sr.run_sweep(
        manifest_path,
        output_dir=out_dir,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
        executor=stub,
    )

    # 4 grid combos: ONLY (w4a8_fl2va, turbo_4s, int8_convrot, 4, pinned_async) is valid!
    # The other 3 fail zero-VRAM guards (no turbo + 4 steps, large dit + explicit pinned_async).
    assert summary["total_cases"] == 4
    assert summary["valid_cases"] == 1
    assert summary["completed"] == 1
    assert summary["failed"] == 0
    assert summary["skipped"] == 3
    assert stub.phase1_calls == 1

    summary_file = out_dir / "sweep_summary.json"
    assert summary_file.is_file()
    disk_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert len(disk_summary["cases"]) == 4

    winner = next(c for c in disk_summary["cases"] if c["status"] == "completed")
    assert winner["case_id"] == "case_001"
    assert winner["resolved_recipe"]["dit"] == "w4a8_fl2va"
    assert winner["steady_step_s"] == 0.25
    assert winner["vram_driver_peak_gb"] == 11.4
    assert winner["output_path"] is not None

    for skipped in [c for c in disk_summary["cases"] if c["status"] == "skipped"]:
        assert skipped["skip_reason"]
        assert skipped["resolved_recipe"] is None

    # Promote winning case_001 -> target_preset
    promo = sr.promote_case(
        "case_001",
        "target_preset",
        summary_path=summary_file,
        config_path=cfg_path,
        engine_root=engine_root,
    )
    assert promo["ok"] is True

    updated_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert updated_cfg["presets"]["target_preset"]["public"] == orig_public
    new_recipe = updated_cfg["presets"]["target_preset"]["recipe"]
    assert new_recipe["dit"] == "w4a8_fl2va"
    assert new_recipe["video_vae"] == "int8_convrot"
    assert new_recipe["turbo_lora"] == "turbo_4s"
    assert new_recipe["steps"] == 4
    assert new_recipe["offload_mode"] == "pinned_async"
    assert new_recipe["extra_keep_key"] == "keep_me"

    # Promoting a skipped case must be refused
    with pytest.raises(ValueError, match="must be 'completed'"):
        sr.promote_case(
            "case_002",
            "target_preset",
            summary_path=summary_file,
            config_path=cfg_path,
            engine_root=engine_root,
        )
