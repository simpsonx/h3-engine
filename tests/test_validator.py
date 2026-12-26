"""Zero-VRAM tests for src/validator.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.validator as validator


def test_validator_never_imports_torch():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
                "import src.validator as v; "
                "v.validate_request({'preset':'prod_8step_v12_768p','prompt':'hi','width':832,'height':480,'num_frames':124}, skip_gpu_guard=True); "
                "assert 'torch' not in sys.modules, 'torch was imported by validator!'"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_valid_fl2va_and_doperef_requests():
    r1 = validator.validate_request(
        {
            "preset": "prod_8step_v12_768p",
            "prompt": "A calm sunlit courtyard with drifting leaves.",
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert r1["ok"] is True, r1["errors"]
    assert r1["normalized"]["paths"]["dit"].endswith("minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    assert r1["normalized"]["paths"]["video_vae"].endswith("minimax_h3_video_vae_fp16.safetensors")

    r2 = validator.validate_request(
        {
            "preset": "ref_dope_8step_v12_768p",
            "prompt": "Subject walks forward steadily.",
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert r2["ok"] is True, r2["errors"]
    assert r2["normalized"]["enable_dope_ref"] is True


def test_rejects_bad_resolution_and_frame_count():
    bad_res = validator.validate_request(
        {
            "preset": "prod_8step_v12_768p",
            "prompt": "test",
            "width": 830,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert bad_res["ok"] is False
    assert any("multiple of 32" in e for e in bad_res["errors"])

    over_area = validator.validate_request(
        {
            "preset": "prod_8step_v12_768p",
            "prompt": "test",
            "width": 1920,
            "height": 1088,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert over_area["ok"] is False
    assert any("exceeds max allowed area" in e for e in over_area["errors"])

    bad_frames = validator.validate_request(
        {
            "preset": "prod_8step_v12_768p",
            "prompt": "test",
            "width": 832,
            "height": 480,
            "num_frames": 100,
        },
        skip_gpu_guard=True,
    )
    assert bad_frames["ok"] is False
    assert any("17k+5" in e for e in bad_frames["errors"])


def test_rejects_lnk_shortcut_and_magic_bytes(tmp_path: Path):
    fake_lnk = tmp_path / "model.safetensors.lnk"
    fake_lnk.write_bytes(b"\x4c\x00\x00\x00" + b"\x00" * 64)
    errs1 = validator.check_model_file(fake_lnk, "test_lnk")
    assert any("shortcut (.lnk)" in e for e in errs1)

    disguised = tmp_path / "disguised.safetensors"
    disguised.write_bytes(b"\x4c\x00\x00\x00" + b"\x00" * 64)
    errs2 = validator.check_model_file(disguised, "test_magic")
    assert any("magic bytes" in e for e in errs2)


def test_rejects_missing_media_and_bad_preset():
    r_missing = validator.validate_request(
        {
            "preset": "prod_8step_v12_768p",
            "prompt": "test",
            "first_frame": r"G:\nonexistent_file_12345.png",
        },
        skip_gpu_guard=True,
    )
    assert r_missing["ok"] is False
    assert any("first_frame" in e for e in r_missing["errors"])

    r_preset = validator.validate_request(
        {"preset": "no_such_preset", "prompt": "test"},
        skip_gpu_guard=True,
    )
    assert r_preset["ok"] is False
    assert any("Unknown preset" in e for e in r_preset["errors"])


def test_closeup_fullvae_preset_and_stage0_knobs():
    r = validator.validate_request(
        {
            "preset": "closeup_fullvae_8step",
            "prompt": "Close-up portrait in warm afternoon light.",
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert r["ok"] is True, r["errors"]
    norm = r["normalized"]
    assert norm["steps"] == 8
    assert norm["vae"] == "full_fp16"
    assert norm["pin_memory"] is False
    assert norm["cond_timestep"] == 0.999
    assert norm["paths"]["video_vae"].endswith("minimax_h3_video_vae_fp16.safetensors")

    r_custom = validator.validate_request(
        {
            "preset": "long_continue_8step_v12",
            "prompt": "Continuous walk.",
            "cond_timestep": 0.95,
            "pin_memory": True,
        },
        skip_gpu_guard=True,
    )
    assert r_custom["ok"] is True, r_custom["errors"]
    assert r_custom["normalized"]["cond_timestep"] == 0.95
    assert r_custom["normalized"]["pin_memory"] is True

    r_bad_ts = validator.validate_request(
        {
            "preset": "long_continue_8step_v12",
            "prompt": "Continuous walk.",
            "cond_timestep": 1.5,
        },
        skip_gpu_guard=True,
    )
    assert r_bad_ts["ok"] is False
    assert any("cond_timestep" in e for e in r_bad_ts["errors"])


def test_fast_w4a8_4step_preset_and_dual_tier_vae():
    r = validator.validate_request(
        {
            "preset": "fast_w4a8_4step",
            "prompt": "A sunlit courtyard with drifting leaves.",
            "width": 832,
            "height": 480,
            "num_frames": 124,
        },
        skip_gpu_guard=True,
    )
    assert r["ok"] is True, r["errors"]
    norm = r["normalized"]
    assert norm["steps"] == 4
    assert norm["flow_shift"] == 6.0
    assert norm["turbo_lora_strength"] == 0.85
    assert norm["vae"] == "int8_convrot"
    assert norm["paths"]["dit"].endswith("minimax_h3_fl2va_pruned_w4a8_mixed.safetensors")
    assert norm["paths"]["text_encoder"].endswith("qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    assert norm["paths"]["video_vae"].endswith("minimax_h3_video_vae_fp16.safetensors")
    assert norm["paths"]["video_vae_int8"].endswith("minimax_h3_video_vae_int8_convrot.safetensors")
    assert norm["paths"]["turbo_lora"].endswith("minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")

    # Override turbo_lora_strength within valid range, reject negative values
    r_override = validator.validate_request(
        {
            "preset": "fast_w4a8_4step",
            "prompt": "A sunlit courtyard.",
            "turbo_lora_strength": 0.75,
        },
        skip_gpu_guard=True,
    )
    assert r_override["ok"] is True, r_override["errors"]
    assert r_override["normalized"]["turbo_lora_strength"] == 0.75

    r_bad_strength = validator.validate_request(
        {
            "preset": "fast_w4a8_4step",
            "prompt": "A sunlit courtyard.",
            "turbo_lora_strength": -0.1,
        },
        skip_gpu_guard=True,
    )
    assert r_bad_strength["ok"] is False
    assert any("turbo_lora_strength" in e for e in r_bad_strength["errors"])

    # Existing HQ presets remain locked to full_fp16 Video VAE
    for hq_preset in ("prod_8step_v12_768p", "closeup_fullvae_8step"):
        r_hq = validator.validate_request(
            {"preset": hq_preset, "prompt": "HQ reference check."},
            skip_gpu_guard=True,
        )
        assert r_hq["ok"] is True, r_hq["errors"]
        assert r_hq["normalized"]["vae"] == "full_fp16"
        assert r_hq["normalized"]["paths"]["video_vae_int8"] is None


def test_stage3_243f_compile_and_p3_continuation_defaults():
    # fast_w4a8_4step unlocks single-segment 864x480 / 243f with compile_dit=True
    r_243 = validator.validate_request(
        {
            "preset": "fast_w4a8_4step",
            "prompt": "A serene courtyard.",
            "width": 864,
            "height": 480,
            "num_frames": 243,
        },
        skip_gpu_guard=True,
    )
    assert r_243["ok"] is True, r_243["errors"]
    norm = r_243["normalized"]
    assert norm["num_frames"] == 243
    assert norm["compile_dit"] is True
    assert norm["compile_mode"] == "auto"
    assert norm["offload_mode"] == "pinned_async"
    assert norm["auto_trim_freeze_tail"] is True

    # Forcing auto_vram on 243f is blocked
    r_243_bad_off = validator.validate_request(
        {
            "preset": "fast_w4a8_4step",
            "prompt": "test",
            "width": 864,
            "height": 480,
            "num_frames": 243,
            "offload_mode": "auto_vram",
        },
        allow_overrides=True,
        skip_gpu_guard=True,
    )
    assert r_243_bad_off["ok"] is False
    assert any("pinned_async" in e for e in r_243_bad_off["errors"])

    # All 19.5 GB HQ presets stay capped at 124f, auto_vram, full_fp16 VAE, compile_dit=False
    for hq in (
        "prod_8step_v12_768p",
        "ref_dope_8step_v12_768p",
        "long_continue_8step_v12",
        "closeup_fullvae_8step",
    ):
        r_ok = validator.validate_request({"preset": hq, "prompt": "HQ check."}, skip_gpu_guard=True)
        assert r_ok["ok"] is True, r_ok["errors"]
        assert r_ok["normalized"]["vae"] == "full_fp16"
        assert r_ok["normalized"]["offload_mode"] == "auto_vram"
        assert r_ok["normalized"]["compile_dit"] is False
        assert r_ok["normalized"]["paths"]["text_encoder"].endswith("qwen3vl_32b_minimax_h3_int8_convrot.safetensors")

        r_over = validator.validate_request(
            {"preset": hq, "prompt": "HQ over-frames.", "num_frames": 243},
            skip_gpu_guard=True,
        )
        assert r_over["ok"] is False
        assert any("max_frames=124" in e for e in r_over["errors"])

    # P3: long_continue_8step_v12 defaults to 107f (in 90f-107f H3-aligned tier) and still accepts 124f
    r_cont = validator.validate_request(
        {"preset": "long_continue_8step_v12", "prompt": "Long walk.", "segments": 3},
        skip_gpu_guard=True,
    )
    assert r_cont["ok"] is True, r_cont["errors"]
    assert 90 <= r_cont["normalized"]["num_frames"] <= 107
    assert r_cont["normalized"]["num_frames"] == 107
    assert (r_cont["normalized"]["num_frames"] - 5) % 17 == 0
    assert r_cont["normalized"]["auto_trim_freeze_tail"] is True

    r_cont_124 = validator.validate_request(
        {"preset": "long_continue_8step_v12", "prompt": "Long walk.", "num_frames": 124, "segments": 2},
        skip_gpu_guard=True,
    )
    assert r_cont_124["ok"] is True, r_cont_124["errors"]

    # Invalid compile_mode / freeze_tail_hold rejected
    r_bad_cm = validator.validate_request(
        {"preset": "fast_w4a8_4step", "prompt": "test", "compile_mode": "bogus"},
        skip_gpu_guard=True,
    )
    assert r_bad_cm["ok"] is False
    assert any("compile_mode" in e for e in r_bad_cm["errors"])

    r_bad_fh = validator.validate_request(
        {"preset": "fast_w4a8_4step", "prompt": "test", "freeze_tail_hold": 1},
        skip_gpu_guard=True,
    )
    assert r_bad_fh["ok"] is False
    assert any("freeze_tail_hold" in e for e in r_bad_fh["errors"])
