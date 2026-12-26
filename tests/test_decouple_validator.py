"""Zero-VRAM tests for dual-plane decoupling, public projection isolation, and override gates."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.batch_scheduler as bs  # noqa: E402
import src.mcp_server as srv  # noqa: E402
import src.validator as validator  # noqa: E402

FORBIDDEN_PUBLIC_KEYS = {
    "dit",
    "text_encoder",
    "video_vae",
    "audio_vae",
    "vae",
    "turbo_lora",
    "turbo_lora_strength",
    "dope_ref_lora",
    "latent_upscaler",
    "accelerator",
    "steps",
    "flow_shift",
    "audio_flow_shift",
    "cfg_scale",
    "vram_limit_gb",
    "offload_mode",
    "offload_resident_gb",
    "compile_dit",
    "compile_mode",
    "hardware_defaults",
    "recipe",
    "paths",
    "resolved_recipe",
    "processor",
}


def _make_synthetic_env(
    tmp_path: Path,
    *,
    extra_dit: dict[str, Any] | None = None,
    extra_presets: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Create a self-contained v2 presets.yaml + dummy non-empty weight files."""
    engine_root = tmp_path / "engine"
    files = [
        "models/dit/fl2va_w4a8.safetensors",
        "models/dit/fl2va_20g.safetensors",
        "models/dit/ref2va_w4a8.safetensors",
        "models/te/qwen3_32b.safetensors",
        "models/vae/video_fp16.safetensors",
        "models/vae/video_int8.safetensors",
        "models/vae/audio_fp32.safetensors",
        "models/loras/turbo_4s.safetensors",
        "models/loras/turbo_8s.safetensors",
        "models/loras/doperef.safetensors",
        "models/upscaler/up_v1.safetensors",
    ]
    for rel in files:
        fp = engine_root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"DUMMY_WEIGHT")
    (engine_root / "proc").mkdir(parents=True, exist_ok=True)

    dit_registry: dict[str, Any] = {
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
        "w4a8_ref2va": {
            "path": "models/dit/ref2va_w4a8.safetensors",
            "family": "ref2va",
            "precision": "w4a8",
            "size_gb": 11.7,
        },
    }
    if extra_dit:
        dit_registry.update(extra_dit)

    base_public = {
        "description": "Test preset",
        "default_width": 832,
        "default_height": 480,
        "default_frames": 124,
        "max_frames": 124,
        "max_segments": 1,
        "supports_keyframes": True,
        "supports_ref_image": True,
    }
    base_recipe = {
        "dit": "w4a8_fl2va",
        "text_encoder": "qwen3_32b_int8",
        "video_vae": "int8_convrot",
        "audio_vae": "default_fp32",
        "processor": "default_fl2va",
        "turbo_lora": "turbo_8s",
        "turbo_lora_strength": 1.0,
        "dope_ref_lora": "default",
        "latent_upscaler": "v1_fp16",
        "accelerator": "none",
        "steps": 8,
        "flow_shift": 8.0,
        "audio_flow_shift": 3.0,
        "cfg_scale": 1.0,
        "vram_limit_gb": 12.0,
        "offload_mode": "pinned_async",
        "offload_resident_gb": 2.5,
        "compile_dit": True,
        "compile_mode": "auto",
        "enable_dope_ref": False,
        "dope_ref_strength": 0.0,
    }

    presets: dict[str, Any] = {
        "std_w4a8": {"public": dict(base_public), "recipe": dict(base_recipe)},
        "large_dit_inherited_pinned": {
            "public": dict(base_public),
            "recipe": {**base_recipe, "dit": "pruned_20g_fl2va", "offload_mode": "pinned_async"},
        },
        "no_keyframes_or_ref": {
            "public": {**base_public, "supports_keyframes": False, "supports_ref_image": False},
            "recipe": dict(base_recipe),
        },
        "long_cap": {
            "public": {**base_public, "max_frames": 243},
            "recipe": {**base_recipe, "dit": "pruned_20g_fl2va", "offload_mode": "auto_vram"},
        },
    }
    if extra_presets:
        presets.update(extra_presets)

    cfg = {
        "version": 2,
        "components": {
            "dit": dit_registry,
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
            "latent_upscaler": {"v1_fp16": {"path": "models/upscaler/up_v1.safetensors"}},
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
        "presets": presets,
    }
    cfg_path = tmp_path / "presets.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path, engine_root


def test_validator_and_batch_scheduler_never_import_torch():
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import src.validator, src.batch_scheduler; "
        "assert 'torch' not in sys.modules, 'torch leaked into pure-python modules!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_mcp_preset_outputs_never_leak_internals():
    allowed_keys = {"name", *validator.PUBLIC_PRESET_FIELDS}

    listing = srv.list_presets()
    assert listing["presets"]
    raw_list_json = json.dumps(listing, ensure_ascii=False)
    for item in listing["presets"]:
        assert set(item.keys()) == allowed_keys
        assert not (set(item.keys()) & FORBIDDEN_PUBLIC_KEYS)

        detail = srv.get_preset_detail(item["name"])
        assert detail["ok"] is True
        preset_card = detail["preset"]
        assert set(preset_card.keys()) == allowed_keys
        assert not (set(preset_card.keys()) & FORBIDDEN_PUBLIC_KEYS)

    for token in ("hardware_defaults", "offload_mode", "turbo_lora", "vram_limit_gb", ".safetensors"):
        assert token not in raw_list_json

    sig_params = set(inspect.signature(srv.generate_video).parameters.keys())
    assert not (sig_params & validator.RESTRICTED_OVERRIDE_KEYS)


def test_mcp_token_estimate_has_no_skill_fields():
    assert not hasattr(srv, "SKILL_PATH")
    est = srv.estimate_tool_schema_tokens(srv.mcp)
    assert est["tool_count"] == 4
    for removed in ("skill_path", "skill_chars", "skill_tokens_est"):
        assert removed not in est


@pytest.mark.parametrize("override_key", sorted(validator.RESTRICTED_OVERRIDE_KEYS))
def test_allow_overrides_false_rejects_every_restricted_key(tmp_path: Path, override_key: str):
    cfg_path, engine_root = _make_synthetic_env(tmp_path)
    res = validator.validate_request(
        {"preset": "std_w4a8", "prompt": "test", override_key: "override_val"},
        allow_overrides=False,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert res["ok"] is False
    assert any(override_key in e and "allow_overrides=False" in e for e in res["errors"])


def test_allow_overrides_true_merges_and_disables_turbo(tmp_path: Path):
    cfg_path, engine_root = _make_synthetic_env(tmp_path)

    res = validator.validate_request(
        {
            "preset": "std_w4a8",
            "prompt": "override test",
            "dit": "pruned_20g_fl2va",
            "video_vae": "full_fp16",
            "turbo_lora": "none",
            "accelerator": "liteca_standard",
            "steps": 14,
            "flow_shift": 5.5,
            "audio_flow_shift": 2.5,
            "cfg_scale": 1.5,
            "offload_mode": "auto_vram",
            "compile_dit": False,
        },
        allow_overrides=True,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert res["ok"] is True, res["errors"]
    norm = res["normalized"]
    assert norm["paths"]["turbo_lora"] is None
    assert norm["turbo_lora_strength"] == 0.0
    assert norm["vae"] == "full_fp16"
    assert norm["accelerator"]["type"] == "liteca"
    assert norm["steps"] == 14
    assert norm["offload_mode"] == "auto_vram"
    assert norm["compile_dit"] is False

    rr = norm["resolved_recipe"]
    assert rr["dit"] == "pruned_20g_fl2va"
    assert rr["video_vae"] == "full_fp16"
    assert rr["turbo_lora"] == "none"
    assert rr["accelerator"] == "liteca_standard"
    assert rr["steps"] == 14
    assert rr["flow_shift"] == 5.5
    assert rr["audio_flow_shift"] == 2.5
    assert rr["cfg_scale"] == 1.5
    assert rr["offload_mode"] == "auto_vram"
    assert rr["compile_dit"] is False

    # Passing turbo_lora=None also disables Turbo LoRA
    res_none = validator.validate_request(
        {"preset": "std_w4a8", "prompt": "none turbo", "turbo_lora": None, "steps": 12},
        allow_overrides=True,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert res_none["ok"] is True, res_none["errors"]
    assert res_none["normalized"]["resolved_recipe"]["turbo_lora"] == "none"
    assert res_none["normalized"]["paths"]["turbo_lora"] is None


def test_large_dit_pinned_async_auto_fallback_vs_explicit_error(tmp_path: Path):
    cfg_path, engine_root = _make_synthetic_env(tmp_path)

    # Inherited from recipe -> auto-fallback to auto_vram with warning
    inherited = validator.validate_request(
        {"preset": "large_dit_inherited_pinned", "prompt": "hi"},
        allow_overrides=False,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert inherited["ok"] is True, inherited["errors"]
    assert inherited["normalized"]["offload_mode"] == "auto_vram"
    assert any("auto-falling back" in w for w in inherited["warnings"])

    # Explicitly forced with allow_overrides=True -> error
    explicit = validator.validate_request(
        {
            "preset": "std_w4a8",
            "prompt": "hi",
            "dit": "pruned_20g_fl2va",
            "offload_mode": "pinned_async",
        },
        allow_overrides=True,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert explicit["ok"] is False
    assert any("pinned_async" in e and "14.5 GiB" in e for e in explicit["errors"])


def test_property_guards_no_turbo_liteca_ref2va_long_frames_and_media_caps(tmp_path: Path):
    cfg_path, engine_root = _make_synthetic_env(tmp_path)
    img = tmp_path / "cond.png"
    img.write_bytes(b"PNG_DUMMY")

    # No Turbo + steps <= 8 -> blocked
    no_turbo_low = validator.validate_request(
        {"preset": "std_w4a8", "prompt": "hi", "turbo_lora": "none", "steps": 8},
        allow_overrides=True,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert no_turbo_low["ok"] is False
    assert any("turbo_lora='none'" in e and "<= 8" in e for e in no_turbo_low["errors"])

    # LiteCa + steps < 12 -> blocked
    liteca_low = validator.validate_request(
        {"preset": "std_w4a8", "prompt": "hi", "accelerator": "liteca_standard", "steps": 8},
        allow_overrides=True,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert liteca_low["ok"] is False
    assert any("liteca" in e.lower() and ">= 12" in e for e in liteca_low["errors"])

    # ref2va + enable_dope_ref -> blocked
    ref2va_dope = validator.validate_request(
        {"preset": "std_w4a8", "prompt": "hi", "dit": "w4a8_ref2va", "enable_dope_ref": True},
        allow_overrides=True,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert ref2va_dope["ok"] is False
    assert any("DopeRef" in e and "ref2va" in e for e in ref2va_dope["errors"])

    # num_frames > 124 + auto_vram -> blocked
    long_auto = validator.validate_request(
        {"preset": "long_cap", "prompt": "hi", "num_frames": 243},
        allow_overrides=False,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert long_auto["ok"] is False
    assert any(">124" in e and "pinned_async" in e for e in long_auto["errors"])

    # supports_keyframes=False / supports_ref_image=False -> blocked
    kf_blocked = validator.validate_request(
        {"preset": "no_keyframes_or_ref", "prompt": "hi", "first_frame": str(img)},
        allow_overrides=False,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert kf_blocked["ok"] is False
    assert any("supports_keyframes=false" in e for e in kf_blocked["errors"])

    ref_blocked = validator.validate_request(
        {"preset": "no_keyframes_or_ref", "prompt": "hi", "ref_image": str(img)},
        allow_overrides=False,
        config_path=cfg_path,
        engine_root=engine_root,
        skip_gpu_guard=True,
    )
    assert ref_blocked["ok"] is False
    assert any("supports_ref_image=false" in e for e in ref_blocked["errors"])


def test_select_phase3a_video_vae_is_property_based_not_preset_name():
    # Even with preset='closeup_fullvae_8step', req['vae'] dictates routing.
    path_i8, use_i8, mode_i8 = bs.select_phase3a_video_vae(
        {
            "preset": "closeup_fullvae_8step",
            "vae": "int8_convrot",
            "paths": {"video_vae": "fp16.safetensors", "video_vae_int8": "int8.safetensors"},
        }
    )
    assert (path_i8, use_i8, mode_i8) == ("int8.safetensors", True, "int8_convrot")

    path_fp, use_fp, mode_fp = bs.select_phase3a_video_vae(
        {
            "preset": "fast_w4a8_4step",
            "vae": "full_fp16",
            "paths": {"video_vae": "fp16.safetensors", "video_vae_int8": "int8.safetensors"},
        }
    )
    assert (path_fp, use_fp, mode_fp) == ("fp16.safetensors", False, "full_fp16")
