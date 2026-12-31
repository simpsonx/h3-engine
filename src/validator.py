"""Zero-VRAM pre-flight validator for MiniMax H3 local inference engine.

Strictly avoids importing ``torch`` or allocating any GPU memory. Checks:
- Component registry & preset ``public``/``recipe`` decoupling from ``config/presets.yaml``
  (with backward-compatible fallback for legacy v1 flat presets + ``paths``)
- Public projection whitelist (never leaks ``hardware_defaults`` or ``recipe`` internals)
- ``allow_overrides`` gate: production/MCP defaults to ``False``; offline engineering sweeps
  set ``True`` to merge ``request > preset.recipe > defaults``
- Resolution alignment (multiples of 32) and max pixel area (768x1344)
- MiniMax H3 frame grid (num_frames >= 5 and (num_frames - 5) % 17 == 0)
- Real readable model weight & input media files (blocks Windows .lnk shortcuts
  by both suffix and Shell Link magic bytes 0x4C000000)
- Property-based compatibility guards (large DiT pinned_async fallback/block,
  no-turbo low-steps block, LiteCa min-steps block, ref2va + DopeRef block, >124f guard)
- Hardware mutual-exclusion status via optional external ``gpu_guard.py`` (``H3_GPU_GUARD_PATH`` or ``../tools/gpu_guard.py``)
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import yaml

from src.auto_vram_accel import check_auto_vram_accel_preflight
from src.h3_grid import nearest_valid_frame_count, scaled_resolution

ENGINE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ENGINE_ROOT / "config" / "presets.yaml"
DEFAULT_GPU_GUARD_PATH = Path(
    os.environ.get("H3_GPU_GUARD_PATH") or (ENGINE_ROOT.parent / "tools" / "gpu_guard.py")
)
LNK_MAGIC = b"\x4c\x00\x00\x00"
VALID_COMPILE_MODES = ("auto", "h3_fx_opt", "aot_eager", "cudagraphs", "eager", "inductor")
VALID_REFINE_AUDIO_MODES = ("clean", "consistent")
REFINE_MAX_SCALE = 2.0
REFINE_MAX_STEPS = 8

PUBLIC_PRESET_FIELDS = (
    "description",
    "default_width",
    "default_height",
    "default_frames",
    "max_frames",
    "max_segments",
    "supports_keyframes",
    "supports_ref_image",
)

RESTRICTED_OVERRIDE_KEYS = frozenset(
    {
        "dit",
        "text_encoder",
        "video_vae",
        "audio_vae",
        "vae",
        "turbo_lora",
        "accelerator",
        "steps",
        "flow_shift",
        "audio_flow_shift",
        "cfg_scale",
        "offload_mode",
        "compile_dit",
        "dit_h2d_ring_mode",
        "dit_linear_tail_copy",
        "dit_linear_tail_min_m",
        "dit_linear_tail_bytes",
    }
)


def load_engine_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load ``config/presets.yaml`` (supports both v2 ``components`` and legacy v1 ``paths``)."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Presets config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "presets" not in data:
        raise ValueError(f"Invalid presets config structure in {path}")
    if "components" not in data and "paths" not in data:
        raise ValueError(f"Invalid presets config in {path}: expected 'components' or 'paths'")
    return data


def _extract_preset_views(raw_preset: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a preset entry into sanitized ``public`` and internal ``recipe`` dicts."""
    if "public" in raw_preset or "recipe" in raw_preset:
        pub_raw = raw_preset.get("public") or {}
        rec_raw = raw_preset.get("recipe") or {}
    else:
        pub_raw = raw_preset
        rec_raw = raw_preset

    refine_on = bool(rec_raw.get("refine_enabled", False))
    public = {
        "description": str(pub_raw.get("description", "")),
        "default_width": int(pub_raw.get("default_width", 832)),
        "default_height": int(pub_raw.get("default_height", 480)),
        "default_frames": int(pub_raw.get("default_frames", 124)),
        "max_frames": int(pub_raw.get("max_frames", 124)),
        "max_segments": int(pub_raw.get("max_segments", 1)),
        "supports_keyframes": bool(pub_raw.get("supports_keyframes", not refine_on)),
        "supports_ref_image": bool(pub_raw.get("supports_ref_image", not refine_on)),
    }
    return public, dict(rec_raw)


def resolve_engine_path(raw_path: str | Path, *, root: Path = ENGINE_ROOT) -> Path:
    """Resolve a path relative to the engine root when not absolute."""
    p = Path(raw_path)
    return p if p.is_absolute() else (root / p)


def is_windows_shortcut(path: Path) -> bool:
    """Detect Windows ``.lnk`` shortcuts by extension or 4-byte Shell Link magic."""
    if path.suffix.lower() == ".lnk":
        return True
    try:
        if path.is_file():
            with path.open("rb") as fh:
                return fh.read(4) == LNK_MAGIC
    except OSError:
        return False
    return False


def check_model_file(path: Path, label: str) -> list[str]:
    """Validate that a weight/media file exists, is regular, non-empty, and not ``.lnk``."""
    errors: list[str] = []
    if path.suffix.lower() == ".lnk":
        errors.append(
            f"[{label}] Windows shortcut (.lnk) is not readable by safetensors/mmap: {path}. "
            "Convert to an NTFS HardLink or point to the real file."
        )
        return errors
    if not path.exists():
        errors.append(f"[{label}] File not found: {path}")
        return errors
    if not path.is_file():
        errors.append(f"[{label}] Expected a regular file, got: {path}")
        return errors
    if is_windows_shortcut(path):
        errors.append(
            f"[{label}] File carries Windows Shell Link (.lnk) magic bytes: {path}"
        )
        return errors
    try:
        size = path.stat().st_size
    except OSError as exc:
        errors.append(f"[{label}] Cannot stat file {path}: {exc}")
        return errors
    if size <= 0:
        errors.append(f"[{label}] File is empty (0 bytes): {path}")
    return errors


def check_directory_exists(path: Path, label: str) -> list[str]:
    """Validate that a required directory (e.g. local tokenizer/processor) exists."""
    if not path.exists():
        return [f"[{label}] Directory not found: {path}"]
    if not path.is_dir():
        return [f"[{label}] Expected a directory, got: {path}"]
    return []


def check_gpu_guard(
    gpu_guard_path: Path = DEFAULT_GPU_GUARD_PATH,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Query optional external ``gpu_guard.py`` without touching VRAM.

    Returns ``(ok, errors, snapshot)``.
    """
    if not gpu_guard_path.is_file():
        return True, [], {"skipped": True, "reason": f"gpu_guard not found: {gpu_guard_path}"}

    spec = importlib.util.spec_from_file_location("_videostudio_gpu_guard", str(gpu_guard_path))
    if spec is None or spec.loader is None:
        return False, [f"Failed to load gpu_guard module spec from {gpu_guard_path}"], {}

    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        studio_cfg = mod.load_studio_config()
        snapshot = mod.collect_status(studio_cfg)
    except Exception as exc:
        return False, [f"gpu_guard check failed: {exc}"], {}

    active = snapshot.get("active_engines") or []
    if active:
        return (
            False,
            [
                f"GPU busy (active_engines={active}). Free or stop conflicting engines "
                "via gpu_guard.py before running MiniMax H3."
            ],
            snapshot,
        )
    return True, [], snapshot


def list_presets_summary(config_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return sanitized ``public`` preset summaries only (no recipe/hardware internals)."""
    cfg = load_engine_config(config_path)
    out: list[dict[str, Any]] = []
    for name, raw_preset in cfg["presets"].items():
        public, _ = _extract_preset_views(raw_preset)
        out.append({"name": name, **public})
    return out


def get_preset_detail_dict(
    preset_name: str, *, config_path: Path | str | None = None
) -> dict[str, Any]:
    """Return sanitized ``public`` capability card for a single preset (no recipe/hardware leaks)."""
    cfg = load_engine_config(config_path)
    presets = cfg["presets"]
    if preset_name not in presets:
        raise KeyError(
            f"Unknown preset {preset_name!r}. Available: {sorted(presets.keys())}"
        )
    public, _ = _extract_preset_views(presets[preset_name])
    return {"name": preset_name, **public}


def _resolve_component_entry(
    cfg: dict[str, Any],
    category: str,
    key: str | None,
    *,
    legacy_path_key: str | None = None,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Resolve a named component from ``components.<category>`` or legacy ``paths``.

    Returns ``(resolved_name, entry_dict_or_none, error_or_none)``.
    """
    components = cfg.get("components")
    paths_cfg = cfg.get("paths") or {}

    if isinstance(components, dict) and category in components:
        registry = components[category]
        if not isinstance(registry, dict):
            return None, None, f"Invalid components.{category} registry in presets.yaml"
        if key is None:
            return None, None, f"Missing component selection for '{category}'"
        if key not in registry:
            return (
                None,
                None,
                f"Unknown {category} component {key!r}. Available: {sorted(registry.keys())}",
            )
        entry = registry[key]
        if entry is None:
            return key, None, None
        if isinstance(entry, dict):
            return key, dict(entry), None
        return key, {"path": str(entry)}, None

    # Legacy v1 paths fallback
    lookup_key = key or legacy_path_key or category
    if lookup_key in paths_cfg:
        return lookup_key, {"path": str(paths_cfg[lookup_key])}, None
    if legacy_path_key and legacy_path_key in paths_cfg:
        return legacy_path_key, {"path": str(paths_cfg[legacy_path_key])}, None
    return None, None, f"Missing path/component entry '{lookup_key}' for '{category}' in presets.yaml"


def _resolve_refine(
    request: dict[str, Any],
    recipe: dict[str, Any],
    hw: dict[str, Any],
    *,
    preset_name: str,
    width: int,
    height: int,
    num_frames: int,
    segments: int,
    has_conditions: bool,
    errors: list[str],
) -> dict[str, Any]:
    """Resolve + validate the Stage 4 2nd-pass ("refine") plan. Returns ``{"enabled": False}`` when off."""

    def _pick(key: str, default: Any) -> Any:
        raw = request.get(key)
        return recipe.get(key, default) if raw is None else raw

    def _opt(key: str, cast: Any, default: Any) -> Any:
        raw = _pick(key, default)
        if raw is None:
            return None
        try:
            return cast(raw)
        except (TypeError, ValueError):
            errors.append(f"Invalid {key} value: {raw!r}")
            return default

    if not bool(_pick("refine_enabled", False)):
        return {"enabled": False}

    if not bool(recipe.get("refine_supported", False)):
        errors.append(
            f"Preset {preset_name!r} does not support the Stage 4 2x refine pass "
            "(refine_supported=false); use preset 'refine2x_w4a8_4step'."
        )
    if segments != 1:
        errors.append(f"refine requires segments=1 (prototype), got segments={segments}.")
    if has_conditions:
        errors.append(
            "refine does not support first_frame/last_frame/ref_image conditioning yet "
            "(keyframe/reference anchors would have to be re-encoded at the 2nd-pass resolution)."
        )
    refine_max_frames = int(recipe.get("refine_max_frames", 124))
    if num_frames > refine_max_frames:
        errors.append(
            f"num_frames={num_frames} exceeds refine_max_frames={refine_max_frames} "
            f"for preset {preset_name!r} (2nd-pass token count grows ~2.2x)."
        )

    scale = float(_opt("refine_scale", float, 1.5))
    steps = int(_opt("refine_steps", int, 3))
    shift = float(_opt("refine_shift", float, 3.0))
    strength = float(_opt("refine_strength", float, 0.3))
    final_raw = _opt("refine_final_scale", float, 2.0)
    final_scale = float(final_raw) if final_raw else 0.0
    audio_mode = str(_pick("refine_audio_mode", "clean")).strip().lower()
    vram_limit_override = _opt("refine_vram_limit_gb", float, None)
    resident_override = _opt("refine_offload_resident_gb", float, None)

    sigmas: list[float] | None = None
    raw_sigmas = _pick("refine_sigmas", None)
    if raw_sigmas is not None:
        try:
            sigmas = [float(s) for s in raw_sigmas]
        except (TypeError, ValueError):
            errors.append(f"Invalid refine_sigmas value: {raw_sigmas!r}")
            sigmas = None

    if not (1.0 < scale <= REFINE_MAX_SCALE):
        errors.append(f"refine_scale must be in (1.0, {REFINE_MAX_SCALE}], got {scale}.")
    if not (0 <= steps <= REFINE_MAX_STEPS):
        errors.append(f"refine_steps must be in 0..{REFINE_MAX_STEPS} (0 = pure latent upscale), got {steps}.")
    if shift <= 0.0:
        errors.append(f"refine_shift must be positive, got {shift}.")
    if not (0.0 < strength <= 1.0):
        errors.append(f"refine_strength must be in (0, 1], got {strength}.")
    if final_scale and not (1.0 < final_scale <= REFINE_MAX_SCALE):
        errors.append(f"refine_final_scale must be 0 (off) or in (1.0, {REFINE_MAX_SCALE}], got {final_scale}.")
    if audio_mode not in VALID_REFINE_AUDIO_MODES:
        errors.append(f"Unsupported refine_audio_mode {audio_mode!r}; expected one of {VALID_REFINE_AUDIO_MODES}.")
    if vram_limit_override is not None and vram_limit_override <= 0.0:
        errors.append(f"refine_vram_limit_gb must be positive, got {vram_limit_override}.")
    if resident_override is not None and resident_override < 0.0:
        errors.append(f"refine_offload_resident_gb must be non-negative, got {resident_override}.")
    if sigmas is not None:
        if steps > 0 and len(sigmas) != steps:
            errors.append(f"refine_sigmas has {len(sigmas)} values but refine_steps={steps}.")
        if any(not (0.0 < s <= 1.0) for s in sigmas) or any(a <= b for a, b in zip(sigmas, sigmas[1:])):
            errors.append(f"refine_sigmas must be strictly descending values in (0, 1], got {sigmas}.")

    if steps > 0 and final_scale and final_scale < scale:
        errors.append(f"refine_final_scale={final_scale} must be >= refine_scale={scale}.")

    mid_w, mid_h = scaled_resolution(width, height, scale)
    if steps == 0:
        target_scale = final_scale or scale
        final_w, final_h = scaled_resolution(width, height, target_scale)
        mid_w, mid_h = final_w, final_h
    else:
        final_w, final_h = scaled_resolution(width, height, final_scale) if final_scale else (mid_w, mid_h)
        max_area = int(hw.get("refine_max_area_px", hw.get("max_area_px", 768 * 1344)))
        if mid_w * mid_h > max_area:
            errors.append(
                f"2nd-pass resolution {mid_w}x{mid_h} ({mid_w * mid_h} px) exceeds max area {max_area} px "
                f"(base {width}x{height} * refine_scale {scale})."
            )
    max_final_area = int(hw.get("max_final_area_px", 1664 * 960))
    if final_w * final_h > max_final_area:
        errors.append(
            f"Final output {final_w}x{final_h} ({final_w * final_h} px) exceeds max_final_area_px={max_final_area}."
        )

    return {
        "enabled": True,
        "scale": scale,
        "steps": steps,
        "shift": shift,
        "strength": strength,
        "sigmas": sigmas,
        "final_scale": final_scale,
        "audio_mode": audio_mode,
        "mid_width": mid_w,
        "mid_height": mid_h,
        "final_width": final_w,
        "final_height": final_h,
        "vram_limit_gb": vram_limit_override,
        "offload_resident_gb": resident_override,
    }


def validate_request(
    request: dict[str, Any],
    *,
    allow_overrides: bool = False,
    config_path: Path | str | None = None,
    engine_root: Path | None = None,
    skip_gpu_guard: bool = False,
) -> dict[str, Any]:
    """Validate a generation request with zero VRAM usage.

    Returns ``{"ok": bool, "errors": list[str], "warnings": list[str], "normalized": dict}``.
    """
    root = engine_root if engine_root is not None else ENGINE_ROOT
    errors: list[str] = []
    warnings: list[str] = []

    try:
        cfg = load_engine_config(config_path)
    except Exception as exc:
        return {"ok": False, "errors": [str(exc)], "warnings": warnings, "normalized": {}}

    hw = cfg.get("hardware_defaults", {})
    presets = cfg.get("presets", {})

    preset_name = request.get("preset") or "prod_8step_v12_768p"
    if preset_name not in presets:
        errors.append(f"Unknown preset {preset_name!r}. Available: {sorted(presets.keys())}")
        return {"ok": False, "errors": errors, "warnings": warnings, "normalized": {}}

    public, recipe = _extract_preset_views(presets[preset_name])

    # Enforce production override gate
    if not allow_overrides:
        forbidden = sorted(k for k in RESTRICTED_OVERRIDE_KEYS if k in request)
        for k in forbidden:
            errors.append(
                f"Override field {k!r} is not allowed when allow_overrides=False."
            )

    def _override(key: str, default: Any = None) -> Any:
        if allow_overrides and key in request:
            return request[key]
        return recipe.get(key, default)

    # Prompt
    prompt = str(request.get("prompt") or "").strip()
    if not prompt:
        errors.append("Field 'prompt' must be a non-empty string.")

    # Resolution
    mult = int(hw.get("resolution_multiple", 32))
    max_area = int(hw.get("max_area_px", 768 * 1344))
    width = int(request.get("width", public["default_width"]))
    height = int(request.get("height", public["default_height"]))

    if width <= 0 or height <= 0:
        errors.append(f"Resolution must be positive, got {width}x{height}.")
    else:
        if width % mult != 0:
            errors.append(
                f"Width {width} must be a multiple of {mult} "
                f"(nearest: {max(mult, round(width / mult) * mult)})."
            )
        if height % mult != 0:
            errors.append(
                f"Height {height} must be a multiple of {mult} "
                f"(nearest: {max(mult, round(height / mult) * mult)})."
            )
        if width * height > max_area:
            errors.append(
                f"Resolution {width}x{height} ({width * height} px) exceeds "
                f"max allowed area {max_area} px (768x1344)."
            )

    # Frame count (17k + 5)
    num_frames = int(request.get("num_frames", public["default_frames"]))
    max_frames = int(public["max_frames"])
    if num_frames < 5 or (num_frames - 5) % 17 != 0:
        suggested = nearest_valid_frame_count(num_frames)
        errors.append(
            f"num_frames={num_frames} is invalid for MiniMax H3 (must satisfy 17k+5 >= 5). "
            f"Nearest valid value: {suggested}."
        )
    elif num_frames > max_frames:
        errors.append(
            f"num_frames={num_frames} exceeds preset {preset_name!r} max_frames={max_frames}."
        )

    # Segments
    segments = int(request.get("segments", 1))
    max_segments = int(public["max_segments"])
    if segments < 1 or segments > max_segments:
        errors.append(
            f"segments={segments} out of range for preset {preset_name!r} (allowed: 1..{max_segments})."
        )

    # Seed
    seed = int(request.get("seed", 42))

    # DopeRef toggle
    req_dope = request.get("enable_dope_ref")
    enable_dope_ref = (
        bool(recipe.get("enable_dope_ref", False))
        if req_dope is None
        else bool(req_dope)
    )
    dope_ref_strength = float(
        request.get("dope_ref_strength", recipe.get("dope_ref_strength", 1.0 if enable_dope_ref else 0.0))
    )
    if enable_dope_ref and dope_ref_strength <= 0.0:
        dope_ref_strength = 1.0

    # Input media files & public capability checks
    first_frame = request.get("first_frame")
    last_frame = request.get("last_frame")
    ref_image = request.get("ref_image")
    has_first = first_frame is not None and str(first_frame).strip() != ""
    has_last = last_frame is not None and str(last_frame).strip() != ""
    has_ref = ref_image is not None and str(ref_image).strip() != ""
    for field_name, val in (
        ("first_frame", first_frame),
        ("last_frame", last_frame),
        ("ref_image", ref_image),
    ):
        if val is not None and str(val).strip() != "":
            fp = Path(str(val))
            errors.extend(check_model_file(fp, field_name))

    if (has_first or has_last) and not public["supports_keyframes"] and not recipe.get("refine_enabled", False):
        errors.append(
            f"Preset {preset_name!r} does not support first_frame/last_frame conditioning "
            "(supports_keyframes=false)."
        )
    if has_ref and not public["supports_ref_image"] and not recipe.get("refine_enabled", False):
        errors.append(
            f"Preset {preset_name!r} does not support ref_image conditioning "
            "(supports_ref_image=false)."
        )

    # --- Resolve named components (request > preset.recipe > defaults) ---
    dit_key = str(_override("dit", "dit") or "dit")
    te_key = str(_override("text_encoder", "text_encoder") or "text_encoder")
    avae_key = str(_override("audio_vae", "audio_vae") or "audio_vae")
    proc_key = str(recipe.get("processor", "processor"))

    dit_name, dit_comp, dit_err = _resolve_component_entry(cfg, "dit", dit_key, legacy_path_key="dit")
    te_name, te_comp, te_err = _resolve_component_entry(
        cfg, "text_encoder", te_key, legacy_path_key="text_encoder"
    )
    avae_name, avae_comp, avae_err = _resolve_component_entry(
        cfg, "audio_vae", avae_key, legacy_path_key="audio_vae"
    )
    _, proc_comp, proc_err = _resolve_component_entry(
        cfg, "processor", proc_key, legacy_path_key="processor"
    )

    # Video VAE: Phase 0 always needs full_fp16; Phase 3A uses selected video_vae component
    if allow_overrides and "video_vae" in request:
        raw_vvae_key = request["video_vae"]
    elif allow_overrides and "vae" in request:
        raw_vvae_key = request["vae"]
    else:
        raw_vvae_key = recipe.get("video_vae") or recipe.get("vae", "full_fp16")
    vvae_key = str(raw_vvae_key or "full_fp16")

    components = cfg.get("components")
    if isinstance(components, dict) and "video_vae" in components:
        _, vvae_fp16_comp, vvae_fp16_err = _resolve_component_entry(cfg, "video_vae", "full_fp16")
        vvae_sel_name, vvae_sel_comp, vvae_sel_err = _resolve_component_entry(cfg, "video_vae", vvae_key)
    else:
        _, vvae_fp16_comp, vvae_fp16_err = _resolve_component_entry(
            cfg, "video_vae", "video_vae", legacy_path_key="video_vae"
        )
        if vvae_key not in ("full_fp16", "int8_convrot"):
            vvae_sel_name, vvae_sel_comp, vvae_sel_err = (
                None,
                None,
                f"Unsupported vae mode {vvae_key!r} in preset {preset_name!r}; expected 'full_fp16' or 'int8_convrot'.",
            )
        elif vvae_key == "int8_convrot":
            vvae_sel_name, vvae_sel_comp, vvae_sel_err = _resolve_component_entry(
                cfg, "video_vae", "video_vae_int8", legacy_path_key="video_vae_int8"
            )
            if vvae_sel_comp is not None:
                vvae_sel_comp["quantize_int8"] = True
            vvae_sel_name = "int8_convrot"
        else:
            vvae_sel_name, vvae_sel_comp, vvae_sel_err = "full_fp16", vvae_fp16_comp, None
            if vvae_sel_comp is not None:
                vvae_sel_comp = {**vvae_sel_comp, "quantize_int8": False}

    for err in (dit_err, te_err, avae_err, proc_err, vvae_fp16_err, vvae_sel_err):
        if err:
            errors.append(err)

    def _resolve_and_check(comp: dict[str, Any] | None, label: str, *, is_dir: bool = False) -> Path | None:
        if not comp or not comp.get("path"):
            return None
        p = resolve_engine_path(comp["path"], root=root)
        if is_dir:
            errors.extend(check_directory_exists(p, label))
        else:
            errors.extend(check_model_file(p, label))
        return p

    dit_path = _resolve_and_check(dit_comp, "dit")
    te_path = _resolve_and_check(te_comp, "text_encoder")
    vvae_path = _resolve_and_check(vvae_fp16_comp, "video_vae")
    avae_path = _resolve_and_check(avae_comp, "audio_vae")
    proc_path = _resolve_and_check(proc_comp, "processor", is_dir=True)

    use_int8_vae = bool(vvae_sel_comp.get("quantize_int8", False)) if vvae_sel_comp else False
    vae_mode = "int8_convrot" if use_int8_vae else "full_fp16"
    vvae_int8_path = _resolve_and_check(vvae_sel_comp, "video_vae_int8") if use_int8_vae else None

    # Turbo LoRA ("none" or None disables Turbo LoRA)
    raw_turbo = _override("turbo_lora", None)
    turbo_name = "none"
    turbo_comp: dict[str, Any] | None = None
    turbo_path: Path | None = None
    if raw_turbo is not None and str(raw_turbo).strip().lower() not in ("", "none"):
        t_key = str(raw_turbo).strip()
        t_name, t_comp, t_err = _resolve_component_entry(cfg, "turbo_lora", t_key)
        if t_err:
            errors.append(t_err)
        elif t_comp is not None:
            turbo_name = t_name or t_key
            turbo_comp = t_comp
            turbo_path = _resolve_and_check(t_comp, "turbo_lora")

    # Accelerator component
    raw_acc = _override("accelerator", "none")
    accelerator_name = "none"
    accelerator_spec: dict[str, Any] = {"type": "none"}
    if raw_acc is None or (isinstance(raw_acc, str) and raw_acc.strip().lower() in ("", "none")):
        accelerator_name = "none"
        accelerator_spec = {"type": "none"}
    elif isinstance(raw_acc, dict):
        accelerator_spec = dict(raw_acc)
        accelerator_name = str(accelerator_spec.get("type", "custom"))
    elif isinstance(raw_acc, str):
        acc_key = raw_acc.strip()
        if isinstance(components, dict) and "accelerator" in components:
            a_name, a_comp, a_err = _resolve_component_entry(cfg, "accelerator", acc_key)
            if a_err:
                errors.append(a_err)
            elif a_comp is not None:
                accelerator_name = a_name or acc_key
                accelerator_spec = a_comp
        else:
            accelerator_name = acc_key
            accelerator_spec = {"type": acc_key}
    else:
        errors.append(f"Invalid accelerator value: {raw_acc!r}")

    # DopeRef LoRA
    dope_path: Path | None = None
    if enable_dope_ref:
        dope_key = str(recipe.get("dope_ref_lora", "default"))
        _, dope_comp, dope_err = _resolve_component_entry(
            cfg, "dope_ref_lora", dope_key, legacy_path_key="dope_ref_lora"
        )
        if dope_err:
            errors.append(dope_err)
        else:
            dope_path = _resolve_and_check(dope_comp, "dope_ref_lora")

        is_ref2va = (
            (dit_comp is not None and str(dit_comp.get("family", "")).lower() == "ref2va")
            or (dit_path is not None and "ref2va" in dit_path.name.lower())
        )
        if is_ref2va:
            errors.append(
                f"Refusing to enable DopeRef on ref2va base checkpoint ({dit_path.name if dit_path else dit_name}); "
                "DopeRef is a delta patch for fl2va and would double-apply Ref2VA weights."
            )

    is_fl2va = (
        (dit_comp is not None and str(dit_comp.get("family", "")).lower() == "fl2va")
        or (dit_path is not None and "fl2va" in dit_path.name.lower())
    )
    if ref_image and not enable_dope_ref and is_fl2va:
        warnings.append(
            "ref_image provided with FL2VA base and enable_dope_ref=False; "
            "consider using preset 'ref_dope_8step_v12_768p' or enable_dope_ref=True."
        )

    # GPU mutual-exclusion check
    gpu_status: dict[str, Any] = {}
    if not skip_gpu_guard:
        guard_ok, guard_errors, gpu_status = check_gpu_guard()
        if not guard_ok:
            errors.extend(guard_errors)

    # Sampling hyperparameters (request > preset.recipe > defaults)
    def _parse_num(key: str, cast: type, default: Any, *, allow_request_always: bool = False) -> Any:
        if (allow_overrides or allow_request_always) and request.get(key) is not None:
            raw_val = request[key]
        else:
            raw_val = recipe.get(key, default)
        try:
            return cast(raw_val)
        except (TypeError, ValueError):
            errors.append(f"Invalid {key} value: {raw_val!r}")
            return default

    default_steps = int(turbo_comp.get("default_steps", 8)) if turbo_comp else 8
    default_shift = float(turbo_comp.get("default_shift", 8.0)) if turbo_comp else 8.0
    steps = int(_parse_num("steps", int, default_steps))
    flow_shift = float(_parse_num("flow_shift", float, default_shift))
    audio_flow_shift = float(_parse_num("audio_flow_shift", float, 3.0))
    cfg_scale = float(_parse_num("cfg_scale", float, 1.0))

    if steps <= 0:
        errors.append(f"steps must be positive, got {steps}.")
    if flow_shift <= 0.0:
        errors.append(f"flow_shift must be positive, got {flow_shift}.")
    if audio_flow_shift <= 0.0:
        errors.append(f"audio_flow_shift must be positive, got {audio_flow_shift}.")
    if cfg_scale <= 0.0:
        errors.append(f"cfg_scale must be positive, got {cfg_scale}.")

    # Property guard: no Turbo LoRA + <= 8 steps
    if turbo_path is None and steps <= 8:
        errors.append(
            f"Refusing turbo_lora='none' with steps={steps} (<= 8): "
            "without a Turbo LoRA, sampling requires steps > 8."
        )

    # Property guard: LiteCa requires >= 12 steps
    if str(accelerator_spec.get("type", "none")).lower() == "liteca" and steps < 12:
        errors.append(
            f"Accelerator 'liteca' requires steps >= 12 (got steps={steps})."
        )

    # Optional vram_limit_gb
    vram_limit_gb = float(
        _parse_num(
            "vram_limit_gb",
            float,
            float(recipe.get("vram_limit_gb", hw.get("vram_limit_gb", 12.0))),
            allow_request_always=True,
        )
    )
    if vram_limit_gb <= 0.0:
        errors.append(f"vram_limit_gb must be positive, got {vram_limit_gb}.")

    # Optional pin_memory
    raw_pin_memory = request.get("pin_memory")
    pin_memory = (
        bool(recipe.get("pin_memory", hw.get("pin_memory", False)))
        if raw_pin_memory is None
        else bool(raw_pin_memory)
    )

    # Optional cond_timestep
    cond_timestep = float(
        _parse_num("cond_timestep", float, float(recipe.get("cond_timestep", 0.999)), allow_request_always=True)
    )
    if not (0.0 <= cond_timestep <= 1.0):
        errors.append(f"cond_timestep must be in [0.0, 1.0], got {cond_timestep}.")

    # Optional turbo_lora_strength
    turbo_lora_strength = float(
        _parse_num(
            "turbo_lora_strength",
            float,
            float(recipe.get("turbo_lora_strength", 1.0)),
            allow_request_always=True,
        )
    )
    if turbo_lora_strength < 0.0:
        errors.append(f"turbo_lora_strength must be non-negative, got {turbo_lora_strength}.")

    # Phase 2 offload_mode & offload_resident_gb
    explicit_offload = allow_overrides and ("offload_mode" in request) and (request["offload_mode"] is not None)
    offload_mode = str(
        request["offload_mode"] if explicit_offload else recipe.get("offload_mode", "auto_vram")
    )
    if offload_mode not in ("auto_vram", "pinned_async"):
        errors.append(
            f"Unsupported offload_mode {offload_mode!r}; expected 'auto_vram' or 'pinned_async'."
        )

    offload_resident_gb = float(
        _parse_num(
            "offload_resident_gb",
            float,
            float(recipe.get("offload_resident_gb", 2.5)),
            allow_request_always=True,
        )
    )
    if offload_resident_gb < 0.0:
        errors.append(f"offload_resident_gb must be non-negative, got {offload_resident_gb}.")

    # Property guard: large DiT (> 14.5 GiB) with pinned_async
    dit_size_gb = 0.0
    if dit_comp is not None and dit_comp.get("size_gb") is not None:
        try:
            dit_size_gb = float(dit_comp["size_gb"])
        except (TypeError, ValueError):
            dit_size_gb = 0.0
    if dit_size_gb <= 0.0 and dit_path is not None and dit_path.is_file():
        try:
            dit_size_gb = dit_path.stat().st_size / (1024 ** 3)
        except OSError:
            dit_size_gb = 0.0

    if offload_mode == "pinned_async" and dit_size_gb > 14.5:
        if explicit_offload:
            errors.append(
                f"Refusing offload_mode='pinned_async' for large DiT checkpoint {dit_name or dit_path} "
                f"({dit_size_gb:.2f} GiB > 14.5 GiB limit on 32 GiB host RAM). "
                "Use offload_mode='auto_vram' for full-size HQ checkpoints."
            )
        else:
            offload_mode = "auto_vram"
            warnings.append(
                f"DiT checkpoint {dit_name or dit_path} ({dit_size_gb:.2f} GiB > 14.5 GiB) "
                "cannot use offload_mode='pinned_async'; auto-falling back to 'auto_vram'."
            )

    # Safety guardrail: single-segment >124f (e.g. 243f) requires pinned_async lightweight offload
    if num_frames > 124 and offload_mode != "pinned_async":
        errors.append(
            f"num_frames={num_frames} (>124) requires offload_mode='pinned_async' "
            f"(got {offload_mode!r}) to prevent WDDM VRAM cliff overflow."
        )

    # Stage 3 Phase 2 torch.compile controls
    if allow_overrides and request.get("compile_dit") is not None:
        compile_dit = bool(request["compile_dit"])
    else:
        compile_dit = bool(recipe.get("compile_dit", False))
    compile_mode = str(request.get("compile_mode") or recipe.get("compile_mode", "auto")).strip().lower()
    if compile_mode not in VALID_COMPILE_MODES:
        errors.append(
            f"Unsupported compile_mode {compile_mode!r}; expected one of {VALID_COMPILE_MODES}."
        )

    # 20G auto_vram bounded ring + trailing tiny D2D copy controls (internal recipe only unless allow_overrides=True)
    if allow_overrides and request.get("dit_h2d_ring_mode") is not None:
        dit_h2d_ring_mode = str(request["dit_h2d_ring_mode"]).strip().lower()
    else:
        dit_h2d_ring_mode = str(recipe.get("dit_h2d_ring_mode", "none")).strip().lower()
    if allow_overrides and request.get("dit_linear_tail_copy") is not None:
        dit_linear_tail_copy = bool(request["dit_linear_tail_copy"])
    else:
        dit_linear_tail_copy = bool(recipe.get("dit_linear_tail_copy", False))
    dit_linear_tail_min_m = int(
        _parse_num("dit_linear_tail_min_m", int, int(recipe.get("dit_linear_tail_min_m", 1024)))
    )
    dit_linear_tail_bytes = int(
        _parse_num("dit_linear_tail_bytes", int, int(recipe.get("dit_linear_tail_bytes", 4096)))
    )

    # P3 automatic freeze-tail trimming controls
    raw_auto_trim = request.get("auto_trim_freeze_tail")
    auto_trim_freeze_tail = (
        bool(recipe.get("auto_trim_freeze_tail", True))
        if raw_auto_trim is None
        else bool(raw_auto_trim)
    )
    freeze_tail_hold = int(
        _parse_num(
            "freeze_tail_hold",
            int,
            int(recipe.get("freeze_tail_hold", 12)),
            allow_request_always=True,
        )
    )
    if freeze_tail_hold < 2:
        errors.append(f"freeze_tail_hold must be >= 2, got {freeze_tail_hold}.")

    freeze_tail_safety_margin = int(
        _parse_num(
            "freeze_tail_safety_margin",
            int,
            int(recipe.get("freeze_tail_safety_margin", 3)),
            allow_request_always=True,
        )
    )
    if freeze_tail_safety_margin < 0:
        errors.append(f"freeze_tail_safety_margin must be >= 0, got {freeze_tail_safety_margin}.")

    # Stage 4: optional 2x refine
    refine = _resolve_refine(
        request,
        recipe,
        hw,
        preset_name=preset_name,
        width=width,
        height=height,
        num_frames=num_frames,
        segments=segments,
        has_conditions=any(str(v or "").strip() != "" for v in (first_frame, last_frame, ref_image)),
        errors=errors,
    )
    upscaler_path: Path | None = None
    if refine["enabled"]:
        up_key = str(recipe.get("latent_upscaler", "v1_fp16"))
        _, up_comp, up_err = _resolve_component_entry(
            cfg, "latent_upscaler", up_key, legacy_path_key="latent_upscaler"
        )
        if up_err:
            errors.append(up_err)
        else:
            upscaler_path = _resolve_and_check(up_comp, "latent_upscaler")
    out_width = int(refine["final_width"]) if refine["enabled"] else width
    out_height = int(refine["final_height"]) if refine["enabled"] else height

    # Explicit zero-VRAM preflight guard for 20G auto_vram 64 GiB acceleration
    errors.extend(
        check_auto_vram_accel_preflight(
            preset_name=preset_name,
            ring_mode=dit_h2d_ring_mode,
            tail_copy=dit_linear_tail_copy,
            tail_min_m=dit_linear_tail_min_m,
            tail_bytes=dit_linear_tail_bytes,
            dit_name=dit_name,
            offload_mode=offload_mode,
            compile_dit=compile_dit,
            enable_dope_ref=enable_dope_ref,
            refine_enabled=bool(refine["enabled"]),
            vram_limit_gb=vram_limit_gb,
            pin_memory=pin_memory,
            width=width,
            height=height,
            num_frames=num_frames,
            segments=segments,
            has_conditions=(has_first or has_last or has_ref),
        )
    )

    passthrough_defaults: dict[str, tuple[type, Any]] = {
        "context_frames": (int, 39),
        "audio_tail_carryover": (str, "Full Previous Tail"),
        "audio_feather_ticks": (int, 0),
        "audio_halo_core_ticks": (int, 256),
        "audio_halo_ticks": (int, 32),
        "tiled_decode": (bool, True),
        "tile_size": (int, 256),
        "tile_overlap": (int, 64),
    }

    resolved_recipe = {
        "dit": dit_name,
        "text_encoder": te_name,
        "video_vae": vvae_sel_name or vae_mode,
        "audio_vae": avae_name,
        "turbo_lora": turbo_name,
        "turbo_lora_strength": turbo_lora_strength if turbo_path is not None else 0.0,
        "accelerator": accelerator_name,
        "steps": steps,
        "flow_shift": flow_shift,
        "audio_flow_shift": audio_flow_shift,
        "cfg_scale": cfg_scale,
        "vram_limit_gb": vram_limit_gb,
        "offload_mode": offload_mode,
        "offload_resident_gb": offload_resident_gb,
        "compile_dit": compile_dit,
        "compile_mode": compile_mode,
        "dit_h2d_ring_mode": dit_h2d_ring_mode,
        "dit_linear_tail_copy": dit_linear_tail_copy,
        "dit_linear_tail_min_m": dit_linear_tail_min_m,
        "dit_linear_tail_bytes": dit_linear_tail_bytes,
        "enable_dope_ref": enable_dope_ref,
        "dope_ref_strength": dope_ref_strength if enable_dope_ref else 0.0,
    }

    normalized = {
        "preset": preset_name,
        "prompt": prompt,
        "width": width,
        "height": height,
        "out_width": out_width,
        "out_height": out_height,
        "refine": refine,
        "num_frames": num_frames,
        "seed": seed,
        "segments": segments,
        "vram_limit_gb": vram_limit_gb,
        "offload_mode": offload_mode,
        "offload_resident_gb": offload_resident_gb,
        "compile_dit": compile_dit,
        "compile_mode": compile_mode,
        "dit_h2d_ring_mode": dit_h2d_ring_mode,
        "dit_linear_tail_copy": dit_linear_tail_copy,
        "dit_linear_tail_min_m": dit_linear_tail_min_m,
        "dit_linear_tail_bytes": dit_linear_tail_bytes,
        "auto_trim_freeze_tail": auto_trim_freeze_tail,
        "freeze_tail_hold": freeze_tail_hold,
        "freeze_tail_safety_margin": freeze_tail_safety_margin,
        "pin_memory": pin_memory,
        "cond_timestep": cond_timestep,
        "turbo_lora_strength": turbo_lora_strength if turbo_path is not None else 0.0,
        "steps": steps,
        "flow_shift": flow_shift,
        "audio_flow_shift": audio_flow_shift,
        "cfg_scale": cfg_scale,
        "vae": vae_mode,
        "accelerator": accelerator_spec,
        "resolved_recipe": resolved_recipe,
        "fps": int(hw.get("fps", 24)),
        "audio_sample_rate": int(hw.get("audio_sample_rate", 32000)),
        "enable_dope_ref": enable_dope_ref,
        "dope_ref_strength": dope_ref_strength if enable_dope_ref else 0.0,
        **{k: cast(recipe.get(k, default)) for k, (cast, default) in passthrough_defaults.items()},
        "first_frame": str(first_frame) if first_frame else None,
        "last_frame": str(last_frame) if last_frame else None,
        "ref_image": str(ref_image) if ref_image else None,
        "paths": {
            "dit": str(dit_path) if dit_path else None,
            "text_encoder": str(te_path) if te_path else None,
            "video_vae": str(vvae_path) if vvae_path else None,
            "video_vae_int8": str(vvae_int8_path) if vvae_int8_path else None,
            "audio_vae": str(avae_path) if avae_path else None,
            "processor": str(proc_path) if proc_path else None,
            "turbo_lora": str(turbo_path) if turbo_path else None,
            "dope_ref_lora": str(dope_path) if dope_path else None,
            "latent_upscaler": str(upscaler_path) if upscaler_path else None,
        },
        "gpu_guard": {"checked": not skip_gpu_guard, "active_engines": gpu_status.get("active_engines", [])},
    }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "normalized": normalized,
    }


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_GPU_GUARD_PATH",
    "ENGINE_ROOT",
    "PUBLIC_PRESET_FIELDS",
    "RESTRICTED_OVERRIDE_KEYS",
    "check_gpu_guard",
    "check_model_file",
    "get_preset_detail_dict",
    "is_windows_shortcut",
    "list_presets_summary",
    "load_engine_config",
    "nearest_valid_frame_count",
    "resolve_engine_path",
    "validate_request",
]
