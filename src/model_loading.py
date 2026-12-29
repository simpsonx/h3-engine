"""Checkpoint loading and VRAM configuration for H3 video, audio and DiT models."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from src.w4a8_quant import (
    W4A8_QUANT_METHOD,
    assert_native_hip_w4a8,
    inspect_w4a8_checkpoint,
    register_w4a8_quant_backend,
)


def vram_config(dtype: torch.dtype, offload: str = "cpu") -> dict[str, Any]:
    """Build DiffSynth VRAM management config for a given compute dtype and offload target."""
    offload_val: Any = "disk" if offload == "disk" else dtype
    return {
        "offload_dtype": offload_val,
        "offload_device": offload,
        "onload_dtype": offload_val,
        "onload_device": offload,
        "preparing_dtype": dtype,
        "preparing_device": "cuda",
        "computation_dtype": dtype,
        "computation_device": "cuda",
    }


def load_comfy_vae(
    vae_kind: str,
    path: str | Path,
    vram_config: dict[str, Any],
    *,
    vram_limit: float | None = None,
    quantize_int8: bool = False,
):
    """Load Comfy-Org repacked MiniMax H3 Video/Audio VAE into DiffSynth's VRAM manager.

    Comfy-Org safetensors append ``latents_mean`` / ``latents_std`` keys which alter
    DiffSynth's ``model_hash`` auto-detection and are unexpected by ``load_state_dict``.
    We apply DiffSynth's official state-dict converter, drop those two stats keys, and
    call ``ModelPool.load_model_file`` directly without modifying ``third_party/``.
    """
    from diffsynth.models.model_loader import ModelPool, QuantizeConfig
    from diffsynth.utils.state_dict_converters.minimax_h3_audio_vae import (
        MiniMaxH3AudioVAEStateDictConverter,
    )
    from diffsynth.utils.state_dict_converters.minimax_h3_video_vae import (
        MiniMaxH3VideoVAEStateDictConverter,
    )

    p = Path(path)
    raw: dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    # Drop Comfy-Org metadata stat tensors not registered as parameters in DiffSynth
    raw.pop("latents_mean", None)
    raw.pop("latents_std", None)

    quant_cfg = None
    if vae_kind == "video":
        converted = MiniMaxH3VideoVAEStateDictConverter(raw)
        del raw
        cfg = {
            "model_name": "minimax_h3_video_vae",
            "model_class": "diffsynth.models.minimax_h3_video_vae.MiniMaxH3VideoVAE",
        }
        if quantize_int8:
            quant_cfg = QuantizeConfig(
                method="comfy_kitchen_int8_w8a8",
                load_prequantized=True,
                exclude_modules=["decoder.x_embedder", "decoder.proj_out"],
            )
    elif vae_kind == "audio":
        converted = MiniMaxH3AudioVAEStateDictConverter(raw)
        del raw
        # Comfy-Org repacked audio VAE fuses weight_norm (weight_g, weight_v) into .weight.
        # Decompose any fused 3D conv weights back to exact (weight_g, weight_v) pairs expected
        # by DiffSynth's WeightNormedConv1d / WeightNormedConvTranspose1d.
        from diffsynth.models.minimax_h3_audio_vae import (
            MiniMaxH3AudioVAE,
            WeightNormedConv1d,
            WeightNormedConvTranspose1d,
        )

        with torch.device("meta"):
            _probe = MiniMaxH3AudioVAE()
            wn_prefixes = {
                name
                for name, mod in _probe.named_modules()
                if isinstance(mod, (WeightNormedConv1d, WeightNormedConvTranspose1d))
            }
            del _probe

        rebuilt: dict[str, torch.Tensor] = {}
        for k, v in converted.items():
            if k.endswith(".weight"):
                pfx = k[: -len(".weight")]
                if pfx in wn_prefixes and f"{pfx}.weight_g" not in converted and v.ndim == 3:
                    vf = v.float()
                    norm = torch.norm(vf, dim=(1, 2), keepdim=True)
                    rebuilt[f"{pfx}.weight_g"] = norm.to(v.dtype)
                    rebuilt[f"{pfx}.weight_v"] = torch.where(norm > 0, vf, torch.ones_like(vf)).to(v.dtype)
                    continue
            rebuilt[k] = v
        converted.clear()
        del converted
        converted = rebuilt

        cfg = {
            "model_name": "minimax_h3_audio_vae",
            "model_class": "diffsynth.models.minimax_h3_audio_vae.MiniMaxH3AudioVAE",
        }
    else:
        del raw
        raise ValueError(f"Unknown vae_kind: {vae_kind!r}")

    pool = ModelPool()
    model = pool.load_model_file(
        cfg,
        str(p),
        vram_config,
        vram_limit=vram_limit,
        state_dict=converted,
        quantize=quant_cfg,
    )
    converted.clear()
    del converted, pool
    gc.collect()
    return model


def load_w4a8_dit(
    path: str | Path,
    vram_config: dict[str, Any],
    *,
    vram_limit: float | None = None,
):
    """Load ``minimax_h3_fl2va_pruned_w4a8_mixed.safetensors`` with strict native HIP W4A8."""
    assert_native_hip_w4a8()
    register_w4a8_quant_backend()

    from diffsynth.models.minimax_h3_dit_comfy import MiniMaxH3DiTComfyPruned
    from diffsynth.models.model_loader import ModelPool, QuantizeConfig

    p = Path(path)
    meta = inspect_w4a8_checkpoint(p)
    if not meta["is_w4a8"]:
        raise ValueError(f"Checkpoint does not contain asym_w4a8_int8 metadata: {p}")

    with torch.device("meta"):
        probe = MiniMaxH3DiTComfyPruned()
        exclude_modules = [
            name
            for name, mod in probe.named_modules()
            if isinstance(mod, torch.nn.Linear) and name not in meta["layers"]
        ]
        del probe

    cfg = {
        "model_name": "minimax_h3_dit",
        "model_class": "diffsynth.models.minimax_h3_dit_comfy.MiniMaxH3DiTComfyPruned",
    }
    qcfg = QuantizeConfig(
        method=W4A8_QUANT_METHOD,
        load_prequantized=True,
        exclude_modules=exclude_modules,
        backend_config_kwargs={
            "group_size": meta["group_size"],
            "convrot_groupsize": meta["convrot_groupsize"],
        },
    )
    pool = ModelPool()
    dit = pool.load_model_file(
        cfg,
        str(p),
        vram_config,
        vram_limit=vram_limit,
        quantize=qcfg,
    )
    del pool
    gc.collect()
    return dit
