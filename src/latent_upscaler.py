"""MiniMax H3 latent-space 3D-conv upscaler (port of ComfyUI ``comfy/ldm/minimax/latent_upscaler.py``).

Pure-PyTorch port (no ``comfy`` / ``comfy_kitchen`` dependency, no cuDNN / MIOpen requirement
beyond what ``torch.nn.functional.conv3d`` already does):

- ``comfy_kitchen.group_norm_stats3d`` / ``group_norm_silu_pad3d`` -> slab-wise fp32 clip-wide
  GroupNorm statistics + fused affine/SiLU (``_clip_stats`` / ``_norm_silu``).
- ``comfy.ops.cast_bias_weight`` -> plain ``nn.Conv3d`` / ``nn.Linear`` / ``nn.GroupNorm`` parameters.
- ``SLAB = 16`` temporal slabbing is preserved: GroupNorm statistics stay *clip-wide*, so slabbing is
  numerically exact and only bounds the transient conv/activation memory.

The model consumes the *normalized* H3 video latent ``[B, 24, T, H, W]`` produced by the DiT sampler
(same space DiffSynth's ``Pipeline`` keeps while denoising) and returns the same at ``size = (T, H', W')``.
Internally it re-normalizes once more with ``LATENTS_MEAN/STD`` (the checkpoint was trained that way).

Lifecycle discipline: use :func:`load_latent_upscaler` (context manager) or call
:func:`release_latent_upscaler` explicitly. Both sever every parameter, run ``gc.collect()``,
``torch.cuda.synchronize()`` and ``torch.cuda.empty_cache()`` so VRAM/RAM is handed back immediately.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

logger = logging.getLogger("h3_engine.latent_upscaler")

SLAB = 16  # latent frames per slab; GroupNorm statistics stay clip-wide, so slabbing is exact
DEFAULT_COL_BUDGET_GB = 1.5  # soft cap on the vol2col workspace of one conv3d slab (cudnn disabled path)

# Same constants as ComfyUI ``comfy/ldm/minimax/vae.py`` (H3 video VAE latent statistics).
LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)
LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)


def _slabs(t: int, halo: int, slab: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(t0, t1, a, b)``: output slab ``[t0, t1)`` and the halo-extended input range ``[a, b)``."""
    for t0 in range(0, t, slab):
        t1 = min(t0 + slab, t)
        yield t0, t1, max(t0 - halo, 0), min(t1 + halo, t)


def auto_slab(
    channels: int,
    height: int,
    width: int,
    *,
    itemsize: int = 2,
    budget_gb: float = DEFAULT_COL_BUDGET_GB,
    max_slab: int = SLAB,
    min_slab: int = 4,
) -> int:
    """Pick the temporal slab so the 3x3x3 vol2col workspace of one conv stays below ``budget_gb``."""
    per_frame = channels * 27 * height * width * itemsize
    if per_frame <= 0:
        return max_slab
    fit = int((budget_gb * (1024 ** 3)) // per_frame) - 2  # minus the +-1 frame halo
    return max(min_slab, min(max_slab, fit))


def _clip_stats(x: torch.Tensor, norm: nn.GroupNorm, slab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip-wide GroupNorm ``(mean, rstd)`` of shape ``[N, G]`` (fp32, two-pass, slab-wise)."""
    n, c, t, h, w = x.shape
    g = norm.num_groups
    cg = c // g
    count = float(cg * t * h * w)
    total = torch.zeros((n, g), device=x.device, dtype=torch.float32)
    for t0 in range(0, t, slab):
        xs = x[:, :, t0 : t0 + slab].float().reshape(n, g, cg, -1, h, w)
        total += xs.sum(dim=(2, 3, 4, 5))
    mean = total / count
    sq = torch.zeros_like(total)
    for t0 in range(0, t, slab):
        xs = x[:, :, t0 : t0 + slab].float().reshape(n, g, cg, -1, h, w)
        d = xs - mean.view(n, g, 1, 1, 1, 1)
        sq += (d * d).sum(dim=(2, 3, 4, 5))
    rstd = torch.rsqrt(sq / count + float(norm.eps))
    return mean, rstd


def _norm_silu(
    x: torch.Tensor,
    norm: nn.GroupNorm,
    stats: tuple[torch.Tensor, torch.Tensor],
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """``SiLU(GroupNorm(x) * (1 + scale) + shift)`` of a slab, normalized with the clip's stats."""
    n, c, t, h, w = x.shape
    g = norm.num_groups
    mean, rstd = stats
    weight = norm.weight.float()
    bias = norm.bias.float()
    if scale is not None:  # the modulation folds into the norm affine
        s1 = 1.0 + scale.float()
        weight = weight * s1
        bias = shift.float() + bias * s1
    y = x.float().reshape(n, g, c // g, t, h, w)
    y = (y - mean.view(n, g, 1, 1, 1, 1)) * rstd.view(n, g, 1, 1, 1, 1)
    y = y.reshape(n, c, t, h, w)
    y = y * weight.view(1, c, 1, 1, 1) + bias.view(1, c, 1, 1, 1)
    y = F.silu(y, inplace=True)
    return y.to(x.dtype)


def _conv3d(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    return F.conv3d(x, conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)


class ResBlockEmb3D(nn.Module):
    def __init__(self, channels: int, emb_channels: int) -> None:
        super().__init__()
        # Identity slots keep the checkpoint's module indices (activations run in ``_norm_silu``)
        self.in_layers = nn.Sequential(nn.GroupNorm(32, channels), nn.Identity(), nn.Conv3d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * channels))
        self.out_norm = nn.GroupNorm(32, channels)
        self.out_layers = nn.Sequential(nn.Identity(), nn.Identity(), nn.Conv3d(channels, channels, 3, padding=1))

    def forward(self, x: torch.Tensor, emb: torch.Tensor, slab: int = SLAB) -> torch.Tensor:
        scale, shift = self.emb_layers(emb)[0].chunk(2)
        h = torch.empty_like(x)
        stats = _clip_stats(x, self.in_layers[0], slab)
        for t0, t1, a, b in _slabs(x.shape[2], 1, slab):
            h[:, :, t0:t1] = _conv3d(self.in_layers[2], _norm_silu(x[:, :, a:b], self.in_layers[0], stats))[:, :, t0 - a : t1 - a]
        stats = _clip_stats(h, self.out_norm, slab)
        for t0, t1, a, b in _slabs(x.shape[2], 1, slab):
            x[:, :, t0:t1] += _conv3d(self.out_layers[2], _norm_silu(h[:, :, a:b], self.out_norm, stats, scale, shift))[:, :, t0 - a : t1 - a]
        return x


class TemporalConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel_size, 1, 1), padding=(kernel_size // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor, slab: int = SLAB) -> torch.Tensor:
        out = torch.empty_like(x)
        stats = _clip_stats(x, self.norm, slab)
        weight, bias = self.dwconv.weight, self.dwconv.bias
        k = weight.shape[2]
        # depthwise temporal conv as shifted multiply-adds (torch's depthwise conv3d is slow/unsupported here)
        for t0, t1, a, b in _slabs(x.shape[2], k // 2, slab):
            h = _norm_silu(x[:, :, a:b], self.norm, stats)
            acc = torch.empty_like(h).copy_(bias.view(1, -1, 1, 1, 1))
            for i in range(k):
                s = i - k // 2
                acc[:, :, max(0, -s) : b - a - max(0, s)].addcmul_(
                    h[:, :, max(0, s) : b - a + min(0, s)], weight[:, 0, i].view(1, -1, 1, 1, 1)
                )
            out[:, :, t0:t1] = self.pwconv(acc[:, :, t0 - a : t1 - a])
        return x.add_(out)


class MiniMaxH3LatentUpscaler(nn.Module):
    """3D-conv blocks at the input size, a trilinear resize, then blocks at the output size.

    Every res block is conditioned on the scale factor and every other one is followed by a temporal conv.
    """

    def __init__(
        self,
        in_channels: int = 24,
        channels: int = 512,
        in_blocks: int = 12,
        out_blocks: int = 12,
        temporal_kernel: int = 5,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks = nn.ModuleList()
        self.out_blocks = nn.ModuleList()
        for blocks, count in ((self.in_blocks, in_blocks), (self.out_blocks, out_blocks)):
            for i in range(count):
                blocks.append(ResBlockEmb3D(channels, 64))
                if i % 2 == 0:
                    blocks.append(TemporalConv(channels, temporal_kernel))
        self.norm_out = nn.GroupNorm(32, channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    @property
    def param_dtype(self) -> torch.dtype:
        return self.conv_in.weight.dtype

    def _run_blocks(self, blocks: nn.ModuleList, x: torch.Tensor, emb: torch.Tensor, slab: int) -> torch.Tensor:
        for block in blocks:
            x = block(x, emb, slab) if isinstance(block, ResBlockEmb3D) else block(x, slab)
        return x

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        size: tuple[int, int, int],
        slab: int | None = None,
    ) -> torch.Tensor:
        """Normalized H3 video latent ``[B, 24, T, H, W]`` -> the same at ``size = (T, H', W')``."""
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected latent [B, {self.in_channels}, T, H, W], got {tuple(x.shape)}")
        size = (int(size[0]), int(size[1]), int(size[2]))
        if size[0] != x.shape[2]:
            raise ValueError(f"Temporal resize is not supported: T={x.shape[2]} -> {size[0]}")
        out_dtype = x.dtype
        dt = self.param_dtype
        x = x.to(dt)
        scale = (size[-1] / x.shape[-1] + size[-2] / x.shape[-2]) / 2
        mean = torch.tensor(LATENTS_MEAN, device=x.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=x.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        # trained on VAE latents normalized a second time with the same stats
        x = ((x.float() - mean) / std).to(dt)
        emb = self.embed(torch.full((1, 1), scale - 1.0, device=x.device, dtype=dt))
        in_slab = slab or auto_slab(self.channels, x.shape[-2], x.shape[-1], itemsize=x.element_size())
        out_slab = slab or auto_slab(self.channels, size[1], size[2], itemsize=x.element_size())
        x = self._run_blocks(self.in_blocks, self.conv_in(x), emb, in_slab)
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        x = self._run_blocks(self.out_blocks, x, emb, out_slab)
        out = torch.empty((x.shape[0], self.in_channels) + tuple(x.shape[2:]), device=x.device, dtype=dt)
        stats = _clip_stats(x, self.norm_out, out_slab)
        for t0, t1, a, b in _slabs(x.shape[2], 1, out_slab):
            out[:, :, t0:t1] = _conv3d(self.conv_out, _norm_silu(x[:, :, a:b], self.norm_out, stats))[:, :, t0 - a : t1 - a]
        del x
        return (out.float() * std + mean).to(out_dtype)


# ---------------------------------------------------------------------------
# Loading / strict teardown
# ---------------------------------------------------------------------------


def build_latent_upscaler_from_state(state: dict[str, torch.Tensor]) -> MiniMaxH3LatentUpscaler:
    """Infer the architecture from a checkpoint state-dict and build an (unloaded, meta) model."""
    channels = int(state["conv_in.weight"].shape[0])
    in_channels = int(state["conv_in.weight"].shape[1])
    kernel = 5
    for k, v in state.items():
        if k.endswith("dwconv.weight"):
            kernel = int(v.shape[2])
            break

    def _count(prefix: str) -> int:
        ids = {int(k.split(".")[1]) for k in state if k.startswith(prefix + ".") and ".emb_layers.1.weight" in k}
        return len(ids)

    with torch.device("meta"):
        return MiniMaxH3LatentUpscaler(
            in_channels=in_channels,
            channels=channels,
            in_blocks=_count("in_blocks"),
            out_blocks=_count("out_blocks"),
            temporal_kernel=kernel,
        )


def load_latent_upscaler_weights(
    path: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> MiniMaxH3LatentUpscaler:
    """Load ``minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`` onto ``device`` (eval, no grad)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Latent upscaler weights not found: {p}")
    state = load_file(str(p), device="cpu")
    model = build_latent_upscaler_from_state(state)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.to(device=device, dtype=dtype)
    model.eval().requires_grad_(False)
    gc.collect()
    return model


def release_latent_upscaler(model: nn.Module | None) -> dict[str, float]:
    """Sever every tensor of ``model`` and hand VRAM / RAM back to the driver / OS."""
    before = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    if model is not None:
        for sub in model.modules():
            d = sub.__dict__
            for store in ("_parameters", "_buffers"):
                sc = d.get(store)
                if isinstance(sc, dict):
                    sc.clear()
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:  # pragma: no cover - defensive
            pass
        torch.cuda.empty_cache()
    after = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    return {"vram_allocated_before_gb": round(before, 3), "vram_allocated_after_gb": round(after, 3)}


@contextlib.contextmanager
def load_latent_upscaler(
    path: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float16,
) -> Iterator[MiniMaxH3LatentUpscaler]:
    """Context manager: load the upscaler, always release it (even on error)."""
    t0 = time.perf_counter()
    model = load_latent_upscaler_weights(path, device=device, dtype=dtype)
    logger.info("latent upscaler loaded in %.2fs (dtype=%s, device=%s)", time.perf_counter() - t0, dtype, device)
    try:
        yield model
    finally:
        diag = release_latent_upscaler(model)
        logger.info("latent upscaler released: %s", diag)
        del model


@torch.no_grad()
def upscale_latent(
    model: MiniMaxH3LatentUpscaler,
    latents: torch.Tensor,
    size: tuple[int, int, int],
    *,
    slab: int | None = None,
) -> torch.Tensor:
    """Convenience wrapper: move ``latents`` to the model device, upscale, return on the same device."""
    dev = next(model.parameters()).device
    out = model(latents.to(dev), size, slab=slab)
    return out


__all__ = [
    "LATENTS_MEAN",
    "LATENTS_STD",
    "MiniMaxH3LatentUpscaler",
    "SLAB",
    "auto_slab",
    "build_latent_upscaler_from_state",
    "load_latent_upscaler",
    "load_latent_upscaler_weights",
    "release_latent_upscaler",
    "upscale_latent",
]
