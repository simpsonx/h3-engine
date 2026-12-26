"""Pure-Python MiniMax H3 frame/latent grid constants and alignment helpers.

Strictly zero-VRAM / zero-torch so ``src.validator`` can import it safely.
"""

from __future__ import annotations

import math

FPS = 24
LATENT_SPATIAL_STRIDE = 16  # video VAE spatial downsampling (pixels per latent cell)
AUDIO_HZ = 40
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def align_frame_count(frame_count: int) -> int:
    """Snap a frame count up to the nearest valid MiniMax H3 length (17k + 5)."""
    current = max(5, int(frame_count))
    while (current - 5) % 17 != 0:
        current += 1
    return current


def nearest_valid_frame_count(num_frames: int) -> int:
    """Return the nearest valid MiniMax H3 frame count (17k + 5, >= 5)."""
    n = int(num_frames)
    if n <= 5:
        return 5
    k = round((n - 5) / 17)
    return max(5, 17 * k + 5)


def video_latent_steps(num_frames: int) -> int:
    """Convert a valid ``17k + 5`` pixel frame count to video latent temporal steps."""
    return ((int(num_frames) - 5) // 17) * 5 + 2


def align_to_multiple(value: float, multiple: int = 32) -> int:
    """Round ``value`` to the nearest ``multiple`` (exact ties round DOWN; never below ``multiple``).

    ``480 * 1.5 = 720`` is exactly half-way between 704 and 736, so the 2nd-pass resolution picks the
    smaller (VRAM-safer) 704.
    """
    m = max(1, int(multiple))
    return max(m, int(math.ceil(float(value) / m - 0.5 - 1e-9)) * m)


def scaled_resolution(width: int, height: int, scale: float, multiple: int = 32) -> tuple[int, int]:
    """Scale ``width x height`` by ``scale`` and snap both edges to the DiT patch grid (multiple of 32)."""
    return align_to_multiple(width * scale, multiple), align_to_multiple(height * scale, multiple)


def latent_spatial_size(width: int, height: int) -> tuple[int, int]:
    """Pixel ``(width, height)`` -> latent ``(H, W)`` cells (video VAE stride 16)."""
    return int(height) // LATENT_SPATIAL_STRIDE, int(width) // LATENT_SPATIAL_STRIDE


__all__ = [
    "AUDIO_HZ",
    "FPS",
    "FRAME_PER_TOKEN",
    "LATENT_SPATIAL_STRIDE",
    "align_frame_count",
    "align_to_multiple",
    "latent_spatial_size",
    "nearest_valid_frame_count",
    "scaled_resolution",
    "video_latent_steps",
]
