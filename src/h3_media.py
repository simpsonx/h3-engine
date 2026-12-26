"""Video encoding and audio/video MP4 muxing for MiniMax H3."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import av
import numpy as np
import torch

from src.h3_grid import FPS


def frames_to_rgb_u8(frames: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert ``[T, H, W, 3]`` (float [0,1] or uint8) to contiguous RGB uint8 ndarray."""
    if isinstance(frames, torch.Tensor):
        t = frames.detach()
        if t.is_floating_point():
            t_u8 = t.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        else:
            t_u8 = t.to(torch.uint8)
        return t_u8[..., :3].contiguous().cpu().numpy()
    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3])


def waveform_to_f32_array(waveform: torch.Tensor | np.ndarray, audio_channels: int) -> np.ndarray:
    """Normalize ``[N]``, ``[C, N]``, or ``[1, C, N]`` waveform into ``[audio_channels, N]`` float32."""
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 3:
        arr = arr[0]
    arr = np.ascontiguousarray(np.clip(arr, -1.0, 1.0))

    if arr.shape[0] == 1 and audio_channels == 2:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > audio_channels:
        arr = arr[:audio_channels]
    return arr


def _add_aac_stream(container, sample_rate: int, layout: str):
    stream = container.add_stream("aac", rate=sample_rate)
    stream.layout = layout
    stream.format = "fltp"
    stream.bit_rate = 192000
    return stream, av.AudioResampler(format="fltp", layout=layout, rate=sample_rate)


def _flush_audio(container, stream, resampler) -> None:
    for frame in resampler.resample(None):
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def encode_audio_array(
    container: Any,
    audio_stream: Any,
    resampler: Any,
    arr: np.ndarray,
    *,
    sample_rate: int,
    layout: str,
    start_pts: int,
    chunk_samples: int = 4096,
    before_chunk: Callable[[float], None] | None = None,
) -> tuple[int, int]:
    """Encode ``[C, N]`` float32 audio into ``container`` in slices; return ``(next_pts, num_samples)``."""
    num_samples = int(arr.shape[1])
    pts = int(start_pts)
    for start in range(0, num_samples, chunk_samples):
        if before_chunk is not None:
            before_chunk(pts / sample_rate)
        piece = np.ascontiguousarray(arr[:, start : start + chunk_samples])
        aframe = av.AudioFrame.from_ndarray(piece, format="fltp", layout=layout)
        aframe.sample_rate = int(sample_rate)
        aframe.pts = pts
        pts += piece.shape[1]
        for rframe in resampler.resample(aframe):
            for packet in audio_stream.encode(rframe):
                container.mux(packet)
    return pts, num_samples


class PyAVStreamWriter:
    """Streaming H.264 (+ optional AAC) MP4 writer backed by PyAV (zero full-timeline RAM retention)."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        *,
        fps: int = FPS,
        audio_sample_rate: int = 32000,
        audio_channels: int = 2,
        crf: int = 18,
        enable_audio: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.audio_sample_rate = int(audio_sample_rate)
        self.audio_channels = int(audio_channels)
        self.enable_audio = bool(enable_audio)
        self._closed = False
        self._video_pts = 0
        self._audio_pts = 0

        self.container = av.open(str(self.output_path), mode="w", format="mp4")
        self.video_stream = self.container.add_stream("libx264", rate=self.fps)
        self.video_stream.width = self.width
        self.video_stream.height = self.height
        self.video_stream.pix_fmt = "yuv420p"
        self.video_stream.options = {"crf": str(crf), "preset": "medium"}

        self.audio_stream = None
        self.audio_resampler = None
        if self.enable_audio:
            layout = "stereo" if self.audio_channels == 2 else "mono"
            self.audio_stream, self.audio_resampler = _add_aac_stream(
                self.container, self.audio_sample_rate, layout
            )

    def write_video_chunk(self, frames: torch.Tensor | np.ndarray) -> int:
        """Encode a chunk of RGB frames ``[T, H, W, 3]`` (float [0,1] or uint8)."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed PyAVStreamWriter")

        arr = frames_to_rgb_u8(frames)
        count = int(arr.shape[0])
        for i in range(count):
            vframe = av.VideoFrame.from_ndarray(arr[i], format="rgb24")
            vframe.pts = self._video_pts
            self._video_pts += 1
            for packet in self.video_stream.encode(vframe):
                self.container.mux(packet)
        return count

    def write_audio_chunk(self, waveform: torch.Tensor | np.ndarray) -> int:
        """Encode a float32 waveform chunk shaped ``[C, N]`` or ``[1, C, N]``."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed PyAVStreamWriter")
        if not self.enable_audio or self.audio_stream is None or self.audio_resampler is None:
            raise RuntimeError("Audio stream is disabled on this PyAVStreamWriter")

        arr = waveform_to_f32_array(waveform, self.audio_channels)
        layout = "stereo" if self.audio_channels == 2 else "mono"
        self._audio_pts, num_samples = encode_audio_array(
            self.container,
            self.audio_stream,
            self.audio_resampler,
            arr,
            sample_rate=self.audio_sample_rate,
            layout=layout,
            start_pts=self._audio_pts,
        )
        return num_samples

    def close(self) -> Path:
        if not self._closed:
            for packet in self.video_stream.encode():
                self.container.mux(packet)
            if self.enable_audio and self.audio_stream is not None and self.audio_resampler is not None:
                _flush_audio(self.container, self.audio_stream, self.audio_resampler)
            self.container.close()
            self._closed = True
        return self.output_path

    def __enter__(self) -> "PyAVStreamWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class PyAVVideoOnlyWriter(PyAVStreamWriter):
    """Streaming H.264 video-only MP4 writer for Phase 3A (delegates to PyAVStreamWriter)."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        *,
        fps: int = FPS,
        crf: int = 18,
    ) -> None:
        super().__init__(output_path, width, height, fps=fps, crf=crf, enable_audio=False)


def mux_audio_onto_video_mp4(
    temp_video_path: Path,
    output_path: Path,
    decode_segment_wave_fn,
    *,
    segments: int,
    audio_sample_rate: int = 32000,
    audio_channels: int = 2,
) -> dict[str, int]:
    """Packet-copy video from ``temp_video_path`` and interleave AAC audio into ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    layout = "stereo" if audio_channels == 2 else "mono"
    video_packets_copied = 0
    audio_pts = 0

    with av.open(str(temp_video_path), mode="r") as in_container, av.open(
        str(output_path), mode="w", format="mp4", options={"movflags": "faststart"}
    ) as out_container:
        in_v = in_container.streams.video[0]
        out_v = out_container.add_stream_from_template(in_v)
        out_a, resampler = _add_aac_stream(out_container, int(audio_sample_rate), layout)

        v_tb = float(in_v.time_base) if in_v.time_base else (1.0 / FPS)
        v_packets = (p for p in in_container.demux(in_v) if p.dts is not None)
        pending_v = next(v_packets, None)

        def _flush_video_until(limit_sec: float | None) -> None:
            nonlocal pending_v, video_packets_copied
            while pending_v is not None:
                v_time = float(pending_v.dts) * v_tb
                if limit_sec is not None and v_time > limit_sec:
                    break
                pending_v.stream = out_v
                out_container.mux(pending_v)
                video_packets_copied += 1
                pending_v = next(v_packets, None)

        for seg_idx in range(segments):
            audio_pts, _ = encode_audio_array(
                out_container,
                out_a,
                resampler,
                waveform_to_f32_array(decode_segment_wave_fn(seg_idx), audio_channels),
                sample_rate=int(audio_sample_rate),
                layout=layout,
                start_pts=audio_pts,
                before_chunk=_flush_video_until,
            )

        _flush_video_until(None)
        _flush_audio(out_container, out_a, resampler)

    return {
        "video_packets_copied": video_packets_copied,
        "total_audio_samples": audio_pts,
    }
