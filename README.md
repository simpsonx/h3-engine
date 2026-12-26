# MiniMax H3 Local Engine (`h3-engine`)

ComfyUI-free local audio-video inference engine for **MiniMax H3**, featuring a strict 5-phase mutually-exclusive memory state machine, Batch-by-Phase scheduling, dual-plane (`public` / `recipe`) configuration decoupling, FastMCP server, and Windows ROCm (`gfx1201` / RX 9070 XT 16 GB) optimizations.

---

## Features

- **Strict 5-Phase Mutually-Exclusive Pipeline**: `Phase 0 (FP16 VideoVAE)` → `Phase 1 (32B Disk-Streamed TextEncoder)` → `Phase 2 (DiT + LoRA / DopeRef / Stage 4 2× Refine)` → `Phase 3A (VideoVAE Tiled Decode)` → `Phase 3B (FP32 AudioVAE + Zero-Reencode PyAV Mux)`, returning VRAM to `~0.078 GiB` after teardown.
- **Batch-by-Phase Scheduler (`src/batch_scheduler.py`)**: Shares a single 32B TextEncoder load and compatible DiT buckets across heterogeneous jobs, with per-job disk checkpoints (`stage_state.json`) and `resume=True` recovery.
- **W4A8 + Pinned Async Offload + Zero-Break Compile**: Native HIP `w4a8_int8_linear`, `PinnedAsyncBlockOffloader` dual-stream H2D prefetch, and zero-Triton `h3_fx_opt` (`graph breaks: 0`).
- **Dual-Plane Decoupling**:
  - **Production / MCP (`src/mcp_server.py`)**: Exposes 4 tools (`list_presets`, `get_preset_detail`, `generate_video`, `get_job_status`) with `allow_overrides=False` and sanitized `public` preset views.
  - **Offline Engineering (`tools/sweep_runner.py`)**: Grid parameter sweeps (`allow_overrides=True`), zero-VRAM pre-flight filtering, and atomic `--promote` back into `config/presets.yaml`.

---

## 1. Environment & Component Installation

> Tested baseline: **Windows 11 + AMD Radeon RX 9070 XT (16 GB VRAM, `gfx1201`) + 32 GB+ RAM + Python 3.11 + PyTorch 2.14+rocm10.1 + ROCm 7.16**.

### 1.1 Create Python 3.11 Environment & Install Core GPU Stack

```powershell
conda create -n h3-engine python=3.11 -y
conda activate h3-engine

# 1. Install PyTorch for your GPU backend (Windows ROCm gfx1201 or CUDA)
# 2. Install comfy-kitchen (provides native HIP/CUDA w4a8_int8_linear & int8_w8a8)
# 3. Install SageAttention (for AMD RDNA4 / gfx1201, install SageAttention-RDNA4 v0.8.0+)
```

### 1.2 Install Pure-Python Dependencies

```powershell
pip install -r requirements.txt
```

### 1.3 Clone Required External Components (`third_party/`, git-ignored)

This repository does **not** vendor third-party forks or model weights. Place them under `third_party/` as follows:

```powershell
# 1. DiffSynth-Studio (MiniMax H3 fork/branch) — editable install without overwriting torch
git clone <your-diffsynth-studio-repo> third_party/DiffSynth-Studio
pip install --no-deps -e third_party/DiffSynth-Studio

# 2. MiniMax-H3 processor assets (required by config/presets.yaml: third_party/ref_repos/MiniMax-H3/FL2VA/processor)
git clone <minimax-h3-ref-repo> third_party/ref_repos/MiniMax-H3
```

---

## 2. Model Weights Placement (`models/`, git-ignored)

Place weights according to the relative paths defined in [`config/presets.yaml`](config/presets.yaml):

```text
models/
├── dit/
│   ├── minimax_h3_fl2va_pruned_w4a8_mixed.safetensors       # 11.7 GB (fast_w4a8_4step / refine2x_w4a8_4step)
│   └── minimax_h3_fl2va_pruned_int8_convrot.safetensors     # 20.0 GB (HQ 8-step / closeup / ref_dope presets)
├── text_encoder/
│   └── qwen3vl_32b_minimax_h3_int8_convrot.safetensors      # 25.3 GB (disk-streamed 32B Qwen3-VL TE)
├── vae/
│   ├── minimax_h3_video_vae_fp16.safetensors                # Full FP16 Video VAE (Phase 0 & HQ Phase 3A)
│   ├── minimax_h3_video_vae_int8_convrot.safetensors        # INT8 ConvRot Video VAE (fast Phase 3A)
│   └── minimax_h3_audio_vae_fp32.safetensors                # FP32 Audio VAE (Phase 3B)
├── loras/
│   ├── minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
│   ├── minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors
│   └── minimax_h3_DopeRef_lora_diff.safetensors
└── latent_upscale/
    └── minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors
```

Optional environment variable:
- `H3_GPU_GUARD_PATH`: Path to an external `gpu_guard.py` mutual-exclusion probe (defaults to `../tools/gpu_guard.py`; automatically skipped if absent).

---

## 3. Quick Start

### Run Zero-VRAM Unit & Regression Tests

```powershell
python -m pytest tests -q
```

### Single-Clip CLI Generation

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m src.engine_worker `
    --preset fast_w4a8_4step `
    --prompt "A cinematic close-up portrait in warm golden hour light." `
    --width 832 --height 480 --num-frames 124
```

### Start FastMCP Server (4 Tools, Zero-VRAM Cold Start)

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m src.mcp_server
```

### Offline Parameter Sweep & Preset Promotion

```powershell
# Zero-VRAM dry run
python tools/sweep_runner.py --manifest temp/sweep.yaml --output-dir outputs/sweep_01 --dry-run

# Run full sweep via BatchScheduler
python tools/sweep_runner.py --manifest temp/sweep.yaml --output-dir outputs/sweep_01

# Promote winning case recipe into config/presets.yaml (public section untouched)
python tools/sweep_runner.py --promote case_001 --target-preset prod_8step_v12_768p `
    --summary outputs/sweep_01/sweep_summary.json
```

---

## 4. Repository Layout

- `src/`: Core engine, ROCm guardrails, validator, batch scheduler, FastMCP server, W4A8/offload/compile/upscaler/continuation modules.
- `config/presets.yaml`: v2 component registry and `public`/`recipe` preset definitions.
- `tools/`: Offline engineering CLIs (`sweep_runner.py`, `compress_doperef_svd.py`).
- `tests/`: Automated unit and state-machine regression suite (`95` tests).
