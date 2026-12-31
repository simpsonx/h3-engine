# MiniMax H3 Local Engine (`h3-engine`)

> [!CAUTION]
> **ENVIRONMENT WARNING — AI AGENT DEPLOYMENT ONLY**
>
> **本项目完全基于个人本地 PC 硬件与软件栈（Windows 10 + AMD Radeon RX 9070 XT 16 GB `gfx1201` / ROCm `10.1.0` / HIP `7.16.26385` / PyTorch `2.14.0+rocm10.1.0`；既有 Stage 0–5 与默认预设标定于 32 GB RAM，新增显式预设 `long_continue_20g_64g` 仅限 64 GiB 级 RAM、不可在 32 GB 机器直接套用）进行极限标定与调优。任何其他显卡、驱动、操作系统或内存规格的部署均会导致显存悬崖、分配器分块与常驻预算等参数漂移，必须重新进行真机测试与调优。强烈不推荐任何非 AI Agent 手动安装、配置或排障。**

---

ComfyUI-free local audio-video inference engine for **MiniMax H3**, built around a strict **5-Phase mutually-exclusive memory state machine**, **Batch-by-Phase** multi-shot scheduler, **dual-plane (`public` / `recipe`)** Agent isolation, and Windows ROCm (`gfx1201`) kernel/offload/compile optimizations.

---

## 1. Optimization Results & Benchmarks

> **Historical Stage 0–5 / Post-C baselines below** were measured on **AMD Radeon RX 9070 XT (16 GB VRAM, WDDM cliff at `14.669 GiB`) / 32 GB RAM / Windows 10 / ROCm `10.1.0` / HIP `7.16.26385`** (all returned VRAM to **`0.078 GiB`** and passed the historical **`95/95 pytest`** suite). The separate **20G DiT / 64 GiB** optimization (`R04–R17`, explicit preset `long_continue_20g_64g`, strictly gated to 64 GiB-class RAM — **not applicable to 32 GB hosts**) is documented in [docs/optimization/h3_20g_64g_optimization.md](docs/optimization/h3_20g_64g_optimization.md). Current full test suite: **`130 passed, 2 warnings`**.

### 1.1 Three-Way Horizontal Comparison (Before vs. ComfyUI vs. Optimized `h3-engine`)

| Metric | Before Optimization<br>(`h3-engine` Baseline) | ComfyUI (`comfy-9070`)<br>Reference Target | Optimized `h3-engine`<br>(`124f` / `243f`, Stage 5) | Optimized `h3-engine`<br>(Stage 4 `1664×960` 2×) |
| :--- | :--- | :--- | :--- | :--- |
| **Output Spec** | `832×480` · `124f` (5.2s) · 8-step | `864×480` · **`243f` (10.1s)** · 4-step | `124f` (5.2s) / **`243f` (10.1s)** · 4-step | `1664×960` · `124f` (5.2s) · 4+3-step |
| **End-to-End Time** | `174.84 s` (Test D)<br>`899.90 s` (32G pagefile thrash) | **`124.9 s`** | `124f`: **`80.84–89.17 s`** (warm)<br>`243f`: **`144.83 s`** (warm) / `160.42 s` (cold) | Mode A (pure 2×): **`131.53 s`**<br>Mode B (2nd-pass): **`199.49 s`** |
| **DiT Steady Step** | `11.21 s/it` | `19.30 s/it` (`243f`) | `124f`: **`7.245 s/it`** (`-35.4%`)<br>`243f`: **`18.245 s/it`** (**`-5.5%` faster than ComfyUI**) | Pass 1: **`7.708 s/it`**<br>Pass 2 (`1248×704`): **`21.464 s/it`** |
| **Time per Frame/Step** | `0.090 s/it/f` | `0.079 s/it/f` | `124f`: **`0.058 s/it/f`**<br>`243f`: **`0.075 s/it/f`** | — |
| **WDDM VRAM Peak** | `14.07–14.67 GiB` (at cliff) | `< 14.2 GiB` | `124f`: **`11.34 GiB`**<br>`243f`: **`12.80–12.96 GiB`** (`< 14.2`) | Mode A: **`11.34 GiB`**<br>Mode B: **`14.06 GiB`** (`< 14.67`) |
| **Text Encoder & Cleanup** | 25.3G 32B TE + full teardown (`0.078 GiB`) | 5.6G **8B TE** + resident cache | **25.3G 32B TE** (full fidelity) + strict teardown (**`0.078 GiB`** VRAM / `>22 GiB` free RAM) | Audio bit-exact lock (`max_diff=0.0`), Face Tenengrad **`+40.8%`** |

> **Why `243f` end-to-end is ~20s longer than ComfyUI despite `5.5%` faster DiT sampling**: `h3-engine` intentionally retains the full **25.3 GiB 32B Qwen3-VL Text Encoder** (preserving FL2VA/Ref2VA/DopeRef conditioning fidelity) and **zero-resident teardown** (`0.078 GiB` post-run VRAM), whereas the ComfyUI reference uses a 5.6 GiB 8B TE with resident caching.

### 1.2 Step-Latency Progression (`832×480 / 124f` & `864×480 / 243f`)

```mermaid
xychart-beta
    title "124f DiT Steady Step Latency (s/it, lower is better)"
    x-axis ["Baseline (8-step)", "Stage 1 (W4A8+Env)", "Stage 2 (PinnedAsync)", "Stage 3 (h3_fx_opt)", "Stage 5 (Sage v0.8)"]
    y-axis "Seconds per Step (s/it)" 6 --> 12
    bar [11.21, 8.93, 8.01, 7.46, 7.25]
    line [11.21, 8.93, 8.01, 7.46, 7.25]
```

```mermaid
xychart-beta
    title "243f (10s) Steady Step: h3-engine vs ComfyUI (s/it, lower is better)"
    x-axis ["Stage 3 Cold", "ComfyUI Ref", "Stage 3 Warm", "Stage 5 Cold", "Stage 5 Warm"]
    y-axis "Seconds per Step (s/it)" 17 --> 20.5
    bar [19.55, 19.30, 19.00, 18.32, 18.25]
```

### 1.3 Optimization Milestones Summary

| Stage | Key Engineering Change | Verified Impact |
| :--- | :--- | :--- |
| **Stage 0** | 5-Phase strict mutual-exclusion state machine + `MIMALLOC_PURGE_DELAY=0` + audio halo crossfade fix | Post-P2 free RAM `9.45 → 22–24 GiB`; post-run VRAM locked at `0.078 GiB` |
| **Stage 1** | Single-variable ROCm env A/B (`AOTRITON`, `HIP_FORCE_DEV_KERNARG`, `HIPBLASLT`) + `11.7G w4a8_fl2va` (`w4a8_int8_linear`, 200 layers zero-fallback) + INT8 VAE | `124f` total `224.4s (no-env) → 99.90s`; `2.25×` speedup |
| **Stage 2** | Pure-PyTorch `PinnedAsyncBlockOffloader` (12 resident + 38 pinned dual-stream H2D prefetch, `HSA_ENABLE_SDMA=0`) | `124f` warm `82.19s` (`8.009 s/it`), WDDM `-0.509 GiB`, bit-exact `PSNR=inf`, 4-run soak 0 leak |
| **Stage 3** | Inline hook-free LoRA + opaque `custom_op` + zero-Triton `h3_fx_opt` (**`graph breaks: 0`**) + phase-aligned temporal VAE chunking | Unlocks single-shot **`243f` (10s)** at `147.79s` warm (`12.75 GiB` WDDM); 5-run mixed soak 5/5 PASS |
| **Stage 4** | Pure-PyTorch 3D Latent Upscaler (`SLAB=16`) + `suspend_gpu`/`resume_gpu` zero-reload 2nd-pass refine (`1664×960`) | Face Tenengrad **`+40.8%`**, luma jitter **`-17.3%`**, audio `max_diff=0.0`, WDDM `14.06 GiB` |
| **Stage 5** | NHD zero-copy `varlen_sageattn` + `SageAttention-RDNA4 v0.8.0` (`i8pv` + Hadamard `.hsaco`, 400/400 hits) | `124f` `7.245 s/it`; `243f` **`18.245 s/it` (`-5.5%` vs ComfyUI)**, luma jitter `-4.76%` |
| **Task A/B/C** | Dual-plane `config/presets.yaml` (v2) + `BatchScheduler` (1× TE load, bucketed DiT, `resume=True`) + `tools/sweep_runner.py` | 3-shot heterogeneous batch shares 1× 32B TE; `90/90` tests + hardened Mock audit |
| **Post-C Fix** | Scoped `allocator_max_split_scope(256)` for `107f` continuation (restores `128` on exit, zero in-step `empty_cache`) | `107f × 2-seg` peak `9.152 → 7.44 GiB` (`-1.712 GiB`), `66.15s`, zero cross-segment climb; `95/95 pytest` |
| **20G / 64G (`R04–R17`)** | Explicit preset `long_continue_20g_64g` (`512 MiB` bounded two-tier pinned ring + `4 KiB` trailing D2D copy, zero changes to `14.5 GiB` gate or defaults); see [`docs/optimization/h3_20g_64g_optimization.md`](docs/optimization/h3_20g_64g_optimization.md) and [`CHANGELOG.md`](CHANGELOG.md) | 20G `auto_vram 9G` `107f×2`: `50–98 s` stalls eliminated (step-level: `0` slow steps, `max=9.514 s`), `seg1` 2–5 med **`8.2425 s`**, 16 steps **`133.195 s`** (`-15.44%` vs R14 no-ring, **`3.08×–5.76×` faster** vs R04 baseline), total **`224.45 s`**, `175/175` frames bit-exact; **`130/130 pytest`** |

### 1.4 `20G DiT / 64 GiB` Before-vs-After (`832×480` · `107f×2` · `seed=201`, single scenario)

| Run | Total Wall (s) | 16-Step Sampling (s) | `seg1` 2–5 Med (s/it) | Slowest Step (s) |
| :--- | :---: | :---: | :---: | :---: |
| **R04 Run 1** (Initial `auto_vram 9G`) | `859.151` | `767.525` | `10.2485` | `97.881` |
| **R04 Run 2** (Initial `auto_vram 9G`) | `505.442` | `410.690` | `10.5890` | `54.454` |
| **R17 `long_continue_20g_64g`** (Final) | **`224.450`** | **`133.195`** | **`8.2425`** | **`9.514`** |

> Same-host 64 GiB comparison (`63.903 GiB` RAM, `ROCm 10.1.0 / HIP 7.16.26385`): **16-step sampling `3.08×–5.76×` faster** (`-67.6%` / `-82.6%`), **total wall `2.25×–3.83×` faster** (`-55.6%` / `-73.9%`), `175/175` frames bit-exact (`PSNR=inf`). Not a strict speedup multiple vs. 32 GB; full details in [`docs/optimization/h3_20g_64g_optimization.md`](docs/optimization/h3_20g_64g_optimization.md).

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph UserPlane["User Agent Plane (allow_overrides=False)"]
        MCP["src/mcp_server.py<br/>4 Tools Only"]
    end

    subgraph EngPlane["Engineer Plane (allow_overrides=True)"]
        SWEEP["tools/sweep_runner.py<br/>Grid Sweep + --promote"]
        CLI["src/engine_worker.py CLI"]
    end

    VAL["src/validator.py<br/>Zero-VRAM Guard + Public/Recipe Projection"]
    CFG["config/presets.yaml (v2)"]

    subgraph Worker["Batch-by-Phase 5-Stage Mutually-Exclusive Engine"]
        SCHED["src/batch_scheduler.py<br/>Bucketing + Disk Checkpoints"]
        P0["Phase 0: FP16 VideoVAE<br/>cond_anchors.pt"]
        P1["Phase 1: 32B Disk TE<br/>text_bundle.pt"]
        P2["Phase 2: DiT + LoRA/Refine<br/>segments/"]
        P3A["Phase 3A: VideoVAE Decode<br/>temp_video.mp4"]
        P3B["Phase 3B: AudioVAE + PyAV Mux<br/>output.mp4"]
    end

    MCP --> VAL
    SWEEP --> VAL
    CLI --> VAL
    CFG --> VAL
    VAL --> SCHED
    SCHED --> P0 --> P1 --> P2 --> P3A --> P3B
```

---

## 3. Component Installation Guide (For AI Agents)

This repository contains **only proprietary engine code, configuration, tests, and installation guidance**. Third-party forks, model weights, wheels, and experiment logs are intentionally excluded via `.gitignore`.

### 3.1 Python 3.11 Environment & GPU Stack

```powershell
conda create -n h3-engine python=3.11 -y
conda activate h3-engine

# Install GPU-specific wheels matching your hardware/driver:
# 1. PyTorch (tested: torch 2.14.0+rocm10.1.0 / HIP 7.16 on Windows gfx1201)
# 2. comfy-kitchen (tested: 0.2.40, native HIP w4a8_int8_linear & int8_w8a8)
# 3. SageAttention (tested: SageAttention-RDNA4 v0.8.0 / 2.2.0+amd.gfx12.11)
```

### 3.2 Pure-Python Dependencies

```powershell
pip install -r requirements.txt
```

### 3.3 Required External Repositories (`third_party/`, git-ignored)

```powershell
# 1. DiffSynth-Studio (MiniMax H3 fork/branch) — editable install without replacing torch
git clone <diffsynth-studio-minimax-h3-repo> third_party/DiffSynth-Studio
pip install --no-deps -e third_party/DiffSynth-Studio

# 2. MiniMax-H3 processor assets (referenced by config/presets.yaml)
git clone <minimax-h3-repo> third_party/ref_repos/MiniMax-H3
```

### 3.4 Model Weights Layout (`models/`, git-ignored)

Place weights at the relative paths configured in [`config/presets.yaml`](config/presets.yaml):

```text
models/
├── dit/
│   ├── minimax_h3_fl2va_pruned_w4a8_mixed.safetensors       # 11.7 GB (W4A8 fast / refine2x)
│   └── minimax_h3_fl2va_pruned_int8_convrot.safetensors     # 20.0 GB (HQ 8-step / closeup / ref_dope)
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
- `H3_GPU_GUARD_PATH`: Path to an external `gpu_guard.py` mutual-exclusion probe (defaults to `../tools/gpu_guard.py`; skipped automatically if absent).

---

## 4. Quick Start Commands

```powershell
# 1. Zero-VRAM unit & regression tests (130 tests)
python -m pytest tests -q

# 2. Single-clip CLI inference
$env:PYTHONPATH = (Get-Location).Path
python -m src.engine_worker `
    --preset fast_w4a8_4step `
    --prompt "A cinematic close-up portrait in warm golden hour light." `
    --width 832 --height 480 --num-frames 124

# 2b. Optional 20G DiT 64 GiB continuation preset (Windows ROCm gfx1201, RAM >= 56 GiB, 832x480, 107f, 1-2 seg, T2AV only; rejects incompatible configs at preflight and falls back cleanly with recorded fallback_reason on runtime/alloc failure)
python -m src.engine_worker `
    --preset long_continue_20g_64g `
    --prompt "Slow panoramic drift across terraced green tea hills under golden hour sunlight, soft natural wind ambience, no people, no music." `
    --width 832 --height 480 --num-frames 107 --segments 2 --seed 201

# 3. FastMCP 4-tool server (allow_overrides=False, zero-VRAM cold start)
$env:PYTHONPATH = (Get-Location).Path
python -m src.mcp_server

# 4. Offline parameter sweep & atomic recipe promotion
python tools/sweep_runner.py --manifest temp/sweep.yaml --output-dir outputs/sweep_01 --dry-run
python tools/sweep_runner.py --manifest temp/sweep.yaml --output-dir outputs/sweep_01
python tools/sweep_runner.py --promote case_001 --target-preset prod_8step_v12_768p `
    --summary outputs/sweep_01/sweep_summary.json
```

---

## 5. Repository Layout

- `src/`: Core engine (`engine_worker.py`, `batch_scheduler.py`, `validator.py`, `mcp_server.py`, `env_guard.py`, `auto_vram_accel.py`, `async_offload.py`, `w4a8_quant.py`, `turbo_lora.py`, `dope_ref_adapter.py`, `latent_upscaler.py`, `h3_continuation.py`, `h3_grid.py`, `h3_media.py`, `compress_doperef_svd.py`).
- `config/presets.yaml`: v2 component registry and 8 `public` / `recipe` presets (including explicit `long_continue_20g_64g` for 64 GiB Windows ROCm `gfx1201`).
- `tools/`: Offline engineering CLIs (`sweep_runner.py`, `compress_doperef_svd.py`).
- `tests/`: Automated unit, contract, and state-machine regression suite (`130` tests).
- `docs/optimization/h3_20g_64g_optimization.md`: Versioned optimization report (R04–R17 evidence, gating, fallback rules, and reproduction guide for `long_continue_20g_64g`).
- `CHANGELOG.md`: Release summary covering Stage6 and the 64 GiB 20G DiT optimization, including contributor attribution.

---

## 6. Community & Third-Party Acknowledgments

This project builds on and integrates the following open-source models, kernels, frameworks, and community contributions (all remain subject to their respective upstream licenses):

| Component / Source | Role in `h3-engine` |
| :--- | :--- |
| **MiniMax H3** (MiniMax) | Base joint audio-video diffusion architecture (`FL2VA` / `Ref2VA`), official processor assets (`FL2VA/processor`), and latent grid design |
| **DiffSynth-Studio** (ModelScope) | `MiniMaxH3Pipeline`, state-dict converters, `ModelPool`, and `AutoTorchModule` / disk-streaming VRAM management primitives |
| **Comfy-Org / ComfyUI Ecosystem** | Repacked VideoVAE / AudioVAE / 32B Qwen3-VL INT8 ConvRot / W4A8 mixed-precision DiT / 3D Latent Upscaler checkpoints, plus pure-PyTorch `latent_upscaler` (`SLAB=16`) reference logic |
| **comfy-kitchen** | Native HIP / CUDA quantization kernels (`w4a8_int8_linear`, `int8_w8a8`, Hadamard ConvRot transforms) |
| **SageAttention** (`thu-ml/SageAttention`) & **SageAttention-RDNA4** (`IxMxAMAR/SageAttention-RDNA4`) | Low-bit attention algorithm and AMD RDNA4 (`gfx1201`) hand-written `.hsaco` `i8pv` + Hadamard kernels (`v0.8.0`) |
| **Qwen3-VL-32B** (Alibaba Qwen) | 32B multimodal text encoder backbone for high-fidelity prompt & visual conditioning |
| **MiniMax H3 Community LoRAs** | 4-step (`v1.3`) / 8-step (`v1.2`) Turbo distillation LoRAs and `DopeRef` subject-consistency LoRA weights |
| **PyTorch / AMD ROCm & HIP / TheRock** | Deep learning runtime, `torch.compile` / FX graph infrastructure, and Windows RDNA4 HIP stack |
| **FastMCP / PyAV / Safetensors / Transformers / PEFT / EntroPack** | MCP server protocol, zero-reencode H.264/AAC MP4 muxing, safe tensor I/O, and tokenizer/model utilities |

---

## 7. License

Original code, configuration, tests, and documentation authored for `h3-engine` are licensed under the source-available **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`); see [`LICENSE`](LICENSE) for the full text. This is a source-available license, not the standard MIT License.

- **Scope**: Applies solely to `h3-engine`'s own original portions. Third-party code, model weights, upstream assets, and dependencies (see Section 6 above) remain governed by their respective original licenses.
- **Section 2 summary**: Excludes Anthropic, PBC, its affiliates, personnel acting for them, and Claude systems/services to the extent operating for Anthropic's benefit. Under Section 2(c), independent third-party licensees may still use the Work with their own chosen tools or services for their own non-Anthropic purposes, without granting Anthropic any right to retain, train on, evaluate on, distill from, or otherwise use the Work.
