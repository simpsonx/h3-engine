# MiniMax H3 20G DiT / 64 GiB 内存专项优化文档（R04–R17）

> **适用基线**：合入分支 `perf/h3-20g-64g` 至 `main`（原基线 `14767aa`）<br>
> **实测平台**：Windows 10 + AMD Radeon RX 9070 XT（16 GB VRAM，`gfx1201`，驱动 `32.0.32031.5009`）+ 64 GiB RAM（`63.903 GiB`）+ **`ROCm 10.1.0` / `HIP 7.16.26385` / `PyTorch 2.14.0+rocm10.1.0`** / `comfy_kitchen 0.2.40`<br>
> **文档性质**：独立自包含工程归档（全部核心数据、验证口径、负结果与局限均已内嵌于本文档，不依赖 `temp/` 中可能被清理的工作区文件）。

---

## 1. 概述与最终效果

本专项围绕 **20G 剪枝 `int8_convrot` DiT（`pruned_20g_fl2va`，约 `19.53 GiB`）在 64 GiB 内存、`auto_vram` 普通 CPU 卸载、`vram_limit_gb=9.0` 下的严重长尾慢步问题**，完成 R04–R17 诊断、边界定位、组合验证、产品化集成与安全加固复验。

### 核心结论

1. **64 GiB 内存本身并不能消除 50–98 s 长尾慢步**（R04）：在 `Pages Output/sec = 0.0`、最低可用物理 RAM `28.751 GiB` 条件下，原生 `auto_vram` 路径仍出现 `54.454–97.881 s` 单步长尾。
2. **两项正交机制组合消除多秒停顿并恢复快步吞吐**（R14–R17）：
   - **尾随 `4 KiB` 同流 D2D 复制（`TailD2DCopyScratch`）**：在 `cfg_guided_model_fn` 内满足 `M >= 1024` 且位于目标计算设备的 DiT `F.linear` 调用后，对两块独立 `4 KiB` `uint8` GPU scratch 执行 `dst.copy_(src)`，不触碰模型输出张量、不改变精度与控制流，消除观测到的 `8–11 s` 级停顿。
   - **512 MiB 有界双层锁页环（`TwoTierPinnedRing`）**：在 `auto_vram` 下分配 `3×160 MiB`（大块）+ `128×256 KiB`（小块）共 `512 MiB` 固定锁页中转环，配合每槽非计时 `torch.cuda.Event` 与 `query()` 优先等待机制，将目标设备上的残余非锁页 DiT 叶子与稠密 `Parameter` 的 H2D 转为有界异步上传（已锁页的 208 对 Turbo LoRA 自动原样透传）。**不锁定 `19.53 GiB` 整模，不修改、不绕过 `14.5 GiB` `pinned_async` 整模门禁。**
3. **产品化交付（`long_continue_20g_64g`）与最终复验（R17）**：新增显式预设 **`long_continue_20g_64g`**（不改动既有 7 个预设或默认行为），在 R17 补齐 `F.linear` 关键字参数透传、`Tensor.to` 严格同设备/已知签名拦截、`tail emit` 故障传播与 `__exit__` 非吞没清理后，通过 **`130/130 pytest`**、硬件自检与纯生产入口（`allow_overrides=False, skip_gpu_guard=False`，无缓存、零实验 hook，**步级监测口径**）完整复验：
   - **采样耗时**：`P2 = 155.47 s`，**16 步合计 `133.195 s`**（`seg1` 2–5 步中位 **`8.2425 s`**，最慢步 `9.514 s`，**0 个慢步**），较 R14 无环 `B1/B2` 均值 `157.519 s` 节省 **`24.324 s`（`-15.44%`）**；
   - **总墙钟耗时**（含 `P0/P1/P2/P3A/P3B`）：**`224.45 s`**（外部看门狗 `239.87 s`；`P3A=25.4 s`、`P3B=12.51 s`）；
   - **等价性与安全**：`seg_000`/`seg_001` 与 R07 D1 **逐位 `0.0` 误差**，输出 MP4 SHA256 与 R07 D1 完全一致（`175/175` 帧 `PSNR=inf`、音频 `max_abs_diff=0.0`、`corr=1.0`）；`WDDM Adapter Dedicated` 峰 **`13.017 GiB`**（R16 产品复验峰 `13.5062 GiB`，均 `< 14.2 GiB` 红线），结束 `torch allocated` **`0.0781 GiB`**（`<= 0.1 GiB`），P2 后可用 RAM **`50.914 GiB`**，`Pages Output/sec = 0.0`。

---

## 2. 使用方式与配置示例

`long_continue_20g_64g` 继承 `long_continue_8step_v12` 续写语义，开箱即用，无需手动修改源码或系统设置。

### 2.1 CLI 调用示例（`python -m src.engine_worker`，已核对 `--help` 全部支持）

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m src.engine_worker `
    --preset long_continue_20g_64g `
    --prompt "Slow panoramic drift across terraced green tea hills under golden hour sunlight, soft mist rising from the valley floor, gentle breeze rustling leaves, subtle natural wind ambience, no people, no music." `
    --width 832 --height 480 --num-frames 107 --segments 2 --seed 201
```

### 2.2 MCP 工具调用示例（`generate_video`，`allow_overrides=False`）

```json
{
  "preset": "long_continue_20g_64g",
  "prompt": "Slow panoramic drift across terraced green tea hills under golden hour sunlight, soft mist rising from the valley floor, gentle breeze rustling leaves, subtle natural wind ambience, no people, no music.",
  "width": 832,
  "height": 480,
  "num_frames": 107,
  "segments": 2,
  "seed": 201
}
```

### 2.3 预设完整定义（`config/presets.yaml`）

| 字段 | 值 | 说明 |
| :--- | :--- | :--- |
| `dit` | `pruned_20g_fl2va` | 锁定 `19.53 GiB` `int8_convrot` DiT |
| `video_vae` / `audio_vae` | `full_fp16` / `default_fp32` | 与 `long_continue_8step_v12` 一致 |
| `turbo_lora` | `turbo_8s` (`steps=8`, `flow_shift=8.0`, `strength=1.0`) | 208 对已挂接（已知 51 层 `adaln_proj` mismatch 跳过告警保留） |
| `width × height` / `num_frames` | `832 × 480` / `107` | 固定已验证规格 |
| `segments` / `context_frames` | `1..2`（默认 `1`，上限 `2`）/ `39` | 重叠 `39f`，2 段有效 `175f` |
| `supports_keyframes` / `supports_ref_image` | `false` / `false` | 暂不支持首尾帧与参考图条件 |
| `offload_mode` / `vram_limit_gb` | `auto_vram` / `9.0` | 锁定普通 CPU 卸载与 9.0 GiB 预算（`52` 常驻 / `422` 流送） |
| `pin_memory` | `true` | 原生锁页 208 对 Turbo LoRA（`WDDM Shared` 升至约 `2.86 GiB`） |
| `dit_h2d_ring_mode` | `two_tier_512m` | 内部受限键；`3×160 MiB + 128×256 KiB = 512 MiB` |
| `dit_linear_tail_copy` | `true` | 内部受限键；DiT `F.linear` 后追加 `4 KiB` D2D 复制 |
| `dit_linear_tail_min_m` / `dit_linear_tail_bytes` | `1024` / `4096` | 内部受限键；`M >= 1024`，`2×4 KiB` scratch |

> `dit_h2d_ring_mode`、`dit_linear_tail_copy`、`dit_linear_tail_min_m`、`dit_linear_tail_bytes` 均位于 `RESTRICTED_OVERRIDE_KEYS`，普通用户平面（`allow_overrides=False`）不可任意覆盖。

---

## 3. 架构实现、门控契约与安全回退

### 3.1 改动文件清单

- [`src/auto_vram_accel.py`](../../src/auto_vram_accel.py)（新增）：零启动显存占用（模块导入时不 import `torch`）的独立加速模块，提供 `check_auto_vram_accel_preflight`、`check_auto_vram_accel_runtime`、`TwoTierPinnedRing`、`TailD2DCopyScratch`、`AutoVramPhase2AccelContext`。
- [`config/presets.yaml`](../../config/presets.yaml)：新增 `long_continue_20g_64g`，既有 7 个预设与默认值保持不变。
- [`src/validator.py`](../../src/validator.py)：解析 4 个受限配方键并在零显存预检阶段调用 `check_auto_vram_accel_preflight`。
- [`src/batch_scheduler.py`](../../src/batch_scheduler.py)：扩展 `phase2_bucket_key`（纳入 `auto_pin_lora`、`ring_mode`、`tail_copy`、`tail_min_m`、`tail_bytes`），防止与 `long_continue_8step_v12` 等混桶。
- [`src/engine_worker.py`](../../src/engine_worker.py)：仅在 `offloader is None`（`auto_vram` 路径）的 `_run_phase2_single_job` 采样循环外层包裹 `accel_ctx`，仅在 `pipe.cfg_guided_model_fn(...)` 期间置 `accel.set_cfg_active(True)`，`finally` 复位；请求开启时记录 `offload_stats["auto_vram_accel"]` 并打印 INFO 日志。未改动 `src/turbo_lora.py`、`src/async_offload.py`、`pinned_async`、W4A8 或 32 GiB 路径。
- [`tests/test_auto_vram_accel.py`](../../tests/test_auto_vram_accel.py)（新增，`26` 项）：覆盖默认关闭、受限键、12 项参数化拒绝、分桶隔离、运行态检查、分配失败回退、互斥锁/线程隔离/异常恢复、`QuantizedTensor` 透传与内部叶子命中、`already_pinned`/`non_contiguous`/`dtype_cast` 回退、槽回绕与忙等待、以及 R17 新增的 `F.linear` 关键字调用兼容、`Tensor.to` 跨设备与未知参数透传、环跨设备拒绝、`tail emit` 跨设备保护与异常传播、`__exit__` 清理错误不吞没且不遮蔽原异常。

### 3.2 实际运行时行为与安全约束（含 R17 加固）

1. **零侵入兼容 `turbo_lora`**：开启 `pin_memory: true` 后，208 对 LoRA 权重在挂载前已完成原生锁页；`_scoped_tensor_to` 识别 `t_self.is_pinned()` 后计入 `already_pinned_forwarded` 并原样透传。
2. **`QuantizedTensor` 外壳透传与内部叶子命中**：外层 `QuantizedTensor`（或含 `_qdata` 包装 `Parameter`）不设置 `in_plain_to` 锁并原样调用 `orig_to`；递归触达的内部普通连续 `int8` payload、`fp32` scale 及纯稠密 `torch.nn.Parameter` 叶子命中 `512 MiB` 双层环（`<= 256 KiB` 走 128 槽小环，`<= 160 MiB` 走 3 槽大环）。
3. **严格参数与同设备边界（R17 加固）**：
   - `_scoped_f_linear(*args, **kwargs)` 完整透传原始位置/关键字调用，作用域内外及其他线程均可合法调用 `F.linear(input=..., weight=..., bias=...)`。
   - `_parse_safe_to_dest` 仅拦截文档化已知签名（允许 kwargs：`device`/`dtype`/`non_blocking`/`copy`/`memory_format`）且规约设备严格等于 `ctx._target_device` 的调用；跨设备、未知 kwarg 或非支持位置参数一律原样转发 `orig_to` 并分类计数；`TwoTierPinnedRing.transfer()` 自身也拒绝跨设备复用槽事件；`TailD2DCopyScratch.emit()` 仅在 `out.device == ctx._target_device` 时触发。
4. **非阻塞复用与错误传播（R17 加固）**：
   - 每槽覆盖前先 `ev.query()`，未完成才 `ev.synchronize()` 并累计 `ring_wait_s`；提交后在当前计算流记录**非计时** `torch.cuda.Event`。生产代码不含任何计时 Event。
   - `tail emit` 异常时递增 `tail_copy_errors` 并**立即向上抛出**（绝不静默继续），外层 `finally` 完整恢复 `Tensor.to` / `F.linear` 并释放资源。
   - `TwoTierPinnedRing.release()` 执行设备级 `torch.cuda.synchronize(self._device)` 并在 `finally` 释放引用；`__exit__` 记录 `cleanup_errors` 列表，**正常退出时抛出清理/同步异常（防止吞没异步 GPU 故障），已有业务异常时仅记录不遮蔽原异常**。
5. **预检显式拒绝 vs 运行态安全回退**：
   - **预检拒绝（`ok=False`）**：非 `win32`、主机总 RAM `< 56 GiB`、预检可用 RAM `< 36 GiB`、`dit != pruned_20g_fl2va`、`offload_mode != auto_vram`、`compile_dit=True`、`enable_dope_ref=True`、`refine_enabled=True`、`vram_limit_gb != 9.0`、`pin_memory=False`、分辨率非 `832×480`、帧数非 `107`、段数不在 `1..2`、传入首尾帧或参考图条件、`tail_min_m < 1` 或 `tail_bytes` 越界。
   - **运行态回退（保留标准 `auto_vram` 并记录 `fallback_reason`）**：非 `win32`、CUDA/HIP 不可用、`gcnArchName` 非 `gfx1201`、可用 RAM `< 20 GiB`、锁页环或 GPU scratch 分配失败。

---

## 4. R04–R17 关键实证轨迹与负结果

均在同一硬件与 `ROCm 10.1.0 / HIP 7.16.26385` 软件栈下取得（R04–R15 基于 `main @ 14767aa` 临时进程验证；R16/R17 为候选分支 `perf/h3-20g-64g` 生产代码实测）：

| 轮次 | 问题 / 单变量 | 核心实测结果（注明监测粒度） | 判别结论 |
| :--- | :--- | :--- | :--- |
| **R04** | 64 GiB 能否消除 20G `auto_vram 9.0 GiB` 慢步 | 整步级：Run1 总 `859.151 s`（最慢步 `97.881 s`）；Run2 总 `505.442 s`（最慢步 `54.454 s`，全程 `Pages Out=0.0`，最低 RAM `28.751 GiB`） | **负结果**：64 GiB 避免爆内存中止，但未消除 50–98 s 慢步 |
| **R05–R07** | LoRA `pin_memory=True` + 有界双层 `512 MiB` 锁页环 | 逐块+整步：R07 D1 环命中 `9028/9048`，`seg1` 2–5 步中位降至 **`8.2215 s`**（较 R05 A `10.4590 s` 快 **`-21.39%`**），`Tensor.to >0.5 s` 慢事件 `24 → 0`；但全程仍 **`888.564 s`**（最慢步 `90.962 s`），常驻 GPU `block_0` GPU 事件耗时 `8,741.63 ms` | **部分成功**：锁页环显著加速快步，但慢停顿发生在 CPU→GPU 拷贝之外（含纯 GPU `local_attention_forward` 与常驻 `block_0`） |
| **R08** | 4 Hz ADL2 + DXGI + 关后台 `hipMemGetInfo` (B) + 每 2 块排空 (C) | 逐块：卡顿期间 `gpu_busy=100%`、`gfx_clk=3372–3386 MHz`、功耗跌至 **`93–139 W`**（正常 `262–356 W`）、Hotspot `48–54°C`、`mem_busy=0–9%`、`TDR=0`；`DXGI LOCAL` 远低于 `15.06 GiB` 预算；Run B/C 照常卡顿 | **证伪**热/功限频、DXGI/WDDM 超预算、换页、后台轮询扰动与跨块队列堆积 |
| **R09** | 块内算子事件定位 + `<1 GiB` 独立微复现 + 关 `pin_memory` / `LT=0` / `KA=0` | 逐算子：命中 `F.linear`（`qkv`/`fc1`/`fc2` 与纯 BF16 `lora_hook:F.linear #1`）；`Event.record()` 将 `bf16_lora_A` 30 次从 `22.14 ms` 放大至 **`123,616.53 ms`（`5,583×`）**；但零事件基线及 `pin=F`/`LT=0`/`KA=0` 仍偶发 `8.0–8.9 s` 停顿 | **缩小范围**：不依赖 `pin_memory`、hipBLASLt 或 `DEV_KERNARG`；高频 `Event.record()` 急剧放大概率 |
| **R10** | 移除 Python `torch.cuda.Event`（批次回收环 B、无环 C/D） | 逐块：`4/4` 条 20G P2 短测仍在 `seg1.1`（前 `2/3/11/6` 块）停顿 `6.1–10.0 s`；关 DXGI（D）仍卡顿 | **负结果**：仅移除 Python `Event` 不能解决现实 20G 停顿 |
| **R11** | `full P0→P1→P2` (A1/A2) vs `P2-only` (B1) | 逐块：`A1` 于 `285` 块卡，`B1` 于 `1` 块卡，**`A2` 仍于 `2` 块卡**；`P2-only` 系统性低估 `WDDM Ded` **`1.72–1.74 GiB`**（`11.28` vs `13.00–13.01 GiB`）且 `dit_load_s` 减半 | **负结果 + 口径约束**：跳过 P1 非确定性原因；显存与验收必须跑完整 `P0→P1→P2` |
| **R12** | 零事件 `<1 GiB` 独立微复现触发条件 + `M-chunk=4` | 微测：`copy_ + full M=12928 GEMM` **`17/17`** 组卡顿（`25/313` iters）；`non_gemm`/`no_h2d` `0/4`；改同步方式全失败；`M-chunk=4`（含 `.copy_()`）`0/4` 组卡顿（`220` iters） | **待剥离混淆变量**（同时改变分块与 `.copy_()`） |
| **R13** | 剥离 `M-chunk` 与尾随 `.copy_()` + 20G 短窗 `A1→B1→B2` | 微测：去掉 `.copy_()` 的 INT8 `M-chunk=4` 于 `iter=3` 即卡 `8,226.95 ms`；而含**尾随复制（多种不同大小合集：含 `slice_copy k=1/4` 与 `direct_plus_tiny_copy`）**的全部组 **`0/10` 卡顿（`15,100` iters）** vs 无 `.copy_()` `4/4`（Fisher `p=0.000999`）；逐块短窗 `A1` `3` 次停顿 vs `B1/B2` `0` 卡顿（`500` 块各，`seg_000` 逐位一致） | **推翻 `M-chunk`，锁定尾随复制有效**（具体纯 `4 KiB` 对照见 R14） |
| **R14** | **纯 `4 KiB` 独立对照**因果边界 + 20G 全链 `B1/B2` | 微测：`none`/`d2d_before`/`host_delay (40.2 µs)` **`4/4` 卡顿** vs 尾随 `4 KiB` `d2d_after(nb=F/T)` 与非复制 `torch.add` **`0/5` 卡顿（`9,400` iters，Fisher `p=0.007937`）**；逐块+全链 `B1/B2` 总 `250.886 / 263.606 s`、16 步 `157.457 / 157.581 s`、`0` 慢块、`175/175` 帧一致 | **边界确立**：关键在 `F.linear` 是否为等待前最后一条 GPU 命令，不限于 `copy_` 语义或 `non_blocking` |
| **R15** | 联合 R14 `tiny_d2d_copy` + R07 `512 MiB` 双层锁页环 | 逐块+全链：短测 `s1_02` `8.230 s/step`、`0` 慢块；完整 `f1_01` 总 `245.354 s`、16 步 `132.993 s`、`seg1` 2–5 中位 `8.201 s`、`0` 慢块、MP4 SHA == R14 B2 | **验证成功**：两机制正交叠加，零冲突且数值逐位等价 |
| **R16** | 产品化集成 `long_continue_20g_64g` 首次无缓存产品 E2E | **仅步级**：`125/125 pytest`、自检全过、总 `252.16 s`、16 步 `133.634 s`、`seg1` 2–5 中位 `8.2475 s`、最慢步 `9.518 s`、`0` 慢步 | 验收前审查发现 4 处签名/跨设备/异常边界待修 |
| **R17** | 修正 R16 边界漏洞 + 补测 + 最终无缓存产品复验 + 合并 | **仅步级**：`130/130 pytest`、自检全过、总 **`224.45 s`**、16 步 **`133.195 s`**、`seg1` 2–5 中位 **`8.2425 s`**、最慢步 **`9.514 s`**、`0` 慢步、MP4 SHA == R07 D1 | **通过并合入本地 `main`** |

### 历史口径与勘误备注

- R05 早期非可重入 `Tensor.to` 追踪曾将 `QuantizedTensor` 外壳与内部 `int8` 叶子重复计字节（误报 `51,499 MiB`，实际单步接触物理字节为 `17,173–17,174 MiB`），且 R06 C1 的 `31` 条 `>0.5 s` 记录实为 `24` 个独立外层事件。R07 起已修正。
- `14.5 GiB` 门槛位于 `src/validator.py`（整模 `pinned_async`），`src/async_offload.py` 内文件阈值针对 W4A8 direct 路径，二者不可混淆。
- 已知历史告警 `Turbo LoRA skipped 51 shape-mismatched module(s)`（`adaln_proj.linear`）贯穿 R04–R17 且可正常推理，本专项未修改、未屏蔽。

---

## 5. R14 基线 vs R15 实验联合 vs R16/R17 产品实测对比

全部运行均为无缓存完整 `P0→P1→P2→P3A→P3B`、`pruned_20g_fl2va`、`auto_vram 9.0 GiB`、`52:422`、`pin_memory=True`（`208` LoRA 对）、`832×480`、`107f×2`（`39f` 重叠、有效 `175f`）、`seed=201`、同一茶园无人无音乐提示词。

| 指标 | R14 `B1`（无环） | R14 `B2`（无环） | R15 `f1_01`（实验联合） | R16 `p1_01`（产品初版） | **R17 `p1_01`（修正后产品）** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **执行入口 / 监测粒度** | 临时 hook / **逐块+整步** | 临时 hook / **逐块+整步** | 临时 hook / **逐块+整步** | 纯生产 / **仅步级** | 纯生产 / **仅步级** |
| **总墙钟 (s)**（含 P0–P3B） | `250.886` | `263.606` | `245.354` | `252.160` | **`224.450`** |
| **P0 / P1 / P2 (s)** | `0.0 / 14.62 / 177.21` | `0.0 / 14.77 / 179.72` | `0.0 / 14.49 / 152.05` | `0.0 / 18.34 / 155.83` | `0.0 / 18.41 /` **`155.47`** |
| **P3A / P3B (s)** | `33.69 / 12.36` | `43.66 / 12.43` | `42.14 / 23.42` | `52.55 / 12.62` | `25.40 / 12.51` |
| **采样 16 步合计 (s)** | `157.457` | `157.581` | `132.993` | `133.634` | **`133.195`**（vs R14 均值 **`-24.324 s / -15.44%`**） |
| **`seg1` 步 2–5 中位 (s)** | `9.775` | `9.743` | `8.201` | `8.2475` | **`8.2425`**（`8.22 ±5%` 内，`+0.27%`） |
| **`seg1` / `seg2` 2–8 步中位 (s)** | `9.756 / 9.719` | `9.740 / 9.742` | `8.214 / 8.243` | `8.254 / 8.291` | **`8.251 / 8.243`** |
| **最慢单步 (s) / 慢步(≥12s)** | `10.956` / `0` | `11.325` / `0` | `9.454` / `0` | `9.518` / `0` | **`9.514` / `0`** |
| **慢块(≥2s，仅逐块测量轮次)** | `0`（800 块） | `0`（800 块） | `0`（800 块） | N/A（仅步级） | N/A（仅步级） |
| **环命中 / 回退 / 等待 (s)** | N/A | N/A | `9028 / 20 / 0.0939` | `9028 / 20 / 0.0765` | **`9028 / 20 / 0.0706`** |
| **LoRA 已锁页透传 / `event_sync`** | N/A | N/A | `6656 / 4` | `6656 / 4` | **`6656 / 4`** |
| **尾随 4 KiB 命中 / 遗漏 / 错误** | `9648 / 1232 / 0` | `9648 / 1232 / 0` | `9648 / 1232 / 0` | `9648 / 1232 / 0` | **`9648 / 1232 / 0`** |
| **`WDDM Ded / Shared` 峰 (GiB)** | `13.0820 / 2.5057` | `13.5040 / 2.5057` | `13.4998 / 2.8621` | `13.5062 / 2.8621` | **`13.0170 / 2.8624`** |
| **`DXGI Local / NonLocal` 峰 (GiB)** | `11.3948 / 2.2906` | `11.3948 / 2.3213` | `11.3948 / 2.6470` | `11.3948 / 2.6470` | **`10.8897 / 2.6470`** |
| **P2 后 RAM / 最低可用 RAM(外/内)** | `50.871 / 27.461 / 26.999` | `50.832 / 29.002 / 27.875` | `50.798 / 28.113 / 27.391` | `50.877 / 27.528 / 27.370` | **`50.914 / 26.811 / 27.309`** |
| **最低提交余量 (GiB) / Pagefile% / Pages Out** | `13.306 / 7.337% / 6110.39` | `13.337 / 7.320% / 0.0` | `12.896 / 7.266% / 0.0` | `12.825 / 7.271% / 1145.6` | **`12.775 / 7.202% / 0.0`** |
| **ADL2 最高温 E/H/V (°C) / 功耗** | `54/80/64 / 586 W` | `53/79/64 / 554 W` | `51/82/62 / 567 W` | `53/80/62 / 602 W` | **`53/79/62 / 463 W`** |
| **TDR / 中止 / `cleanup_errors`** | `F / F / N/A` | `F / F / N/A` | `F / F / N/A` | `F / F / N/A` | **`F / F / []`** |
| **`seg0` / `seg1` vs R07 D1 / 帧一致** | `T / T / 175` | `T / T / 175` | `T / T / 175` | `T / T / 175` | **`T / T / 175`**（MP4 SHA == R07 D1） |

- **R17 逐 16 步明细（秒）**：
  - Seg 1 (1–8): `[9.514, 8.231, 8.251, 8.234, 8.251, 8.252, 8.215, 8.254]`
  - Seg 2 (1–8): `[8.306, 8.242, 8.261, 8.254, 8.233, 8.244, 8.243, 8.210]`
- **R17 成片与指纹**：`2.408 MB`，`832×480` `h264 24.0 fps`，`175/175` 帧（`trim=0`，`7.292 s`），音频 `aac 32000 Hz 2ch`（`7.296 s`，RMS `0.066796`，Peak `0.40586`，非静音），SHA256 `07e34c6704b668ddbffab969d1c023698dbd2657c38706f828b8fa7e0f051cc4`（**与 R07 D1 完全相等**，`audio_max_abs_diff=0.0, corr=1.0`；相对 R14 B2 / R15 `f1_01` 视频 `175/175` 零像素差 `PSNR=inf`、音频 `max_abs_diff=0.001504, corr=0.999999`）。`seg_000=e723510a0eafc16983072afdd2769862937c11d8ab70b3b26fe446f320a17de8`、`seg_001=c60e0ce558075a0c88e1de990e99ecd5d0622eb2f6847735a36ae33ce83c2fab`。
- **总时间与采样时间区分**：`P3A` 在 R14–R17 间出现 `25.40–52.55 s` 波动、`P3B` 出现 `12.36–23.42 s` 波动，因此衡量本优化核心收益请以 **采样阶段（16 步合计 / `P2` / `seg1` 2–5 步中位）** 为准；总墙钟受 VAE/封装与桌面调度自然波动影响。

---

## 6. 边界、局限与机制声明

1. **未定位底层驱动根因**：本专项确立了“在当前 Windows 10 + RX 9070 XT `gfx1201` + `ROCm 10.1.0` / `HIP 7.16.26385` 下，紧接 `F.linear`（`M >= 1024`）追加 `4 KiB` GPU 操作可消除观测到的 `8–11 s` 停顿”的**输入-输出行为边界**；未读取或反汇编闭源驱动与 `third_party/` 源码，**不**将其定性为已证实的 “GPU fence” 实现或已确认的 AMD/ROCm 驱动缺陷。
2. **不宣称相对 32 GiB 的严格加速倍数**：历史 32 GiB `9.0 GiB` 基线在 Seg 1 中断且无全程数据，32 GiB `12.0 GiB` 属于不同预算、异构批与旧提交，不将跨轮数字包装为“升级 64 GiB 提速 X 倍”。
3. **监测粒度局限**：R16/R17 纯生产入口复验为**整步级**监测（无逐块 hook，以保持生产路径零扰动），无法据此宣称全程逐块测量了每一个 DiT block 的内部耗时；逐块证据来自 R14/R15。
4. **未覆盖矩阵（预设已显式锁定）**：未验证非 `832×480` 分辨率、非 `107f`、`segments > 2`、多种子/多提示词、连续多 job 批处理、`first_frame`/`last_frame`/`ref_image`、`enable_dope_ref=True`、`refine_enabled=True`、`compile_dit=True` 或 `fast_w4a8_4step`。`WDDM Dedicated` 在 R14–R17 间最高达 `13.5062 GiB`（距 `14.2 GiB` 红线留余约 `0.69 GiB`），桌面显存占用偏高时需留意余量。未来升级 ROCm/驱动后应复测原生路径是否仍需要 `dit_linear_tail_copy`。
5. **已知告警保留**：`Turbo LoRA skipped 51 shape-mismatched module(s)` 为 `pruned_20g_fl2va` 与 `turbo_8s` 已知形状差异，已原样保留。

---

## 7. 复现与回归验证预期

### 7.1 零显存单元测试

```powershell
python -m pytest tests -q
```

- **预期**：`130 passed`（其中 `tests/test_auto_vram_accel.py` 包含 `26` 项边界、透传、跨设备与异常恢复测试；既有 2 条无害警告：`env_guard` 集合导入顺序提示、CPU Mock 测试下 `allocator_max_split_scope unavailable`）。

### 7.2 实机全链路验收预期指标（`long_continue_20g_64g`，`seed=201`，`832×480`，`107f×2`，无缓存）

| 核验项 | 预期范围 / 判据 |
| :--- | :--- |
| `offload_stats.auto_vram_accel.active` | `true`（`ring_active=true`, `tail_copy_active=true`, `fallback_reason=null`, `device_arch="gfx1201"`, `cleanup_errors=[]`） |
| `dit_layer_states` / `lora_stats.pinned_pairs` | `52` 常驻 / `422` 流送 / `208` 锁页 LoRA 对（`51` skipped warning 正常） |
| `ring_hits` / `tail_copy_hits` / `tail_copy_errors` | `9028`（`3016L+6012S`，`ring_fallbacks=20`）/ `9648` / `0` |
| `seg1` 步 2–5 中位 / 16 步合计 / 最慢步 | `~8.22 s`（`±5%`）/ `~133–134 s` / `< 12 s`（零多秒停顿） |
| `WDDM Adapter Dedicated` 峰 / 末 `torch alloc` / P2 后 RAM | `< 14.2 GiB`（实测 `13.017–13.506 GiB`）/ `<= 0.1 GiB`（`0.0781`）/ `>= 10 GiB`（`~50.9 GiB`） |
| 成片 PyAV 全量解码 | `832×480` `24 fps` `h264` `175` 帧（`trim=0`），`aac 32000 Hz 2ch` `7.296 s` 非静音 |
