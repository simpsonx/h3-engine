# Stage6 与 64 GiB 内存下的 20G DiT 优化

本文档记录本地 `main` 相对远端 `fe97635` 的完整更新内容（不设定版本号、不打标签）。详细数据、实验过程与复现预期见仓库内正式优化文档 [docs/optimization/h3_20g_64g_optimization.md](docs/optimization/h3_20g_64g_optimization.md)，预设用法与环境说明见 [README.md](README.md)。

---

## 更新内容

### 1. Stage6 结构解耦与 Phase 2 显存管理修复（`501e545`、`14767aa`）

- **模块解耦（`501e545`）**：从 `src/engine_worker.py` 与 `src/async_offload.py` 中拆分出独立模块 `src/compile_backend.py`、`src/model_loading.py` 与 `src/stage_resources.py`，并新增结构回归测试 `tests/test_stage6_structure.py`。
- **Phase 2 refine 分配器作用域与 GC 修复（`14767aa`）**：在 `src/env_guard.py` 与 `src/engine_worker.py` 中为 Phase 2 refine 阶段补齐 `512 MB` 分配器分块上限作用域及步末 GC 清理，并新增 `tests/test_allocator_scope.py`。

### 2. 64 GiB 内存下的 20G DiT 显式加速预设 `long_continue_20g_64g`（`83394d3`、`6c7b9fb`、`3adf69f`、`dcfce02`）

- **显式启用与严格边界**：新增预设 `long_continue_20g_64g`（`config/presets.yaml`），不改动既有 7 个预设与默认行为，不修改、不绕过 `14.5 GiB` 整模 `pinned_async` 门禁。该预设锁定于 Windows 10 + ROCm `gfx1201`、`64 GiB` 级内存（预检总 RAM `>= 56 GiB`、可用 RAM `>= 36 GiB`；运行态可用 RAM `>= 20 GiB`）、`pruned_20g_fl2va`（约 `19.53 GiB` `int8_convrot`）、`auto_vram`（`vram_limit_gb=9.0`）、`pin_memory=True`（208 对 Turbo LoRA）、`832×480`、`107` 帧、`1..2` 段纯文生音视频，禁止首尾帧/参考图/DopeRef/refine/`compile_dit`/`pinned_async`；**不可在 32 GB RAM 主机直接套用**。
- **两项受限作用域正交机制（`src/auto_vram_accel.py`）**：
  - **512 MiB 有界双层锁页环（`TwoTierPinnedRing`）**：`3×160 MiB` 大槽 + `128×256 KiB` 小槽，配合每槽非计时 `torch.cuda.Event` 与 `query()` 优先等待；`QuantizedTensor` 外壳原样透传、内部普通连续叶子命中锁页环，已锁页 LoRA 权重原样转发。不锁定 `19.53 GiB` 整模。
  - **尾随 `4 KiB` 同流 D2D 复制（`TailD2DCopyScratch`）**：在 `cfg_guided_model_fn` 内、目标计算设备上 `M >= 1024` 的 DiT `F.linear` 调用后，对两块独立 `4 KiB` `uint8` GPU scratch 执行 `dst.copy_(src)`，不触碰模型输出、不改变精度与控制流。
- **校验、分桶与工程加固**：
  - `src/validator.py` 将 `dit_h2d_ring_mode`、`dit_linear_tail_copy`、`dit_linear_tail_min_m`、`dit_linear_tail_bytes` 列为 `RESTRICTED_OVERRIDE_KEYS` 并执行零显存预检；`src/batch_scheduler.py` 扩展 `phase2_bucket_key` 避免与 `long_continue_8step_v12` 等混桶；`src/engine_worker.py` 仅在 `auto_vram` 路径包裹启用并输出命中统计。
  - R17 加固：`_scoped_f_linear(*args, **kwargs)` 完整透传位置/关键字调用；`_parse_safe_to_dest` 仅拦截已知合法签名且严格命中目标设备的 `Tensor.to`，环与 `tail emit` 均保护同设备；`tail emit` 异常向上抛出并经 `finally` 完整恢复 hook；`TwoTierPinnedRing.release()` 使用设备级同步，`__exit__` 记录 `cleanup_errors` 且不吞没异步 GPU 故障、不遮蔽原始业务异常。
  - 新增 `tests/test_auto_vram_accel.py`（`26` 项零显存边界、跨设备、关键字透传与异常恢复测试）。
- **文档更新**：新增并版本化 `docs/optimization/h3_20g_64g_optimization.md`，更新 `README.md` 顶部硬件告警与 §1 引言以准确区分历史 32 GB 基线与 `64 GiB` 专项。

---

## 验证结果与已知局限

- **测试套件**：`pytest tests -q` **`130 passed, 2 warnings`**（相较历史 `95/95` 基线含 Stage6 与 64G 新增回归测试；2 条警告为集合导入顺序与 CPU Mock 下 `allocator_max_split_scope unavailable`），`git diff --check` 通过。
- **R17 单一场景纯生产入口无缓存复验**（`long_continue_20g_64g`、`832×480`、`107f×2`、`seed=201`，`ROCm 10.1.0 / HIP 7.16.26385 / PyTorch 2.14.0+rocm10.1.0` / RX 9070 XT `gfx1201` / `63.903 GiB` RAM，**步级监测口径**）：
  - `seg1` 步 2–5 中位 **`8.2425 s/步`**，16 步合计 **`133.195 s`**（最慢步 `9.514 s`，`0` 慢步），全程墙钟 **`224.45 s`**（`P2=155.47 s`、`P3A=25.4 s`、`P3B=12.51 s`）。
  - 加速命中：`ring_hits=9028`（`3016L + 6012S`，`ring_fallbacks=20`）、`already_pinned_forwarded=6656`、`tail_copy_hits=9648 / misses=1232 / errors=0`、`cleanup_errors=[]`。
  - 等价性与安全：两段潜空间逐位 `0.0` 误差，输出 `175/175` 帧（`PSNR=inf`）且 MP4 SHA256 与参考成片一致（音频 `max_abs_diff=0.0`、`corr=1.0`）；`WDDM Dedicated` 峰 `13.017 GiB`（R16 初次产品复验峰 `13.5062 GiB`），`Pages Output/sec=0.0`，结束 `torch allocated=0.0781 GiB`，P2 后可用 RAM `50.914 GiB`，`TDR=False`。
- **已知局限与告警**：
  - **未证实底层驱动根因**：本专项仅确立了当前硬件与 `ROCm 10.1.0 / HIP 7.16.26385` 下“尾随 `4 KiB` GPU 操作可消除观测到的 `8–11 s` 停顿”的输入-输出行为边界，未读取或反汇编闭源驱动与第三方源码，不将推测表述为已确认驱动缺陷。
  - R17 验证基于单一场景/分辨率/种子与步级监测（未做逐块 hook 采样），亦不宣称相对历史 32 GB 的严格加速倍数；已知的 `Turbo LoRA skipped 51 shape-mismatched module(s)`（`adaln_proj.linear`）告警原样保留。

---

## 贡献分工

- **本人（项目作者）**：提出优化目标与排查方向，将主机内存从 32 GB 升级到 64 GiB，并提供 AMD Radeon RX 9070 XT 实机环境与关键决策（包括明确优先排查 20G CPU 卸载、在不升级重构环境的前提下定位方案、授权合并与清理及本次发布）。
- **GPT（Codex）**：负责假设与实验设计、调度 Antigravity、跨轮证据交叉核验与勘误审计、代码审查（包括 R16/R17 边界漏洞与文档规范复查）以及最终验收。
- **Gemini（Antigravity）**：负责具体程序与优化实现（`src/auto_vram_accel.py` 及预设/校验/分桶/回归测试等）、硬件监测脚本与实机试验（R01–R17）、回归与端到端验证、文档整理以及 Git 集成与发布。
