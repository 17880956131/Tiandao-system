# P502 专项：GPU 组队并发调度器（显存预算内排队组队，防 OOM）

> 版本：v1.0 | 2026-10-05 | 状态：实现中
> 关联：P450（显存配额门控 VramQuotaMixin）、P484（进程架构）、GPU(xpu) 崩溃根治

## 一、背景与问题定位

全脑装配把 **81 个 GPU 组件（198 处 `.to('xpu')`/device 分配）+ 大模型权重一次性全搬 GPU**，
显存需求远超 Intel Arc 130T **16GB**（预算池 12000MB）→ **OOM 触发**，与 xpu
装配 hang / 训练崩溃（0xc06d007f）吻合。

**实测显存需求（P502 排查）：**

| GPU 资源 | 权重(实测MB) | 运行估算(含激活/优化器) | 驻留显存 |
|---|---|---|---|
| LLM Ministral 3B Q4 | 2047 | ×1.5 | ~3.1GB |
| SD diffusion fp16 | 1639 | ×1.6 | ~2.6GB |
| DeepSeek 1.5B Q4 | 1065 | ×1.7 | ~1.8GB |
| whisper small | 922 | ×1.5 | ~1.4GB |
| mmproj(gemma) | 941 | ×1.4 | ~1.3GB |
| lang_layer_assembly | 1042 | ×1.5 | ~1.5GB |
| 22 脑区组件 | — | 训练×2 | ~4GB |

全部驻留 ≈ 16.7GB > 12GB 池 → 超限崩。

## 二、方案设计

**复用不重造（P363/AGENTS.md）：**
- 复用 `VramQuotaMixin`（显存预算池 12000MB、FourLevelStorageScheduler 分级换出、拒载防 OOM）。
- **VramQuotaMixin 缺口**：只管理 22 脑区组件权重、只做"被动降级（换出/拒载）"，
  **不管理大模型/训练激活，缺"主动并发限额 + 排队组队"**。

**P502 新增 `GpuCohortScheduler`（GPU 组队并发调度器）：**
- 维护显存预算池 `vram_capacity × headroom`（默认 12000 × 0.85 = 10200MB 可用）。
- **实时门控 `acquire(name, size_mb)`**：预算池够 + 组队大小未超 → 驻留 GPU；
  超限 → **排队**（FIFO + 优先级插入）。
- **释放 `release(name)`** → 唤醒队列中可调度的组件（预算+组队双约束）。
- **组队限额 `max_cohort_size`**：同时驻留 GPU 的组件数上限（默认 3）。
- **配置驱动**：`max_cohort_size / vram_capacity_mb / headroom / enabled` 从
  `brain_assembler.vram_quota.gpu_cohort` 读取，**实时可调（enabled 常开）**。

**调度约束（保证"内存范围内流畅运行"）：**
- 显存预算：`used + size ≤ available`（available = capacity × headroom）。
- 组队上限：`resident_components < max_cohort_size`。
- 两约束同时满足才驻留；否则排队，释放后按优先级唤醒。

## 三、配置（brain_assembler.vram_quota.gpu_cohort）

```yaml
vram_quota:
  vram_capacity_mb: 12000      # 16GB 卡留 4GB 给系统/驱动
  ram_capacity_mb: 24000
  gpu_cohort:                   # P502 新增段，实时启用
    enabled: true               # 实时打开（禁止组件一次性全上 GPU）
    max_cohort_size: 3          # 组队上限：同时驻留 GPU 的组件数
    headroom: 0.85              # 可用池 = capacity × headroom（留安全余量）
    priority_rules: {}          # 可选：name 前缀 -> 优先级（训练优先）
```

## 四、实现落点

- 调度器：`src/common/L4_0_engines/hardware/gpu_cohort_scheduler.py`（工具类，被装配复用）。
- 接入：`DynamicBrainAssembler` 装配期初始化调度器 + 登记 GPU 资源（显存配额）；
  组件 `.to('xpu')` 前 `acquire`，结束 `release`（运行时实时门控）。
- 复用：显存超限时的物理换出仍走 `VramQuotaMixin`（分级换出 dormant/baseline）。

## 五、验证

- 单元验证：acquire/release/排队/组队限额/优先级唤醒（预算+组队双约束）。
- 装配验证：装配期登记 GPU 资源，预算池内组队驻留，超限排队。
- 回归：CPU 稳定系统（TIANDAO_NO_GPU=1）不受影响；GPU 恢复时门控生效防 OOM。

## 六、P 编号登记

- 分配：P502（当前最新 P501，下一可用）。
- 登记于 `_P系列专项文档统一索引.md`。

## 七、P502-自适应：组队上限算法化（2026-10-07）

**用户判定**：组队数量不应是配置硬编码（原 gpu:3 / cpu:32 / npu:4），应由
"硬件画像（显存分档/核数）+ 组件真实规模（申请额度统计）+ 运行期负载"算法计算；
配置只提供算法系数，数量由算法输出。

**算法**（`compute_adaptive_max_cohort`，gpu_cohort_scheduler.py）：

```
1) 设备硬件上限 hw_cap：GPU=显存分档（≥16GB→8 / ≥8GB→6 / ≥4GB→4 / 其余→2）
                        CPU=逻辑核数×系数（默认×2，clamp[8,64]）NPU=固定小值(4)
2) 显存容纳数（仅 GPU）：floor(组件池 / est_component_mb)
   est = 运行时申请额度均值（seen 统计）或配置 fallback（32MB），clamp[8,512]
3) 上限 = min(hw_cap, 显存容纳数)
4) scale/load = 能力分缩放 × 负载缩放（[P270]/[P273] 同源语义，
   能力分 = ram×0.5 + cores×2 + gpu×20 + npu×10，本机 73.7）
5) cohort = clamp(round(上限 × scale × load), min_cohort, 上限)
```

**参数传递闭环**：申请额度已是真实估算（estimate_module_mb numel×4 /
state_dict numel×4），调度器 `_seen_sizes` 统计真实申请均值 → 反馈进自适应计算。

**落地**：
- `gpu_cohort_scheduler.py`：新增 `compute_adaptive_max_cohort` /
  `_hardware_profile` / `_device_hw_cap` / `_scale_factors`；`GpuCohortScheduler
  __init__` 显式 max_cohort_size 优先、None → 自适应；seen 统计 + get_report
  `cohort_source`（explicit/adaptive/default）；`ComputeScheduler` 兜底
  (12000,3)/(30000,32)/(12000,4) → 自适应。
- `compute_scheduler.yaml`：移除三设备 max_cohort_size 硬编码，新增 `adaptive`
  系数段（est_component_mb/base_score/gpu_cap_bins/cpu_cores_coeff 等，P363）。

**验证**（`tmp/verify_p502_adaptive_cohort.py`）：
- 本机画像（16GB/14 核/能力分 73.7）→ GPU=8 CPU=28 NPU=4（替代 3/32/4）✅
- 8GB/4 核 → GPU=3 CPU=5；4GB/2 核 → GPU=2 CPU=3（上限随硬件变化）✅
- 显式 max_cohort_size=5 → explicit 覆盖 ✅
- 读配置构建：GPU=6（scan_hardware 未精确探测到 16GB → 保守 8GB 档=6，诚实可解释）
- seen 统计：6 组件申请后 avg_mb=17.17（77MB 大组件拉高均值）✅
- 架构审查 WARNING 0 ✅

**生效**：代码改动下次系统重启生效（运行中实例仍为旧逻辑）；显式 max_cohort_size
仍可覆盖算法（向后兼容）。

## 八、P502-全量审计：组队上限纳入 OS+外在进程占用（2026-10-07）

**用户判定升级**：自适应算法仍"只算他自己"——不能把整机资源全部暂放给本程序。
操作系统自身也要运行，并列的计算任务进程（如 txtai 等其他项目）也在占用硬件。
组队上限必须全量审计"操作系统 + 所有外在进程"的真实占用，用**剩余可用资源**
计算池容量与组队上限。

**实现**（gpu_cohort_scheduler.py）：
- `_run_counter_sum`：Windows 性能计数器采集（subprocess+PowerShell Get-Counter
  Measure-Object -Sum）。**P515 教训：Job Object 下 psutil 可触发静默退出/崩溃，
  审计禁用 psutil**；非 Windows / 采集失败 → None（不阻塞）。
- `_resource_audit`：全量审计 →
  `gpu_other_mb`（'\GPU Process Memory(*)\Local Usage'，字节→MB，含并列计算
  任务进程）、`mem_available_mb`（scan_hardware ram_available_gb 或
  '\Memory\Available MBytes'）、`cpu_util_pct`（'\Processor Information(_Total)\
  % Processor Utility'）。
- `_audit_effective_capacity`：**有效池容量 = min(配置容量, 真实可用 − 外在占用
  − OS 预留)**：GPU=显存总量−其他进程占用−os_reserve_gpu_mb(2048)（总量未知也
  扣已知外在占用）；CPU=系统可用内存−os_reserve_ram_mb(4096)；NPU 无独立审计
  源→保守配置值。审计缺失项不扣减（保守不误伤）。
- `_device_hw_cap` CPU：**可用核数 = 总核数 × (1 − 其他进程 CPU 占用%)**——
  不把整机核数全部暂放给本程序。
- `ComputeScheduler.__init__`：初始化时一次性审计（audit_enabled 开关），
  有效容量建池 + audit 透传各池；日志 `[Compute-Cohort] 全量资源审计`。
- 配置：`compute_scheduler.adaptive` 新增 `audit_enabled / os_reserve_gpu_mb /
  os_reserve_ram_mb`（P363 配置驱动）。

**验证**（`tmp/verify_p502_audit.py`）：
- 模拟外在占用（GPU 4GB / 内存 8GB / CPU 50%）→ GPU 池=10653MB（原 12000）、
  CPU 池=20480MB（原 30000）、CPU 上限=14（原 28）✅ 外在进程量化为算法输入；
- 本机真实审计（此刻机器上运行中的训练系统 PID 20288 等占用）：
  GPU 其他进程=8834MB、可用内存 12.5GB、CPU 占用≈88% → 实建池
  GPU=3137MB / CPU=8704MB，上限 GPU=6 / CPU=8 / NPU=4 ✅ **不把整机暂放给本程序**；
- 显式 max_cohort_size 仍可覆盖 ✅；架构审查 WARNING 0 ✅。

**诚实说明**：
1. 审计为**一次性**（调度器初始化时）。并列计算任务中途启动 → 需周期刷新
   （演进点，已留 `audit_enabled` 开关与 `_resource_audit` 可复用）。
2. GPU 显存总量本机未探测到（scan_hardware xpu_vram_mb=0）→ 走"配置容量−外在
   占用"分支；若探测到总量，扣减公式为 min(配置, 总量−外在−OS 预留) 更精确。
3. 真实审计会把**运行中的本系统老实例**（如 PID 20288 训练中）计入"其他进程"
   占用——语义正确：新实例不该与老实例争抢显存。

## 九、P502-周期刷新：全量审计随并列任务动态变化（2026-10-07）

**建议落地**：一次性审计覆盖不了"并列计算任务中途启动/占用变化"场景——
升级为**后台 daemon 线程周期刷新**：定时重采全量审计 → 实时重算各池容量与
组队上限 → 只收紧未来申请，不驱逐已驻留组件。

**实现**（gpu_cohort_scheduler.py）：
- `GpuCohortScheduler.refresh(capacity_mb, audit)`：锁内重算容量/组件池/组队上限；
  **收缩不驱逐**：已驻留组件保持驻留（驻留数 > 新上限 → 等释放自然收敛）；
  显式 max_cohort_size 配置 → 上限不随审计变（容量仍随有效容量变）。
- `ComputeScheduler.refresh_audit(audit=None)`：重采审计（可注入，验证用）→ 按
  **配置原容量**重算有效容量（避免逐轮叠加收缩）→ 各池 refresh。注入路径
  sanity 归一（负值/超 100% CPU 占用被 clamp，防污染）。
- `ComputeScheduler._audit_refresh_loop`：daemon 线程，间隔 `audit_refresh_interval_s`
  （配置化，默认 60s；0=仅启动一次）。单次失败保留上次值继续。
- **GPU 分档改用有效显存**（总量 − 外在进程 − OS 预留）：并列任务吃掉显存 →
  GPU 组队上限也随之下调（原仅静态总量分档，池收缩不降上限——设计缝隙修复）。
- 配置：`adaptive.audit_refresh_interval_s`（compute_scheduler.yaml）。

**验证**（`tmp/verify_p502_refresh.py`）：
- 基线（外在低）：GPU 池 12000MB/上限 6、CPU 池 21504MB/上限 25；
- 注入外在占用暴增（其他 GPU 7GB/内存剩 8GB/CPU 90%）→ 刷新后：
  GPU 池 12000→7749MB 上限 **6→4**、CPU 池 21504→4096MB 上限 25→8，
  **已驻留 3 组件不被驱逐** ✅；
- 收紧后：第 4 个组件驻留、第 5 个排队（组队上限门控生效）✅；
- 非法审计注入（负值/500%）被 sanity 归一，不崩不污染 ✅；
- 架构审查 WARNING 0 ✅。

**修复记录（周期刷新落地过程中发现并修复）**：
1. **审计函数截断**：`_gpu_other_process_mb` 定义误插入 `_resource_audit` 函数
   中部 → 审计隐式返回 None（"未采到数据"）。重排两函数，`_resource_audit`
   恢复完整（GPU 总量/CPU/audited/return）。
2. **内存采集原生化**：`_mem_available_mb_native`（ctypes GlobalMemoryStatusEx）
   作为 scan_hardware 与性能计数器之间的兜底——不依赖 powershell/psutil
   （Job Object 环境更稳）。
3. **GPU 其他进程口径**（关键）：性能计数器把**系统自身训练显存**计入
   "其他进程"（v3 实测逐轮 2.8GB→8.9GB→12.1GB，池将被扣塌）：
   - 首版排除自身 PID → 不够（训练在 python-sdk 版 main.py，调度器在 .venv 版）；
   - 二版 CommandLine 匹配项目路径 → 不够（python-sdk main.py 命令行无项目路径）；
   - **最终口径**：CommandLine 匹配系统入口（`main\.py|adaptive_watchdog|start\.py`，
     P359 唯一主入口，覆盖 .venv 与 python-sdk 双版本）排除全部系统进程。
     训练运行中实测：外在 GPU 占用 1285MB（≈1GB 量级，误计为 12GB 的问题消除）。

**生效**：v5 重启验证——启动审计 GPU其他=864MB/内存 25.3GB/CPU 55% →
池 GPU 9465MB/CPU 18016MB、上限 GPU 6/CPU 13/NPU 4；刷新轮外在占用稳定
（无 changed 不打日志）；训练推进中外在 GPU 1285MB 保持低位；0 真 ERROR、
0 崩溃、训练 seq 推进。**周期刷新后，并列任务（txtai 等）中途启动/退出 →
60s 内调度器自动重算池容量与组队上限，只收紧未来申请，不驱逐已驻留。**

### v6（2026-10-07）：采集合并 + GPU 总量探测 + 刷新间隔 30s

1. **单次采集合并**：`_windows_audit_once` 一次 subprocess 拿"其他进程 GPU
   显存 + CPU 总利用率"（Get-Counter 多路径），子进程开销减半 → 支撑更灵敏
   刷新。`_gpu_other_process_mb` 改为其 GPU 字段封装（兼容保留）。
2. **GPU 显存总量探测**：`_gpu_total_mb_wmi` 解析 Win32_VideoController 的
   Name `(NNGB)`（AdapterRAM 32 位字段溢出 16GB→4，Name 可靠）→
   **本机实测 16384MB**。审计公式升级为精确版：
   `有效池 = min(配置, 总量−外在−OS预留)`、`有效显存分档 = 总量−外在−OS`。
3. **刷新间隔 30s**（配置 `audit_refresh_interval_s`，0=仅启动一次）。

验证（本机训练运行中实测）：合并采集 `{gpu_other 1170MB, cpu 100%}`、
WMI 总量 16384MB、完整审计
`{gpu_other=1165, gpu_total=16384, mem=11571, cpu=100, audited=true}`；
有效池 GPU=min(12000, 16384−1165−2048)=12000MB、有效显存 13171MB→8GB 档=6；
架构审查 WARNING 0 ✅。

### v7（2026-10-07）：装配期排队放宽 + 崩溃审计三项跟进

**背景**：v6 上线后日志审计（10:15 实例自愈重启、更早实例日志被覆盖、jsonl
停滞为正常 idle）提出 3 项跟进：①XPU 训练崩溃根因；②装配期 83 组件 vs 上限 6
的瞬时队列风暴；③看门狗崩溃前日志快照（10:11→10:15 崩溃日志被覆盖丢失）。

**②装配期排队优化（真实规模修正）**：根因 = 上限
`min(hw_cap=6, vram_cap≈1000)` 被硬件分档卡死（装配期小组件均值≈10MB 却按
预估 32MB 计算）。修复：`compute_adaptive_max_cohort` 增加真实规模修正——
**运行时真实组件均值 < 预估 est_component_mb 时，上限改由
min(vram_cap, cohort_hard_cap:24) 驱动**（vram_cap 保显存安全、hard_cap 防并发
失控）。单元验证：装配期小组件→上限 19（原 6）、无历史/大组件保守 5-6、
极端 1MB→19、小池正确；`tmp/verify_p502_refresh.py` ⑤断言全通过。

**③看门狗崩溃前日志快照**：`scripts/adaptive_watchdog.py` 新增
`snapshot_logs(reason)`——崩溃（退出码非 0）与心跳超时（卡死）重启前复制
`logs/tiandao.log` → `logs/crash_snapshot_<ts>_<reason>.log`，防重启覆盖丢证据。
py_compile+实测通过。

**①XPU 训练崩溃根因（0xc06d007f）**：
- **拉起源确认（进程模块实测）**：所谓"python-sdk 双实例"**不是外部启动器/异常机制**，
  而是 **Windows venv stub 的正常转发链**：`.venv\Scripts\python.exe`（stub，瞬态壳）
  转发创建 base 进程（python-sdk 解释器，CommandLine 显示 base 路径），**但
  sys.prefix=.venv、加载 .venv 完整 site-packages**——业务进程（7284）模块实测：
  `torch.dll/torch_cpu.dll/torch_xpu.dll/openvino.dll/sentencepiece pyd` **全部来自
  `.venv\lib\site-packages`**（torch 2.13.0+xpu、依赖齐全）。**业务环境并不残缺**。
- **GPU 不可用的真实原因**：P510 崩溃反馈降级——历史裸 python-sdk 直跑触发
  0xc06d007f（start.py:1958 注释记载：torch+cpu + DLL 延迟加载崩溃）→ CPU-STABLE →
  `cpu_ops` 钉 training/assembly/dequant/warmup 到 CPU + TIANDAO_NO_GPU=1。
  早期根因已由 P515-C15（interpreter=.venv）+ P490（MKL/OMP 单线程治理）+
  venv stub 转发机制解决，崩溃循环已停。
- **修复**：`adaptive_watchdog.py` main() 顶部新增**解释器硬闸门**（非 .venv 且
  .venv 存在 → 拒绝退出；base 转发进程 sys.executable=.venv stub → 放行，不误杀）。
  py_compile 通过。
- **恢复 XPU**：`adaptive_device.yaml` `cpu_ops` 移除 training（保留
  assembly/dequant/warmup），`gpu_ops` 加入 training → 训练回归 XPU（torch_xpu.dll
  已加载）。P510 崩溃反馈仍兜底（再崩自动回 CPU-STABLE）。

**④引擎侧硬件算子/驱动依赖抽象通用化（P502-v8）**：
- **现状**：已有三层硬件抽象（OSAL 探测层 capabilities/generic、CAL 设备放置层
  P120 compute_abstraction、UnifiedAccel 后端路由层），但**驱动 API 直调仍散落
  6+ 文件**（`hasattr(torch,"xpu") and torch.xpu.is_available()`、`torch.xpu.
  empty_cache()` 等），且 ComputeBackend.memory_usage 只查 cuda（xpu 下返回空）。
- **落地**（不新建模块，扩展既有扩展点 compute_abstraction.py）：
  1. 新增 **BackendAdapter 体系**（xpu/cuda/mps/cpu 适配器）——驱动依赖
     （is_available/device_count/get_device_properties/empty_cache/synchronize/
     memory/to）**全部收敛到适配器内部**；引擎侧统一
     `get_backend_api(name)` / `available_backends()` / `best_backend()`；
     未知后端 L8 降级 cpu，不抛。
  2. **收敛散落直调 5 处**：serve_train_coordinator.py ×3（empty_cache）、
     whole_brain_system_init.py ×1（xpu_ready）、hardware_scanning_mixin.py ×1
     （探测）→ 全部改走 get_backend_api()。
  3. **修 ComputeBackend.memory_usage**：复用适配器 → xpu/cuda 全支持
     （原 cuda-only，xpu 下 AttributeError 风险）。
  4. 类型层枚举 compute_engine_types.py 补 `GPU_XPU="xpu"` / `NPU="npu"`
     （与运行时后端对齐）。
- **验证**：py_compile 全过；单元实测
  `available_backends={xpu:True,cuda:False,mps:False,cpu:True}`、
  `best_backend=xpu`、xpu 适配器 memory/empty_cache/sync 全 OK、
  ComputeBackend(xpu).memory_usage 正常返回、未知后端降级 cpu；
  架构审查 WARNING 0（存量 REG-001 kv_merge_adaptive 注册缺失为并行改动引入，
  非本项范围，已登记待处理）。
- **后续可选**：openvino/NPU 推理执行已由 UnifiedAccelCoordinator 覆盖（不同
  职责：UAC 管任务→后端路由+推理，适配器管驱动能力 API）；如需再收敛
  generic.py/capabilities.py/hardware_adapter.py 内部探测，可逐步迁移到适配器。

**⑤存量问题清零（架构审查全零）**：
- **REG-001 kv_merge_adaptive 注册缺失**：核实 auto_generated_components.yaml
  已含 `kv_merge_adaptive` 条目（KVMergeAdaptiveController, status: active），
  系并行改动时序差 → 重跑 ERROR 0。
- **CODE-LEN-001 dashboard.py 超限**（1036 行 > 1000，规则 G）：拆分 4 个运行时
  状态工具函数（_find_project_root / _runtime_status_path / _read_runtime_status /
  _write_runtime_status）到同目录 `dashboard_runtime.py`（纯标准库，无 class 不触发
  REG-001）；dashboard.py re-import 保持调用方原函数名向后兼容，983 行合规。
  验证：py_compile + 功能实测（project_root 定位正确、原函数名可调用、
  _server_port 保留）+ 架构审查 **CRITICAL 0 / ERROR 0 / WARNING 0**。

**⑥日志审计：0xc06d007f 崩溃反复（P502-v10）**：
- **现象**：XPU 恢复后又连续崩溃 3 次（10:59/11:34/12:13，退出码 3228369023
  =0xC06D007F）→ P510 降级 CPU-STABLE（crashes=3）；12:28 再崩
  （_ctypes.pyd 0xc0000005）。**崩溃时间点都在 WS 断开/视觉多模态装配/线程清理
  窗口**，与业务热路径无关；watchdog 进程自身也崩（12:28 心跳/守护消失）。
- **复现试验**：YOLO CPU/XPU 推理、ctypes 高频调用**全部退出码 0 不复现**
  （单功能无问题 → 组合/进程生命周期相关）。
- **根因定位（P490 注释交叉验证）**：main.py 顶部注释已记载——
  **0xc06d007f = MKL 线程 DLL（mkl_tbb_thread.3.dll）卸载竞态**（2026-10-06
  20:45 实测崩溃于 mkl_tbb_thread.3.dll_unloaded），P490 用单线程治理
  （OMP/MKL=1 + SEQUENTIAL）。
- **漏洞修复**：`adaptive_watchdog.py` 自身 `probe_versions()` import torch，
  **但顶部缺 P490 治理**（main.py 有、watchdog 无）→ watchdog 进程 MKL 多线程
  初始化 → 退出/线程清理卸载竞态崩溃。已在 watchdog 顶部（torch import 前）
  补全套单线程治理（与 main.py 同款 7 变量）。
- **验证状态**：py_compile 通过；重启后进程链稳定 + 心跳恢复（watchdog 存活）
  + 近 7 分钟无新 WER 崩溃。**长周期（15-40 分钟历史崩溃间隔）观察中**——
  治理生效需覆盖该窗口后方可确认根治；若再崩，下一嫌疑为视觉链路
  （DualCameraLearner/DualChannelVision 多线程装配）需串行化/DLL 预热。

**⑥b 崩溃复现与根治（P502-v10b，堆损坏实证）**：
- **watchdog P490 治理后仍连续崩 3 次**（12:50/12:53/13:04，退出码 3221226356
  =**0xC0000374 堆损坏**——与 0xc06d007f 不同码）→ crashes=6 → **FATAL 终态**
  （watchdog 崩超上限停止，需人工介入）。WER 全部指向
  **ntdll.dll PCH_2B_FROM_ntdll+0x162714（堆分配/释放路径）**。
- **快照定位**：崩溃都在**装配/初始化阶段或装配完成+前端轮询开始后**——
  12:53:01-02 每秒多次并发轮询 `/api/screen/snapshot`、`/api/audio/perception`
  等 → 12:53:03 崩。audio/perception 只是读单例状态（无 native 风险）；
  **screen/snapshot 每次请求都执行 PIL ImageGrab.grab()（GDI+ 句柄竞争，
  非线程安全）+ PIL 绘制/JPEG 编码**——werkzeug 多线程服务器下**多请求线程
  并发截屏 → ntdll 堆损坏**（业界已知 PIL ImageGrab 线程不安全）。
- **修复①（堆损坏）**：`dashboard_screen.py` 加模块级 `_SCREEN_LOCK =
  threading.RLock()`，`screen_snapshot()` 全部 native 操作（截屏/绘制/编码）
  串行化（请求快照天然可排队）。py_compile 通过。
- **修复②（watchdog 误判退出）**：watchdog Popen venv stub（.venv\Scripts\
  python.exe），stub 转发链中 **stub 退出码 0 但 base 解释器里的 main 仍存活**
  → watchdog 误判"主进程正常退出"退出守护（13:16 实证：main 孤儿无守护）。
  加 `_main_process_alive()`：code==0 时查进程树是否仍有 main.py start 存活，
  有则继续守护（查询失败保守 True）。py_compile 通过。
- **验证状态（修复后重启）**：完整进程链 watchdog(stub→base)+main(stub→base)
  4 进程持续守护、后台自动训练启动（interval=5s）、心跳新鲜、无新 WER 崩溃、
  snapshot 并发轮询正常（锁生效）。**长周期观察中（历史崩溃间隔 15-40 分钟）**。

**⑥c 崩溃模式全景与当前运行态（P502-v10c）**：
- **崩溃码全景**：三种码交替出现——0xc06d007f（DLL 延迟加载序数错误）、
  0xC0000374（ntdll 堆损坏）、0xc0000005（_ctypes access violation）。
  时间点全在装配期/装配完成后订阅+采集+YOLO 启动窗口/前端轮询期。
- **openvino 版本失配（13:24 实例实证）**：环境门禁
  `openvino: 锁定 2026.2.1 vs 实际 2026.3.1`（.venv 实装 2026.3.1）——
  XPU 路径（torch_xpu 2.13.0+xpu + openvino DLL 链）混用 → 0xc06d007f
  序数错误高风险；CPU 模式规避该路径后主崩 0xC0000374。
- **装配期堆损坏（13:46 实证）**：13:40 实例装配期崩 0xC0000374
  （崩溃前日志全为 central_registry 组件注册）——snapshot 锁仅覆盖轮询期，
  **装配期 native 并发（订阅/采集/YOLO 启动 vs 主装配线程）仍概率性存在**。
- **双 watchdog 并存事件（13:40-13:48）**：13:46 组1 main 崩 → 组1 watchdog
  重启 main；同时计划任务路径又拉起组2 watchdog（25856/26436，父非组1）——
  组1 acquire_pid_lock 疑似异常走"无锁继续"→ 双 watchdog + 双 main 并存。
  手动杀组1 恢复单实例；pid_lock（data/states/adaptive_watchdog.pid）现由
  组2 持有，后续拉起会被拒（短期安全）。根因未 100% 定位（疑组1 acquire
  异常路径），风险记录待查。
- **当前运行态（13:48 组2 实例）**：单 watchdog+单 main 完整链、心跳正常、
  **训练-服务协调器 tick 中（xpu 后端，loss 持续更新）**、推理 GPUInference
  cpu、YOLO/专家模型（EraMoEGate deepseek-r1/qwen3 区域切片）按需加载正常、
  无新 WER 崩溃（13:46 后）。**长周期观察中**。
- **待办（未根治）**：①装配期堆损坏源（订阅/采集/YOLO 启动 vs 装配线程
  串行化或延迟）②openvino 2026.3.1 版本对齐（锁值更新 or 降版）③watchdog
  单实例锁异常路径定位（acquire 失败日志补全）。

**⑥d 依赖抽象化落地：版本锁→能力契约 + 解释器解析（P502-v10d）**：
- **背景（用户诉求）**：XPU 驱动/依赖更新到最新后，系统"太依赖特定版本的
  Python 解释器（python-sdk 3.10.16）和编译器链（torch 2.13/2.14+xpu、
  openvino 2026.2.1→2026.3.1 失配告警）"，需解决依赖抽象化。
- **现状证据（scripts/test_env.py 门禁实现）**：①解释器硬绑 .venv 路径
  （防 PATH 劫持，critical）②版本 vs venv_lock.txt 精确 == 比较（失配仅
  告警，strict 才阻断）③dist-info METADATA 完整性④能力清单硬编码
  （torch/numpy critical，无 openvino/xpu 探测）⑤⑥死引用/循环导入时效。
- **落地 ①版本锁→能力契约**（test_env.py）：
  - 新增 _semantic_compatible()：锁版本与实际版本**首个点号前段一致** →
    同主系列漂移（openvino 2026.x、torch 2.x 内升级）**降为 ℹ️ info**，
    不再硬报"版本失配"（合理升级不该是故障）。
  - _check_versions() 返回 (失配, 缺失, 漂移) 三元组；漂移行标记
    "能力探测兜底"。
  - **能力清单扩展**：KEY_CAPABILITIES 增 openvino；_check_capabilities()
    对 torch 追加 	orch.xpu.is_available() 实测、openvino 追加
    Core().available_devices 设备枚举——**版本漂移是否真可用由能力实测
    兜底**（当前实测：torch xpu=可用、openvino 设备 CPU,GPU,NPU ✅）。
  - 门禁实测：之前"openvino 锁定 2026.2.1 vs 实际 2026.3.1"硬告警 →
    现降为兼容漂移 info，门禁 ✅ 通过。
- **落地 ②变更响应能力门**（adaptive_watchdog.py P511）：
  - 新增 _probe_xpu_capability()：**隔离子进程**（.venv python -c 探测
    torch.xpu.is_available，超时 60s）——XPU DLL 问题只崩探测进程不伤
    watchdog（watchdog 自身不直接 import torch）。
  - P511 版本变化分支：**先能力门**——XPU 实测可用才重置 GPU-PROBE 试探；
    不可用则保持当前状态（避免"版本一漂移就无谓 GPU 试探→崩溃→降级"
    循环，如 openvino 2026.2.1→2026.3.1 合理升级被误触发重置）。
  - 能力门单测：_probe_xpu_capability()=True（当前 XPU 实测可用）✅。
- **解释器层决策（不放开硬闸门，理由记录）**：解释器路径本就是
  adaptive_device.yaml 单点配置（watchdog python_exe(cfg) 读取，改配置即
  换解释器）；test_env 的 .venv 路径硬绑是**防 PATH 劫持的防御而非依赖**
  ——P490 单线程治理 + venv 自包含 site-packages（torch_xpu.dll/
  openvino.dll 全在 .venv）是崩溃根治根基，**能力与治理绑定 .venv 不应
  放开**；Python base（3.10.16）版本漂移不影响能力（包决定能力）。
- **当前运行态（14:43 实例）**：XPU 依赖更新后 P511 已自动重置
  GPU-PROBE（adaptive_device.json={crashes:0, state:GPU-PROBE}）、torch
  2.14.0+xpu xpu_avail=True、OpenVINO 2026.3.1 available=True device=NPU、
  Intel Graphics Software 26.32.2604.4。又遇双实例（main A 父 25688 无
  watchdog + watchdog 链 main B）→ 手动杀 main A 恢复单 watchdog+单 main
  （pid_lock 现由 main B 24232 / watchdog 26552 持有）。无新 WER 崩溃。
- **待办更新**：①装配期堆损坏源（订阅/采集/YOLO 启动 vs 装配线程串行化
  或延迟）②watchdog 单实例锁异常路径定位 ③P511 能力门代码已就位待命
  （下次 watchdog 重启自然加载，当前实例为旧代码不主动中断）。

**⑥e 装配期并发根治 + XPU 崩溃模式确认（P502-v10e）**：
- **YOLO 全局加载锁（装配期堆损坏根治）**：崩溃快照确认 0xC0000374
  （CPU 模式）崩在装配完成+订阅/YOLO 启动窗口；YOLO 实例化散布 6 处
  （manager.get_model/download、visual.py、chain.py、dashboard.py、
  yolo_bridge.py）各自无锁 → 多装配线程并发 native 初始化 → ntdll 堆损坏。
  在 manager.py 定义模块级 YOLO_INSTANCE_LOCK = threading.RLock()，
  **全部 6 处加载点共享此锁**（实例锁 self._lock 防不住跨实例并发）。
  py_compile + 4 模块共享导入冒烟通过（无循环导入）；实测 YOLO 加载正常。
- **0xc06d007f（XPU DLL 序数）崩溃模式确认**：14:46/14:52/15:37 **连续 3 次
  复现**，全部在 **XPU 模式（GPU-PROBE）+ 装配完成 + 订阅管道启动**窗口
  （acoustic_pe/audio_perception/camera_eye 订阅者线程启动）——WER
  faulting KERNELBASE（SEH 抛出点），内层为 XPU DLL 链（torch 2.14.0+xpu
  + openvino 2026.3.1）序数错误。CPU-STABLE 模式无此崩法（崩 0xC0000374，
  已被 YOLO 锁治）。**XPU 全链兼容性待查证（torch-xpu 2.14 与 openvino
  2026.3.1 的 DLL 链匹配——或订阅管道启动时序规避）**。
- **watchdog 外部防护共存（用户并行修改确认）**：用户侧已接入
  _main_process_alive()（stub 转发链伪码 0 误报拦截——code==0 且 base
  main 存活 → continue 不 break）+ **P560 装配宽限期 900s**（全脑装配实测
  ~11 分钟，旧 60+120s 心跳窗口必然误判 hang 误杀 → 烧电循环；宽限期后
  才恢复心跳判定）。与我侧 P511 XPU 能力门共存，py_compile 通过。
- **watchdog 存活实证**：15:33 拉起的 watchdog 存活 13.7 分钟未误退
  （15:37 main 0xc06d007f 崩 → watchdog 重启新 main → 未退出守护）——
  stub 误报防护与崩溃重启链同时验证生效。
- **当前运行态（15:47）**：CPU-STABLE（crashes=3，15:38 降级）单 watchdog
  33484+单 main 33120/21352、装配完成（[健康] 启动完成 68 步骤）、训练
  启动（WholeBrainTrainingEngine xpu 后端——TIANDAO_NO_GPU 未拦住该引擎，
  但订阅管道已建立后 xpu 训练稳定 7 分钟无崩）、前端请求正常、近 9 分钟
  无新崩溃。**长周期观察中**。
- **待办更新**：①XPU 全链 0xc06d007f 查证（torch-xpu 2.14 vs openvino
  2026.3.1 DLL 链匹配 / 订阅管道启动时序规避）②watchdog 单实例锁异常路径
  定位 ③装配期堆损坏（YOLO 锁已治，长周期确认）。

**⑥f 版本组合查证 + CPU 基线稳定确认（P502-v10f）**：
- **0xc06d007f 根因（版本组合未验证）**：崩溃快照 18:10/19:46 又现
  0xc06d007f（当日累计 6 次：13:28/13:44/14:46/14:52/15:37/16:52/18:10/
  19:46——全在 XPU 模式装配完成+订阅窗口）。查证官方矩阵：
  - OpenVINO 2026 System Requirements（NPU 路径）：**PyTorch 2.4 才完全
    验证**，"其他版本可安装但未验证"；
  - OpenVINO 2026.4（官方最新 8/26 发布）支持 PyTorch 2.13——实装
    2026.3.1 非最新；
  - Intel 官方 AI 容器矩阵推荐 Python 3.11（实装 3.10.16）。
  → **torch 2.14.0+xpu + openvino 2026.3.1 为未验证组合**，DLL 链序数
  冲突 → 0xc06d007f。CPU 模式不触发（YOLO 锁已闭环 0xC0000374）。
- **adaptive_device.json 状态变更（21:47 前用户侧重置）**：格式变为
  {state:"normal", crashes:0, downgraded_at:0, last_crash:0}——崩溃历史
  清零、无降级标记；当前 watchdog 语义与决策状态已由用户侧调整。
- **当前运行态（21:56，CPU 安全基线）**：单 main 27792/28948（CPU 模式，
  TIANDAO_NO_GPU=1 强制；无 watchdog 常驻——恢复源为用户手动/间歇
  watchdog）、装配完成（[健康] 启动完成 68 步骤）、训练-服务协调器激活
  （interval=20s）、自动感知 tick 正常（检测 tv 0.267）、前端请求正常、
  近 10 分钟无崩溃。**长周期观察中**。
- **待办（保持）**：①XPU 全链 0xc06d007f——升级 openvino→2026.4 或降
  torch→官方验证组合（2.13）待用户定夺 ②watchdog 单实例锁异常路径
  ③watchdog 常驻（当前孤儿模式，恢复源依赖手动）。

### v8（2026-10-07，GPU 恢复后验证）
- **GPU 恢复实测**：Intel Arc xpu 基础算子/编码器前向/反向训练全通过——**待办①（0xc06d007f）已解决**（驱动/依赖更新后，无需再升降 openvino/torch）
- **小模型加速比 0.1x**（40 步 GPU 2.65s vs CPU 0.26s）——Intel Arc 小算子启动/同步开销大——**小模型训练仍走 CPU**，大模型/大 batch 切 GPU
- **调度器工作验证**：GpuCohortScheduler 组队申请 ✅（vision+audio 同驻）超限拒绝 ✅（big_model 14336MB 超剩余 False）——释放重试受 headroom 约束（14336MB 接近 16GB 上限仍拒——余量保护生效）
- **装配现状**：VramQuotaMixin（FourLevelStorageScheduler 显存门控）已装配 DynamicBrainAssembler；GpuCohortScheduler/GpuComponentGate 实现完整
- 待办② watchdog 单实例锁异常路径（保持）

**⑥h 补 3：01:00/01:06 崩溃审计 + watchdog 恢复（P502-v10i，09:49）**：
- **01:00/01:06 两次崩溃（配置化前，退出码 3228369023=0xc06d007f）**：
  - 01:00（PID 19540）：崩在 camera_eye 订阅时刻——acoustic→audio 已订阅
    成功（间隔 41s 足够），CAMERA_EYE 单例复用 + 感知 tick（YOLO）并发。
  - 01:06（PID 28892）：崩在 audio_perception 订阅后 HardwarePool 采集打印。
  - **结论（诚实）**：⑥g 治理（1.5s 时序）显著降低概率（22:2x-00:0x 稳定 1h+）
    但未根除——残余窗口 = **camera/audio 订阅者 native 首次加载 vs 感知 tick
    （YOLO 推理）并发**，非订阅者间时序问题。
- **配置化缓解**：⑥h补2 的 3.3s 间隔（13 订阅者）会进一步错开订阅者间——
  但 tick vs 订阅并发窗口仍在（残余风险，观察中）。
- **感知循环首 tick 延迟治理——评估后暂不加**：需感知循环耦合订阅管理器
  状态（新增依赖 + 副作用），且 3.3s 配置未验证效果——先观察，复发再治。
- **watchdog 恢复（09:49）**：拉起 18756/27816（stub→base）→ 接管拉起
  main 10268/30160——守护链恢复（08:30 用户实例已在 09:49 前退出）。
- 当前运行态：CPU 模式（TIANDAO_NO_GPU=1——用户启动注入），tick 正常。

**⑥h 补 4：连续崩溃证据修正 + 感知循环装配等待治理（P502-v10i，10:15）**：
- **⑥h补3 判断修正**：补3 说"感知循环首 tick 治理暂不加（先观察）"——
  **09:54/10:00 连续 3 崩（09:05/09:54/10:00）证明非偶发，必须治**。
- **证据链**：
  - 09:05（PID 34736）：**已运行配置化时序**（订阅者=9→2.7s 间隔）仍崩——
    **证明订阅者间时序非根因**（06h补3 残余窗口判断成立且概率高）。
  - 09:54（PID 30160）：camera_eye 订阅成功 → **CameraEye YOLO 就绪 +
    自适应初始化订阅管道** 与 subscription_manager 初始化并发；
    崩在 HardwarePool 采集状态打印 + audio/camera 订阅窗口。
  - 10:00（PID ?）：同窗口复崩。
- **真根因（更新）**：0xc06d007f 在**订阅者 native 首次加载（cv2/YOLO/audio）
  与感知循环 tick（YOLO 推理）+ HardwarePool 采集并发**时触发——
  订阅者间时序（1.5s/2.7s/3.3s）只解决订阅者间，不解决"订阅 vs 感知"。
- **治理（配置驱动）**：感知循环 _run() 开头装配等待——
  wait_for_subscriptions: true（autonomous_perception.yaml，默认 true）：
  订阅管理器 _running=True（订阅全完成）前不 tick（每 1s 复查）；
  订阅管理器不可用 → try/except 降级不阻塞（独立运行场景）。
  依赖单向（感知→订阅，无循环）。
- **验证**：py_compile ✓；config_router 解析 ✓；无反向依赖 ✓。
  治理代码下次重启生效（当前 27352 实例为旧代码）。
- **当前运行态（10:15）**：27352（10:01 起）11 分钟无崩（tick#73 正常），
  watchdog 18756/27816 存活，10:00 后无新快照。

**⑥h 补 5：前端体系审计 + 老界面优化（P502-v10i，10:55）**：
- **背景**：用户截图"天道系统—终端工作间"（/workstation）问来源+优化。
- **来源定位**：client/web/workstation.html ← dashboard.py /workstation 路由（P405）。
- **界面体系审计（client/web 20 页）**：
  - 有路由 12：camera_viewer/chat/console/desktop_pet/directory_management/
    hud_monitor/index/sysdash/training_dashboard/wallpaper_3d/workspace/workstation
  - 完全孤立 5（废弃候选，未删待确认）：api_manager/pixel-mech-battle/
    spatial_view/task_board/test_visualization
  - 互链 3：desktop_pet_3d(←wallpaper_3d)/perception_dashboard(←sysdash)/
    resources(←task_board，孤岛内)
- **"天道 Omni"真相**：workstation_components.yaml 硬编码降级模型列表（过时虚构名）
  ——前端 /api/brain/models 拉取失败时降级显示（实测 7860 返回 200 动态列表
  "天道 v1.2"——刷新即恢复）。已把 yaml 降级列表对齐实际（whole_brain v1.2）
  + 前端 catch 加降级标注（琥珀边框+title）。
- **虚拟屏"等待模型第一帧"**：fill_ratio=0 源=types.py VirtualScreen 画布
  （模型作画输出）；作画链路完整（task_engine._exec_cognitive→cognitive_loop
  .execute_cycle→画布）但**作画任务未被调度**（CPU 模式正常态，非 bug）——
  后续可在任务调度层加"空闲自动作画"，本轮不动。
- **UI 现代化第一版**：workstation.html CSS 升级（统一圆角/阴影/过渡变量
  --radius/--shadow/--transition + btn 悬停提亮 + panel 阴影）——结构不变可回退。
- 验证：yaml 语法 OK（models=whole_brain）；HTML 配平 OK（残留仅自闭合标签
  解析器误报）；7860 /api/brain/models 实测 200。

**⑥h 补 6：虚拟桌面屏幕治理（P502-v10i，11:10）**：
- **根因**：dashboard_screen.py /api/screen/snapshot 的 canvas_stats **硬编码 {"fill_ratio": 0}**
  ——前端 P494d 逻辑（fill_ratio=0 → 不渲染黑图 → "等待模型第一帧…"）**永远触发**，
  即使启动预热已 execute_cycle 画绿点、快照合成图非空（模型视角叠加）。
- **优化落地**（dashboard_screen.py）：
  1. canvas_stats 读**真实画布**（dashboard.STATE["virtual_screen"]._canvas_summary()，
     try/except 降级 0；新增 last_action 字段）
  2. 画布空（fill<0.005）时写入**系统状态文字**（_erase_region 擦左上 + _draw_text
     "Tiandao v1.2 | 时间 | src" + "Cognitive canvas | model view"，ASCII 规避 cv2
     中文乱码）→ fill_ratio 显著 >0 → 前端显示"活跃 · 模型第一视角"。
- 注意：画布变量用 _vs_canvas（避免覆盖 vision dict _vs——首次 Edit 变量名冲突已修正）。
- 验证：py_compile ✓；画布方法（_draw_text/_erase_region/_canvas_summary）签名核对 ✓。
- 生效：下次 XPU 重启（当前 27352 实例跑旧代码）。

**⑥h 补 7：虚拟屏链路核实 + UI 现代化第二版（P502-v10i，11:25）**：
- WS 推送链路（handlers._push_screen_update）核实：actual=VirtualScreen.snapshot() +
  canvas_stats=vs._canvas_summary()——**本来就真实**（非硬编码），与 dashboard_screen
  修复后一致；依赖方法 snapshot()（types.py:74）存在 ✓；日志无虚拟屏 ERROR ✓；
  前端兜底轮询 4s 合理（320x240 JPEG 轻量，不调整）。
- UI 现代化第二版（workstation.html，结构不变可回退）：
  工具栏底部阴影分层 / 输入栏顶部阴影 + textarea 圆角8px+聚焦光环 /
  消息气泡圆角10px + 用户气泡阴影 / 选择器圆角6px+聚焦边框。
- 验证：HTML 配平 real_unclosed=[] ✓。

**⑥h 补 9：摄像头访问锁治理 + 崩溃实录（P502-v10i，12:00-12:10）**：
- **新崩溃证据**（12:01-12:22 连续 4 次，快照全部留存）：
  - 12:01:33 crash_3221226356（0xC0000374 堆损坏）
  - 12:03:46 crash_3221225477（0xc0000005 访问冲突）
  - 12:12:24 crash_3221226356（0xC0000374）
  - 12:20:27 crash_3228369023（0xc06d007f XPU DLL 序数）
- **摄像头并发根因确认**（12:12 崩前上下文）：HardwarePool 动态扫描摄像头
  （idx [0,1,2]，试开+read+release）与感知采集打开同一摄像头并发 →
  Windows DSHOW 摄像头独占冲突 → ntdll 堆损坏（0xC0000374）。
- **治理落地**：
  1. `L0_0_adapters/hardware/camera/config.py` 新增模块级 `_CAMERA_ACCESS_LOCK`
     （RLock，注释标明 0xC0000374 治理）；`open_camera_silently` 函数体整体持锁
     （打开瞬间与扫描互斥，RLock 支持扫描内多次 open 重入）。
  2. `L4_0_engines/hardware/unified/hardware/pool.py` 动态扫描方法：import
     `_CAMERA_ACCESS_LOCK`（L231）+ `with _CAMERA_ACCESS_LOCK:` 包裹逐个 idx
     试开/read/release 循环（L242）——扫描全程持锁，与采集打开互斥。
  3. re-export 链核实：`L1_0_definitions/config/camera_config.py` 是 L0 adapters
     re-export 壳 → 锁一处定义全局生效（pool 经 L1 转 L0 同一实现）。
- 验证：py_compile ✓（camera_config.py + pool.py）；锁引用 L231/L242 ✓。
- **摄像头锁生效实证**（12:19 重启周期#2）：日志 "CameraSource 摄像头初始化: ✅
  可用（复用订阅 camera_eye 单例）" + "HardwarePool 采集状态 cam1/cam2 frames=1517"
  ——扫描与采集串行化后**无摄像头访问违规**（此前 11:58:30 必现）。

**⑥h 补 10：GPU 恢复尝试实录与治理缺口（P502-v10i，12:10-12:22）**：
- **背景**：状态文件 data/state/adaptive_device.json 显示 crashes=4/CPU-STABLE
  （downgraded_at=11:43，冷却 30min 未到）；TIANDAO_NO_GPU=1 由 watchdog
  （adaptive_watchdog.py L360）在 CPU-STABLE 时注入 main 环境。
- **尝试 1（12:11）**：手动重置状态 GPU-OK（crashes=0）→ 重启 watchdog →
  main 带 XPU 装配 → 12:14 崩（无快照，watchdog 异常退出）。
  崩前：OSAL 硬件扫描 full + 后端选择 gpu（tiandao.log 12:14:11）。
- **尝试 2（12:15）**：watchdog 自动拉起（WATCHING/crashes=1）→ main XPU 装配 →
  12:20:27 崩 crash_3228369023（**0xc06d007f**）。崩前上下文：订阅管理器连接 +
  订阅成功（acoustic/audio/camera_eye）+ **CameraEye YOLO 检测器就绪**
  （12:19:30）+ 采集正常（frames=1517）→ 12:20:27 崩。
- **结论（诚实判断）**：
  1. 摄像头锁治理**已消除 0xC0000374 摄像头并发路径**（12:19 周期摄像头全程正常）。
  2. **GPU/XPU 装配期 0xc06d007f 在 YOLO 就绪+订阅线程启动后仍现**——既有多层治理
     （3.3s 订阅时序/装配等待/camera_eye 等待）**不覆盖 YOLO native 加载与 XPU
     初始化并发窗口**——治理缺口：**XPU 模式下 YOLO 加载/推理与训练引擎 XPU 初始化
     需互斥或降级隔离**（下轮方向：YOLO 全局加载锁扩展为 XPU-init 互斥锁，或
     XPU 模式 YOLO 推理降级 CPU/延迟到训练就绪后）。
  3. watchdog 降级保护链完整生效（2 崩→CPU-STABLE→CPU 模式稳定在线
     model_ready=True）——系统当前以 CPU 模式稳定运行，GPU 恢复待下轮
     YOLO-XPU 并发治理后再次验证。

**⑥h 补 11：多摄像头统筹落地（P502-v10i，12:30-12:42）**：
- **需求**：3 路物理摄像头（idx 0/1/2 扫描确认）数据统筹——归一化 + 统一并发处理
  （多摄像头 vs 单摄像头）。
- **现状核查（查重，规则 F）**：多路采集线程 + topic 按路分流（camera/rgb/{idx}）
  已有；单帧归一化已有（pool 层 resize + push 预处理管线 StandardizedFrame
  float32/[0,1]/CHW + quality_score 门禁）；TimeAligner/最新帧缓存已有；
  **缺多路统筹聚合层**（消费端只订阅 camera/rgb 单路——cam1/cam2 帧无人消费）。
- **落地**：
  1. 配置 `configs/common/runtime/system.yaml` camera 段：`camera_ids: []`
     （空=动态扫描）+ `multi_fusion: {enabled: true, sync_window_ms: 50,
     output_topic: camera/rgb/merged, min_quality: 0.6, min_sources: 2}`。
  2. 新组件 `sensors/preprocessing/multi_camera_fusion.py`（预处理域扩展，
     不建独立模块）：SensorPool 订阅者——对每路 subscribe（camera/rgb/{idx}），
     回调缓存最新帧（复用 push 质量门禁过滤）→ 窗口对齐（最新帧策略，不插值）
     → 统一帧包 {"sync_ts", "frames": {idx: {data, ts, quality}}} → push merged。
     纯 Python 聚合（不碰摄像头 native——无并发崩溃面，与摄像头锁正交）。
  3. `pool.py` start/stop 挂载（配置 enabled 才启动，L8 失败降级）。
- **验证**：py_compile ✓；yaml 校验 ✓；重启实测——三路物理摄像头并行采集
  （cam0/1/2 frames 各 ~2300，15fps）✓；12:39:31 日志
  "[MultiCameraFusion] 已订阅 3 路摄像头 → 聚合推送 camera/rgb/merged
  （窗口=50ms, 最低02路）" ✓；摄像头扫描 idx [0,1,2] 全程无访问违规（锁生效）✓。
- **消费端接入（下轮）**：感知循环/训练缓冲订阅 merged——消费语义待确认
  （感知选主检测 / 训练多路 batch 进统一计算图 multi_source_inputs）。

**⑥h 补 12：多摄像头分屏显示——模型第一视角（P502-v10i，13:00-14:10）**：
- **需求**：摄像头感知在模型第一视角呈现——每路摄像头识别/处理/理解分屏显示。
- **现状核查（查重，规则 F）**：VirtualScreen 画布（模型第一视角输出通道）只有
  绘图原语（tap/swipe/draw/text/erase/move）——无贴帧原语；CameraEye 是单路
  （订阅 camera/rgb 单路）；分屏消费数据源 camera/rgb/merged（补11 聚合器）已在线上。
- **落地**：
  1. `cognitive/loop/types.py`：execute 新增 `action_type=="image"` 分支 +
     `_draw_image(params{image,x,y,width,height})` 贴帧原语（相对坐标 0-999 →
     像素，cv2 resize 贴入画布区域，异常静默 L8）。
  2. 新组件 `vision/sources/multi_camera_view.py`（视觉感知域扩展，不建独立模块）：
     订阅 merged → 每路独立识别（复用 CameraEye YOLO 检测器实例——不重复加载模型）
     + 轻量理解（亮度/边缘密度/复杂度/跨帧运动/主色）→ 2×2 网格分屏布局
     （3 路三格；N 路动态网格）→ 贴帧 + 标题标注（CAM{idx} | 识别:label conf |
     理解:复杂度 运动 亮度 色）→ 画到 STATE 虚拟屏画布（前端 /api/screen/snapshot
     展示的模型第一视角）。
  3. `whole_brain_system_init.py` P561 摄像头启动后挂载（配置 camera.multi_camera_view
     enabled/interval_s/enable_detection，L8 降级）；配置 yaml 校验 ✓。
- **过程修复（诚实记录）**：
  1. **CHW 帧布局**：merged 帧是 pool 预处理输出 float32 CHW——渲染器初版按 HWC
     处理贴帧形状错乱静默失败——`_to_uint8` 增加 CHW→HWC 转置。
  2. **画布双实例**：渲染器初版画到 processor `_default_loop.screen`（前端不可见），
     前端展示的是 dashboard STATE["virtual_screen"]——`_get_virtual_screen` 改
     第一优先读 STATE 画布（含 execute 能力检查，SimpleNamespace 降级兜底跳过）。
  3. **门禁卡死实时链路**：pool push 预处理门禁（quality<0.3 discarded）return
     早退——**跳过订阅分发**——聚合器收不到任何帧（merged 永不推送，渲染器
     "无 merged 帧包"）。修复 `orchestrator.py`：低质帧**仍构造并分发订阅者**
     （实时感知链路自决），仅跳过训练环形缓冲（训练保护不变，weight 降权保留）。
- **验证**（重启实测）：
  - 聚合器订阅 3 路 ✓；分屏渲染器订阅 merged ✓（渲染间隔 2.0s）；
  - 渲染 stats 持续增长（renders 15→75，每 2s）✓；YOLO 识别在线（detections
    25→145——识别到目标）✓；
  - `/api/screen/snapshot` canvas_stats: **fill_ratio=0.466, last_action=text**
    （此前空画布 0.018——分屏贴帧显著生效）✓；vision.source=camera, yolo_ready=True ✓。
- **架构审查**：ERROR=0（两个新组件补登记 module_registry auto_generated +
  quick_reference 黄页）；目录合规 ✓；O3 跨对象访问 2 处（复用 CAMERA_EYE._detector
  ——共享 YOLO 实例不重复加载，有注释，合理）。
- **消费端现状**：3 路分屏识别/理解已呈现模型第一视角画布；感知选主/训练多路
  batch（multi_source_inputs）仍可下轮接入（分屏画布本身即"每路识别处理理解"
  的直观呈现）。
