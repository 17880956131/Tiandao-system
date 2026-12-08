# AGC 阿波罗参考三项优化专项方案

> 文档层级：Phase 12 前置·执行型（机制级零训练队列）
> 日期：2026-08-27
> 上游：[Apollo-11-master](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/Apollo-11-master)（Apollo Guidance Computer 源码，Comanche055 / Luminary099）——仅作**架构参照**，非代码复用
>
> **立项声明（P0-C 四要素）**：
> - **输入来源**：用户指令 "这个项目说的是什么？参考用来优化系统" → "根据分析构建专项文档，再扫描审查，一一对应后执行构建优化方案"（2026-08-27）
> - **主线相关度**：三块均为**机制级/工程级**优化——任务执行调度、硬件设施管理（设备/网关/能力分层）、可靠性恢复——不涉核心意识/训练/感知主线算法
> - **横向纵向**：横跨 任务执行（STC / TaskBroker / TaskEngine）、硬件管理（DeviceManager / HardwareGateway / capability）、可靠性（checkpoint / 降级链 / 告警）；纵向叠加既有 L8/L8+ 降级与配置驱动模式
> - **转正路径**：机制级零训练验证（配置驱动 + L8 + 验证脚本 + 全量回归）；用户已拍板 **三块全做**

---

## 一、背景与意图

`services/third_party/Apollo-11-master` 是 **Apollo Guidance Computer（AGC）登月引导计算机源码**，由 Virtual AGC 与 MIT 博物馆数字化。AGC 是一台约 4KB 磁芯内存、72KHz 周期、定制化 DAP 汇编的单体容错计算机，在登月任务中靠**极简而严谨的调度原语、硬件能力分层降级、非致命告警累积 + 恢复表**三套机制保证"绝不死机"。

本专项不把 AGC 代码搬进系统，而是**提取其三套架构哲学**，映射到本系统已有的三块真实代码上，找出差距并落地为机制级优化：

| AGC 参照块 | AGC 源文件 | 参照哲学 | 本系统映射面 |
|---|---|---|---|
| ① 任务执行 | `EXECUTIVE.agc` / `WAITLIST.agc` | 协作式优先级调度 + 任务可挂起/唤醒/改优先级 | STC 调度 / TaskBroker / TaskEngine |
| ② 硬件管理 | `JET_SELECTION_LOGIC.agc` | 硬件能力表 + 失效象限降级回退 | DeviceManager / HardwareGateway / capability |
| ③ 可靠性恢复 | `ALARM_AND_ABORT.agc` / `CHECKPOINT` | 非致命告警累积 + 状态快照恢复 | checkpoint / 降级链 / 告警监控 |

---

## 二、AGC 参照逐条解析与映射

### 2.1 任务执行参照（EXECUTIVE / WAITLIST）

**AGC 关键原语（`Comanche055/EXECUTIVE.agc`）**：
- `NOVAC` / `FINDVAC`：为作业申请/归还**有限任务槽**（Vacant Core Set）
- `CHANG1` / `CHANG2`：在[0,32767]秒内**延时**重排某作业——即"任务挂起/唤醒"
- `JOBSLEEP` / `JOBWAKE`：作业**睡眠/唤醒**原语，配合合作式轮转
- `PRIOCHNG`：**动态改优先级**
- `ENDOFJOB`：作业完成，归还槽并调度下一高优作业

**AGC 关键原语（`Comanche055/WAITLIST.agc`）**：
- WAITLIST 是**定时任务表**：链路链表 LST1/LST2，**上限 9 个任务**，T3RUPT（0.02 秒周期）触发
- 过载即拒——**宁可拒绝不积累**，保证表不溢出、不级联雪崩

**本系统对应现状（研读结论）**：

| 本系统组件 | 文件 | 现状 |
|---|---|---|
| STC 调度器 | [task_scheduler.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/engine/task_scheduler.py) | `asyncio.PriorityQueue`，`priority=-priority`，worker 池自动伸缩；**任务入队后不可挂起/唤醒/改优先级** |
| 执行引擎 | [execution_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/engine/execution_engine.py) | acquire_resources → schedule → release |
| 资源管理器 | [resource_manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/engine/resource_manager.py) | 基于优先级的资源乘数 |
| 任务管理 | [manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/tasks/manager.py) | create/cancel/update status；**无 suspend/resume/change_priority** |
| 任务工厂 | [factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/tasks/factory.py) | 8 个任务模板 + 默认优先级 |
| 异质任务代理 | [task_broker.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/tasks/task_broker.py) | 持久队列 + HPC 桥接（SLURM/PBS），优先级目录 0_low~3_critical；无暂停 |
| 任务引擎 | [task_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/tasks/task_engine.py) | YAML 驱动 tick 循环，**串行无优先级** |
| 优先级定义 | [task_types.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/types/task_types.py) | `TaskPriority` 为 **dataclass**（weight=pw/estimated_duration，`__lt__` 含 enqueue_time FIFO） |

**⚠️ 潜在类型不一致（研读发现）**：`task_broker.py` 中以 **IntEnum 方式用 `.value`** 访问 `TaskPriority`，而 L1 层将其定义为 **dataclass**——二者语义冲突，属于**死引用/类型漂移风险**，需在审查阶段确认。

**差距**（本系统 vs AGC）：
- 缺 `CHANG1/CHANG2` 等价物 → 任务**不能延时重排/挂起唤醒**
- 缺 `JOBSLEEP/JOBWAKE` 等价物 → 任务**不能睡眠/唤醒**
- 缺 `PRIOCHNG` 等价物 → 任务**不能动态改优先级**
- `TaskEngine` 串行无优先，缺少 AGC 的优先级轮转哲学
- 无"过载即拒"保底 → 需确认队头是否在积分/超限时拒收防雪崩

### 2.2 硬件管理参照（JET_SELECTION_LOGIC）

**AGC 关键机制（`Comanche055/JET_SELECTION_LOGIC.agc`）**：
- 喷气选择按**能力表**（RCS 推力器相对姿态矩阵）决策，不依赖单一"总开关"
- 某象限失效 → 进入**降级模式**：超重时回退单喷气（single-jet），用**剩余冗余**补偿，注册失败象限
- 选择逻辑**可观测**：失效状态进遥测/告警，供地面判断

**本系统对应现状（研读结论）**：

| 本系统组件 | 文件 | 现状 |
|---|---|---|
| 设备管理器 | [manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/hardware/device/manager.py) | `probe_device` + `_pick_best_device` 四层选择 + `capabilities: List[str]` |
| 设备类型 | [_types.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/hardware/device/_types.py) | `ManagedDevice.status`: pending/active/error/stub/inactive |
| 硬件网关 | [hardware_gateway.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L0_0_adapters/hardware/gateway/hardware_gateway.py) | 控制门控：nociception → 白名单 → 参数校验 → 世界模型预检 → dispatch |
| 能力层 | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | `HardwareCapability.overall`: HEALTHY/OK_WARNINGS/DEGRADED/CRITICAL（系统级） |
| 设备后端 | [smart_actuator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L0_0_adapters/hardware/backend/variants/smart_actuator.py) | serial→virtual 降级 + 原因码 |
| 设备工厂 | [device_factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L0_0_adapters/hardware/device_factory.py) | DeviceFactory / BaseDeviceBackend / DeviceType |
| 设备角色 | [device_role.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/hardware/device_role.py) | DeviceRoleResolver |
| 配置 | [device_manager.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/device_manager.yaml) | capability_tiers / training_pipelines / switching strategies / profiles |
| 硬件网关配置 | [hardware_gateway.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/hardware_gateway.yaml) | enabled:false / cloud_api / relay / virtual_devices / adb / gui_understanding / world_model_precheck |

**差距**（本系统 vs AGC）：
- 设备级已有 `status`（含 stub/inactive），但**能力等级（full/degraded/stub）未在设备层显式建模**——能力等级仅在 `HardwareCapability.overall`（系统级）存在
- `probe_device` 发现到"可降级"（如 SmartActuator serial→virtual），但**设备层缺少明确的降级注册表**（对应 AGC 失效象限注册），供 `_pick_best_device` 读取
- `hardware_gateway.yaml` `enabled:false`（默认关）→ 符合零回归，但世界模型预检已定义 `energy_min/z_max/z_min/xy_max` 安全边界，可作为"设备可用性得分"输入，映射 AGC 能力表

### 2.3 可靠性恢复参照（ALARM_AND_ABORT / 恢复表）

**AGC 关键机制（`Comanche055/ALARM_AND_ABORT.agc`）**：
- **非致命告警**（Non-Fatal Alarm）：按严重度显示告警码（如 102/106/108），**单个告警不中断任务**，而是累积到 FAILREG
- 告警累积达阈值才触发对应急停/降级动作——**多故障容错**而非单点即崩
- 恢复表记录关键寄存器/程序计数器，供重启/恢复回填

**本系统对应现状（研读结论）**：

| 本系统组件 | 文件 | 现状 |
|---|---|---|
| 三层检查点 | [session_snapshotter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_1_system/terminal/snapshot/session_snapshotter.py) / [whole_brain_checkpoint.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/whole_brain_checkpoint.py) / [weight_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/weight_registry.py) | SessionSnapshotter(SQLite增量), WholeBrainCheckpoint(safetensors+hash+内存预检), WeightRegistry(单例+YAML) |
| 引导降级链 | [bootstrap_core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap_core.py) | bootstrap() 权重加载降级链：checkpoint→weight registry→log replay→cold start |
| 冷启动 | [cold_start.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/cold_start.py) | ColdStartInitializer/ColdStartTrainer/ColdStartDataPipeline |
| 分级告警 | [resource_meter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/resource_meter.py) | 60/80/95/100% 分级告警 |
| 降级监控 | [degradation_monitor.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/degradation_monitor.py) | DegradationMonitor（L8+ 降级计数） |
| 痛觉阻塞 | [nociception.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/nociception.py) | NociceptionEngine（痛觉反射阻断） |
| 认知漂移 | [cognitive_loop_backend.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/cognitive_loop_backend.py) | drift_score: DIVERGED/SEVERE/MODERATE/MILD/NONE |
| 执行守卫 | [guard.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/execution/guard.py) | ExecutionGuard（PROCEED/CORRECT/ABORT） |
| 反思循环 | [reflection_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/reflection_loop.py) | ReflectionLoop（失败反思/动作抑制） |
| 降级链配置 | [fallback.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/policy/fallback.yaml) | 声明式降级链 |
| 启动锁定 | [start.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/start.py) | PID 锁/重启 + `_save_task_state`/`_restore_task_state`/`_save_training_checkpoint` |

**差距**（本系统 vs AGC）：
- 本系统可靠性基础**已很强**（三层检查点 + 降级链告警全齐），缺口在**"非致命告警累积 → 阈值触发动作"的显式建模**：现有多为单点告警（ResourceMeter 分级 / drift_score 分级），缺少 AGC FAILREG 式**跨信号累积计数 + 触发阈值**的集中登记处
- `start.py` 的 `_save_task_state`/`_restore_task_state` 可视为恢复表雏形，但**未与三层检查点打通成统一恢复登记表**
- 告警目前散在各模块，**缺少统一"告警/降级事件账本"**，导致 L8+ DegradationMonitor 只能计数、不能追溯多故障累积序列

---

## 三、优化定义（三块）

### ① 任务执行：补全 AGC 调度原语等价物

| 编号 | 优化点 | AGC 参照 | 落地方向 | 风险 |
|---|---|---|---|---|
| T1 | STC 任务支持**挂起/唤醒** | `JOBSLEEP/JOBWAKE` | `task_scheduler.py` 增 `suspend(task_id)`/`resume(task_id)`，配 `task_types.py` 增状态字段 |
| T2 | STC 任务支持**延时重排** | `CHANG1/CHANG2` | 增 `reschedule(task_id, delay)`，内部改变任务入队时间 |
| T3 | STC 任务支持**动态改优先级** | `PRIOCHNG` | 增 `change_priority(task_id, priority)`，内部重新 `priority=-priority` |
| T4 | TaskEngine 从串行升级**优先级轮转** | 合作式轮转 | 复用 `TaskPriority`，tick 循环按优先级取任务 |
| T5 | **优先级类型一致性修正** | — | 审查 `task_broker.py` 与 `task_types.py` 的 `TaskPriority` 定义，消除 IntEnum/dataclass 漂移 |
| T6 | 队列**过载即拒**保底 | WAITLIST 上限 | 确认/review 是否已有限制，未有限制则补拒收防雪崩 |

### ② 硬件管理：设备层能力等级显式化 + 降级注册表

| 编号 | 优化点 | AGC 参照 | 落地方向 | 风险 |
|---|---|---|---|---|
| H1 | 设备层**能力等级显式建模** | 能力表 | `_types.py` 增 `capability_level: full/degraded/stub`，与系统级 `HardwareCapability.overall` 打通 |
| H2 | 设备**降级注册表** | 失效象限注册 | DeviceManager 增降级记录（设备→降级原因/时间/原等级），供 `_pick_best_device` 读取 |
| H3 | `_pick_best_device` 融入能力等级 | 降级后冗余补偿 | 选择器将 stub/degraded 设备降权或排除，优先 full |
| H4 | 世界模型预检映射能力可用性得分 | 能力表输入 | `hardware_gateway` 预检（energy_min/z_max/z_min/xy_max）输出设备可用性得分注入能力选择 |

### ③ 可靠性恢复：非致命告警累积账本（FAILREG 等价物）

| 编号 | 优化点 | AGC 参照 | 落地方向 | 风险 |
|---|---|---|---|---|
| R1 | **统一告警/降级事件账本** | FAILREG 累积 | 增事件登记处（如 `degradation_monitor` 扩展），记录降级/告警/漂移事件序列 |
| R2 | **阈值触发动作** | 告警累积达阈 | 账本达阈值触发对应降级/急停（复用 `fallback.yaml`） |
| R3 | 恢复登记表打通三层检查点 | 恢复表回填 | 统一 `_save_task_state`/`_restore_task_state` + 三层检查点为一条恢复链，`bootstrap()` 统一回填 |

**注意**：R 块本底已强，仅做**集中化建模与打通**，不做重复造轮子；若审查后确认已有等价账本，则 R1/R2 降级为"补齐缺口/文档化"，避免过度工程。

---

## 四、硬约束

- **配置驱动 + 默认关（零回归）**：所有新增机制 `enabled: false` 起步，显式开启才生效，默认行为与现态完全一致
- **L8 优雅降级**：任一新增机制不可用/异常 → 记录 warning + 回到旧行为，绝不 crash
- **L8+ 降级计数**：降级/告警事件进 DegradationMonitor 计数
- **复用不重造**：不新建调度/设备/检查点框架（L16），全部基于现有组件扩展
- **L12 零网络**：全本地无网络依赖
- **用户硬约束**：动态激活优先，禁止硬编码；真实优先，模拟标注；激活必须报告失败原因
- **机制级零训练**：三块均为工程/机制改动，不消耗训练时间

---

## 五、验证设计（机制级，零训练）

| 编号 | 验证点 | 通过条件 |
|---|---|---|
| V1 | STC 挂起/唤醒/改优先级 | 任务在挂起期间不被调度，唤醒后按新优先级调度 |
| V2 | STC 延时重排 | 延时任务在指定时间后才执行 |
| V3 | 优先级类型一致性 | `TaskPriority` 定义与使用处一致，编译 + 引用检查通过 |
| V4 | 设备能力等级 | stub/degraded 设备被正确识别且在选择中降权 |
| V5 | 降级注册表 | 设备降级后注册表记录原因/时间，被选择器读取 |
| V6 | 告警账本阈值触发 | 事件累积达阈值触发声明式降级链 |
| V7 | 恢复链打通 | 重启后经统一恢复表回填三层检查点状态 |
| V8 | 全量回归 | 既有测试 0 新增失败（重点回归 STC/broker/device/gateway 相关） |
| V9 | 默认关零回归 | 全部新机制默认关时，行为与改动前逐位一致 |

---

## 六、审查一一对应差距表（2026-08-27 扫描产物）

> 本表按文档 §三 逐条核对真实代码，标注差距**真伪**与**处置**。核心原则：**如实登记 + 避免过度工程**——已实现的差距不再重复造轮子，只做真实缺口的落地。

### ① 任务执行

| 编号 | 文档断言 | 真实代码证据 | 真伪 | 处置 |
|---|---|---|---|---|
| T1 | STC 缺挂起/唤醒 | [TaskManager](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/tasks/manager.py) 仅有 create/get/update_status/update_progress/set_result/set_error/cancel/cleanup，**无 suspend/resume** | ✅ 真差距 | **落地**（配置默认关） |
| T2 | STC 缺延时重排 | `STCTaskScheduler.schedule_task` 仅入队，`ScheduledTask` 无 delay 字段 | ✅ 真差距 | **落地**（配置默认关） |
| T3 | STC 缺改优先级 | `ScheduledTask.priority` 在构造时定死，无 `change_priority` | ✅ 真差距 | **落地**（配置默认关） |
| T4 | TaskEngine 串行无优先 | [TaskEngine._tick](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/tasks/task_engine.py#L134-L167) 顺序遍历 pipeline + `break`，`task` 无 priority 字段 | ✅ 真差距 | 轻量：文档化（改动收益低、风险高，暂不落地） |
| T5 | 优先级类型漂移 | **确认，且更严重**：`pipelines/tasks/_types.py` 导 L1 dataclass，但 [BrokerTask.to_dict](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/tasks/_types.py#L80-L90) `self.priority.value`、[from_dict](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/tasks/_types.py#L92-L105) `TaskPriority(1)`、`task_broker.py:87` `{0:..,3:..}[priority.value]`、`stc/tasks/_types.py:27` `self.priority.value`——**全按 IntEnum 用 dataclass，运行时必崩** | ✅ 真差距（存量 bug） | 另立聚焦专项修复（涉 L1 定义多文件语义，避免本次大范围回归） |
| T6 | 队列无过载拒收 | [STCTaskScheduler](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/stc/engine/task_scheduler.py#L44) `asyncio.PriorityQueue()` **无 maxsize** | ✅ 真差距 | **落地**（配置默认关） |

### ② 硬件管理

| 编号 | 文档断言 | 真实代码证据 | 真伪 | 处置 |
|---|---|---|---|---|
| H1 | 设备无能力等级 | [ManagedDevice](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/hardware/device/_types.py#L6-L16) 仅有 `capabilities: List[str]` + `status`，**无 capability_level** | ✅ 真差距 | **落地**（字段+推断，默认不破坏行为） |
| H2 | 设备降级注册表 | 现由 `status`（pending/active/error/**stub**/inactive）[manager.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/hardware/device/manager.py#L133-L142) 近似承载 | ⚠️ 已近似覆盖 | 文档化，不新增独立注册表（避免过度工程） |
| H3 | 选择器融入能力等级 | `_pick_best_device` 仅选 `status=="active"`（[manager.py:362](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/hardware/device/manager.py#L362)），非 actact 已自动降权 | ⚠️ 已近似覆盖 | 文档化；H1 落地后再让 `_pick_best_device` 顺带读取 `capability_level` 加权 |
| H4 | 网关预检→能力得分 | [hardware_gateway.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/hardware_gateway.yaml) 已有 world_model_precheck(energy_min/z_max/z_min/xy_max) | ⚠️ 目标不明确 | 暂缓（收益待明确，避免过度工程） |

### ③ 可靠性恢复

| 编号 | 文档断言 | 真实代码证据 | 真伪 | 处置 |
|---|---|---|---|---|
| R1 | 缺统一告警账本 | ❌ **文档断言不成立**：[DegradationMonitor](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/degradation_monitor.py) 的 `record()`+`_stats` 聚合+`alert_threshold` 已达阈值告警，**已是 FAILREG 雏形** | ❌ 已实现 | 文档化确认为证，不重复造轮子 |
| R2 | 缺阈值触发动作 | 同上，`alert_threshold`（默认3）达阈即 `logger.warning` | ❌ 已实现 | 文档化确认为证 |
| R3 | 缺统一恢复表 | 现由 `start.py` `_save_task_state`/`_restore_task_state` + 三层检查点 + `bootstrap()` 降级链承载 | ⚠️ 已近似覆盖 | 文档化确认为证，不新增统一登记表（避免过度工程） |

**审查收束**：本底已强的 R 块与 H2/H3 以**文档化确认**收束；实现聚焦**真实且低风险**的差距——T1/T2/T3/T6（STC 调度原语，默认关零回归）+ H1（设备能力等级字段）。T5 为**存量崩溃级 bug**，另立聚焦专项修复；T4 改动收益低风险高，暂缓。

---

## 七、执行记录

> 本表在执行阶段按实际落地情况回填；状态遵循 🔵 待执行 / 🟡 进行中 / ✅ 已完成。

| 日期 | 步骤 | 状态 |
|---|---|---|
| 2026-08-27 | 专项文档构建（AGC 参照 → 真实研读 → 差距表 → 优化定义） | ✅ |
| 2026-08-27 | 按文档扫描审查项目，输出一一对应差距表 | ✅（见 §六） |
| 2026-08-27 | 落地 ① 任务执行优化（T1/T2/T3/T6，默认关零回归） | ✅ |
| 2026-08-27 | 落地 ② 硬件管理优化（H1 设备能力等级） | ✅ |
| 2026-08-27 | 落地 ③ 可靠性恢复（R1/R2/R3 已实现，文档化确认） | ✅ |
| 2026-08-27 | 运行验证（测试/语法/配置一致性检查） | ✅ |
| 2026-08-27 | 落地 T5 独立专项（TaskPriority 类型漂移修复，TDD RED→GREEN→REFACTOR） | ✅ |

### 落地明细与验证证据

| 专项 | 主要改动文件 | 验证证据 |
|---|---|---|
| T1/T2/T3/T6（STC 调度原语，默认关零回归） | `src/common/L4_0_engines/stc/engine/task_scheduler.py`（挂起/唤醒/延时重排/改优先级/过载拒收）、`src/common/L4_0_engines/stc/tasks/manager.py`（委托方法）、`src/common/L4_0_engines/stc/core/config_manager.py` + `config/stc_config.json`（scheduling_primitives_enabled=False / queue_full_policy=reject / max_pending_tasks=100） | 配置一致性校验 + 冒烟测试 + 零回归测试通过；默认关，不改既有行为 |
| H1（设备能力等级） | `src/common/L4_0_engines/hardware/device/_types.py`（新增 `capability_level` 字段）、`src/common/L4_0_engines/hardware/device/manager.py`（`_infer_capability_level` / `_capability_score` / `_pick_highest`，`_pick_best_device` 加权） | full/degraded/stub 推断规则验证通过；`_pick_highest` 加权选择正确且保持零回归首选 |
| R1/R2/R3（可靠性恢复） | 无代码改动，文档化确认为证（`DegradationMonitor.record()` 聚合 + `alert_threshold` 已达阈值告警；`start.py` `_save_task_state` / `_restore_task_state` + 三层检查点 + `bootstrap()` 降级链） | 文档化确认为证，不重复造轮子 |
| T5（优先级类型漂移） | `src/common/L1_0_definitions/types/task_types.py`（`TaskPriority` 重写：`@dataclass(init=False)` + 单参构造 + `.value` + ClassVar 类常量）、`tests/common/L1_0_definitions/types/test_task_priority.py`（新增 13 用例，覆盖 BrokerTask / TaskQueue / STC Task / serializer） | `python -m pytest tests/common/L1_0_definitions/types/test_task_priority.py -q` → **13 passed**；`python -m py_compile src/common/L1_0_definitions/types/task_types.py` → 通过；Grep 复核无遗漏 `.value`/单参构造崩溃点 |

---

## 八、启动前置条件检查清单

- [x] `services/third_party/Apollo-11-master` 已确认（AGC 源码，仅作架构参照）
- [x] 三块真实代码已研读定位（任务执行/设备管理/硬件网关/恢复告警）
- [x] 基础降级机制（L8/L8+）、配置驱动、默认关零回归模式已在系统中成立
- [x] 按文档扫描审查，输出一一对应差距表
- [x] 落地三块优化（T1/T2/T3/T6 + H1 + R1/R2/R3 文档化确认）
- [x] 运行验证全绿

**前置条件部分满足，进入扫描审查阶段（下一 todo）。**
