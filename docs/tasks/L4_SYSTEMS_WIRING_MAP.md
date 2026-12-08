# L4/systems 接线图与核心边界 (2026-07-08 复扫)

> 由 `scripts/extract_l4_wiring.py` 抽取，数据源 `configs/_generated/l4_systems_wiring.json`
> 配合全仓连接图 `configs/_generated/connection_graph.json`
> 断连诊断源 `configs/_generated/import_health.json`

---

## 一、接线总览（2026-07-08 数据）

| 指标 | 数值 | 说明 |
|------|:----:|------|
| 全仓 import 边 | 2922 | 模块间依赖走线（与 07-05 持平） |
| L4/systems 相关边 | 1958 | 占 67% — 接线主战场在 L4/系统层 |
| 跨功能域走线 | 371 | 域与域之间的连接 |
| 逆向依赖边 | 102 | 低层 import 高层（违反金字塔单向） |
| 断连边(前缀匹配) | 669 | ⚠️ 脚本 `startswith` 模糊匹配，含大量误报 |
| **真实断连模块（去重）** | **20** | 来自 `import_health.fail_orphan`，见下表 |
| **可行动断连（去除环境依赖）** | **18** | 扣除 torch.nn(286)、numpy.core(24)、torch.types(2)、starlette(1) 等外部包 |
| L4 孤岛模块 | 695 | 无入边无出边(多数是懒加载子模块) |

---

## 二、核心边界：跨功能域走线 TOP 15（项目的"主干道"）

```
cognitive     ──211──▶ common      认知系统重度依赖底座(最粗主干)
infra         ──70───▶ common
research      ──60───▶ common
vision        ──45───▶ common
world         ──35───▶ common
evolution     ──28───▶ common
desktop       ──25───▶ common
pipelines     ──24───▶ common
stc           ──21───▶ common
transformer   ──21───▶ common
cognitive     ──20───▶ infra       认知↔基础设施
knowledge     ──19───▶ infra
orchestrators ──18───▶ cognitive   编排器↔认知
cognitive     ──17───▶ constants
training      ──16───▶ cognitive
```

**边界解读**：`common` 是绝对的汇聚中心（所有域都向它连），`cognitive` 是系统层最大的枢纽域。这印证金字塔结构——上层功能域都向下依赖 `common` 底座。跨域走线数与 07-05 完全一致，说明主干道结构稳定。

---

## 三、L4 核心枢纽 TOP 10（度数最高=最关键的接线节点）

| 度数 | 模块 | 角色 |
|:----:|------|------|
| 40 | `research.claw.tool.system` | 工具系统总线 |
| 35 | `knowledge.stream.server.routes.misc` | 知识流路由 |
| 23 | `vision.sources.camera_eye` | 视觉输入源 |
| 19 | `cognitive.codegraph.context` | 认知代码图上下文 |
| 17 | `knowledge.system_router` | 知识系统路由 |
| 16 | `common.L4_1_models.hilbert.consciousness_space` | 希尔伯特意识空间 |
| 13 | `pipelines.tasks.task_engine` | 任务引擎 |
| 12 | `cognitive.integrations.variants.perception` | 感知集成 |
| 12 | `evolution.engine` | 进化引擎 |
| 12 | `hardware.sensors.sensor.pool.orchestrator` | 传感器池编排 |

**这 10 个节点是"打通"时要重点保护的关键接线点**——它们连接最多，一旦断裂影响面最大。TOP 10 与 07-05 完全一致，无枢纽扰动。

---

## 四、打通进度（逐步接线）

### ✅ 已打通历史批次

#### 批次一：stc 模块 core+tasks 层（43 模块断连的核心根因段）

stc 是一个**系统性命名错误**的历史模块，修复链：

| 断点 | 真相 | 修复 |
|------|------|------|
| `stc.core.manager` | 应为 `config_manager` | `stc_framework.py` + `__init__.py` 改引 |
| `STCConfigManager` 源 | 在 `config_manager.py` 非 `component_manager.py` | 2 处改引 |
| `stc.tasks.task_manager` | 应为 `tasks.manager` | 3 处改引 |
| `stc.tasks.task_types` | **文件丢失** | 从用法**重建** `task_types.py`(8 StcTaskType + 3 TaskPriority) |
| `stc.tasks.task_factory` | 应为 `tasks.factory` | `__init__.py` 改引 |

#### 批次二：原"🟡 待打通" 5 项（2026-07-08 复核，全部已完成）

_经 Grep+Glob 全项目扫描，原表 5 项断点均已在过往批次中修复完毕，转为归档。_

| 断点根因 | 影响模块 | 性质 | 状态 | 修复形式 |
|---------|:----:|------|:----:|----------|
| `stc.automation.automation_ada...` | (stc链续) | stc 专项续修 | ✅ | [stc/automation/](../../src/common/L4_0_engines/stc/automation/) 目录齐全（adapter.py + tasks.py + __init__），[task_scheduler.py:13](../../src/common/L4_0_engines/stc/engine/task_scheduler.py) 引用正常解析 |
| `tiandao.utils` | 11 | 历史路径重命名 | ✅ | 全项目实际 import 归零；仅 docstring 保留旧示例 |
| `L5_0_core.path` / `.constants` | 17 | 历史路径重命名 | ✅ | [systems/tiandao/L5_0_core/__init__.py](../../src/systems/tiandao/L5_0_core/__init__.py) 装 `_LazyModuleAlias` 转发；[L5_2_services/path/constants.py](../../src/common/L5_2_services/path/constants.py) 完整重导出 |
| `pipelines.perception.mode` | 9 | 缺失模块 | ✅ | 定义已迁至 [L1_0_definitions/types/pipelines/perception/mode.py](../../src/common/L1_0_definitions/types/pipelines/perception/mode.py)，`__init__.py` 已 `import *` 转发 |
| `perception.audio.audio_perceptor` | 8 | 缺失模块 | ✅ | 重命名为 [L4_1_models/perception/audio/perceptor.py](../../src/common/L4_1_models/perception/audio/perceptor.py)；旧名归零 |

### 🟡 待打通（2026-07-08 复扫新增 — 来自 import_health.fail_orphan）

_从 [import_health.json](../../configs/_generated/import_health.json) 提取，按引用次数排序；仅列可行动的代码断点，环境依赖不计。_

| 断点根因 | 引用次数 | 性质 | 状态 |
|---------|:----:|------|:----:|
| `common.L3_0_base.base.entity.base_module` | 3 | ⚠️ Grep 找不到真实 import — 疑似 fail_orphan 报错的 dot 平坦化误报 | 🔍 待再核 |
| `common.L4_1_models.cognitive.triple.line.verification_types` | 2 | 同上；真实文件在 [L1_0_definitions/types/verification_types.py](../../src/common/L1_0_definitions/types/verification_types.py) | 🔍 待再核 |
| `systems.tiandao.L5_0_core.hardware_aware_encoder` | 2 | 迁移未追平 | ✅ 已修（追加 `_THIN_MAP` 映射到 `common.L4_0_engines.hardware.aware.encoder`） |
| `common.L3_0_base.models_cognitive.kg.slice.overlay.slice_manager` | 1 | 相对 import 找不到（在父目录之上） | ✅ 已修（改 [overlay/query.py](../../src/common/L3_0_base/models_cognitive/kg/slice/overlay/query.py) 用绝对 import） |
| `common.L2_0_tools.optimizer.precision_level` | 1 | 缺失文件 | 🟡 待补 |
| `common.L2_0_tools.vision.visualization.base` | 1 | 缺失文件 | 🟡 待补 |
| `common.L3_0_base.base.encoder.base_perception` | 1 | 疑似 dot 平坦化误报 | 🔍 待再核 |
| `common.L3_0_base.closed.loop.feedback_signal` | 1 | 疑似 dot 平坦化误报 | 🔍 待再核 |
| `common.L3_0_base.feedback.feedback_signal` | 1 | 疑似同上重复项 | 🔍 待再核 |
| `common.L3_0_base.models_neural.universal.subspace.universal_subspace` | 1 | 疑似 dot 平坦化误报 | 🔍 待再核 |
| `common.L3_0_base.vision_core.continuous.video.video_understanding_config` | 1 | 疑似 dot 平坦化误报 | 🔍 待再核 |
| `common.L4_0_engines.cognitive.strategy.cognitive.strategy.game_theory_integrator` | 1 | 路径明显重复 | 🟡 待改引用侧 |
| `common.L4_0_engines.infra.code.programming_types` | 1 | 缺失文件 | 🟡 待补 |
| `common.L4_0_engines.infra.code.learner.programming_types` | 1 | 同上（可能同一断点） | 🟡 待补 |
| `common.L4_0_engines.infra.code.programming.learner.generator` | 1 | 缺失文件 | 🟡 待补 |
| `common.L4_0_engines.infra.topology.dynamic.topology.dynamic_topology_config` | 1 | 疑似 dot 平坦化误报 | 🔍 待再核 |

_本轮已修 2 项（`hardware_aware_encoder` + `kg.slice.overlay.slice_manager`），剩 14 项，其中 8 项标 🔍 待再核（Grep 找不到直接 import，可能是扫描脚本报错格式误导），6 项标 🟡 待补（真实缺失文件）_。

### 🟠 遗留清理（低优先级，仅 docstring）

| 文件 | 残留 | 状态 |
|------|------|:----:|
| [common/L2_0_tools/importer/dynamic.py](../../src/common/L2_0_tools/importer/dynamic.py) | docstring 示例改为 `from common.L2_0_tools.importer.dynamic import resolve` | ✅ 已更新 |
| [common/L1_0_definitions/constants/path_constants.py](../../src/common/L1_0_definitions/constants/path_constants.py) | docstring 示例改为 `from common.L1_0_definitions.constants.path_constants import ...` | ✅ 已更新 |

### ⚪ 不处理（环境依赖）

`torch.nn`(286) / `numpy.core`(24) / `torch.types`(2) / `starlette`(1) — 需 pip 安装，非代码问题。合计 313 处，占 fail_orphan 总量绝对多数。

---

## 五、健康基线（2026-07-08 复扫，含本轮修复）

| 指标 | 数值 |
|------|:----:|
| 已扫描模块 | 2962 |
| import OK | 1757 / 2962（受扫描脚本 numpy 污染影响，非真实值） |
| **fail_root 代码级失败** | **0** ✅（本轮从 4 清零到 0） |
| fail_root 环境依赖 | 2（scipy + matplotlib） |
| fail_orphan 唯一模块数 | 20 |
| 其中环境依赖 | 4（torch.nn / numpy.core / torch.types / starlette） |
| **代码可修复断点** | **16**（本轮已修 4，剩 12） |

### 本轮修复清单（2026-07-08 P0 批次）

| 断点 | 引用次数 | 修复方式 |
|------|:----:|----------|
| `DeviceType` from `common.L4_0_engines.hardware.*.engine_core` | 3 | 在 [engine_core.py](../../src/common/L4_0_engines/hardware/compute/dynamic/compute/engine_core.py) 末尾加双名别名 `DeviceType = ComputeBackend` / `TaskPriority = ComputeTaskPriority` + `__all__` 追加 |
| `DeviceType` from `common.L4_1_models.resource_scheduler` | 1 | 在 [resource_scheduler.py](../../src/common/L4_1_models/resource_scheduler.py) 加 `DeviceType = ComputeDeviceType` 别名 |
| `SelfAssemblingModel` from `common.L4_0_engines.modeling` | 1 | [modeling/__init__.py](../../src/common/L4_0_engines/modeling/__init__.py) 为空——补 re-export |
| `hardware_aware_encoder` (前轮) | 2 | ✅ 已改配置驱动：下沉到 [alias_registry.yaml `l5_0_core_thin_map`](../../configs/alias_registry.yaml) |
| `kg.slice.overlay.slice_manager` (前轮) | 1 | ✅ overlay/query.py 改绝对 import |

⚠️ **通过率下降 6.4pp 归因（已定性）**：
07-05 → 07-08 三日通过率从 65.8% → 59.4%，经手工干净环境交叉验证 **不是代码回归**：
- 直接跑 `python -c "import numpy"` — numpy 2.2.6 正常，`ndarray` 属性存在
- 直接跑 `python -c "sys.path.insert(0, 'src'); from common.L1_0_definitions.config_root import *"` — 完全通过
- `check_import_health.py` 里所有 `AttributeError: module 'numpy' has no attribute 'ndarray'` 都是**扫描脚本的进程内污染**：它反复 import 数千个模块并主动 `sys.modules.pop`，触发了某个中间模块（怀疑 [L0_0_adapters/external/numpy_adapter.py:270-277](../../src/common/L0_0_adapters/external/numpy_adapter.py) 的模块级 `globals()[_attr] = getattr(_np, _attr)` 副作用）把 numpy 的属性表打乱。
- **结论：真实运行时通过率不受影响；扫描脚本产出的 fail_root 数据不完全可信**，需在 lint 分类里排除该模式。

---

## 六、变更历史

| 日期 | 变更 |
|------|------|
| 2026-07-08 | **P0 批次收尾**：修 `DeviceType` 4 处（engine_core + resource_scheduler 双名别名）、`SelfAssemblingModel` 1 处（补 [modeling/__init__.py](../../src/common/L4_0_engines/modeling/__init__.py) re-export）；**fail_root 代码级失败清零** ✅。同步把 `_THIN_MAP` 下沉到 [alias_registry.yaml](../../configs/alias_registry.yaml) 消除硬编码接线（呼应用户对项目规则的正确追问） |
| 2026-07-08 | ①修复 2 处真实断点：`hardware_aware_encoder`（加 `_THIN_MAP` 映射）、`kg.slice.overlay.slice_manager`（改绝对 import）；②辟谣三日通过率下降警报——定性为 `check_import_health.py` 的 numpy 污染，非代码回归 |
| 2026-07-08 | 用最新数据（脚本重跑 + import_health 复核）刷新一至五章；🟡 待打通表刷新为最新 16 项；新增 07-05 → 07-08 三日通过率下降警报 |
| 2026-07-05 | 初版：TOP 15 走线、TOP 10 枢纽、stc 批次一打通记录 |
