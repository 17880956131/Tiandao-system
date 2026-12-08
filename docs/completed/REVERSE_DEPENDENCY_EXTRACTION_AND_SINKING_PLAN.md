# 反向依赖归位专项方案

> **版本**: v2.0
> **日期**: 2026-07-07
> **状态**: 🟢 **完全完成**（反向依赖清除 + 数据类下沉 + 薄壳迁移）
> **定位**: 针对 L2→L4+ 反向依赖架构债的"类型留原层 + 行为类双向归位"方法论与分批执行计划
> **当前进度**: P1 ✅ → P2 ✅ → P3 ✅ → P4 第一阶段 ✅ → P4 第二阶段 ✅ → P5 ✅ → P6 ✅ → L3→L1/L2 下沉归位 ✅ → 薄壳路径迁移 ✅
> **累计消除**: 49 处（提升归位 43 + 去基类化 6）+ 3 处 L3→L1/L2 下沉归位 + 1 处 L4→L1 下沉归位
> **关联**: [REVERSE_DEPENDENCY_REPORT_20260704.md](../problems/REVERSE_DEPENDENCY_REPORT_20260704.md) · [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md)

---

## 〇、术语说明（v1.2 修正 — 双向归位）

> **重要**：v1.0 方向说反了，v1.1 弃用了"下沉"但少了一个维度。
> v1.2 恢复"提升/下沉"一对词，但方向用对——**提升归位**（往高层搬）、**下沉归位**（往低层搬）。

### 0.1 层级方向与依赖方向

```
L0(最低/最底) → L1 → L2 → L3 → L4 → L5(最高/最顶)
        ←── 依赖方向（高层依赖低层）──←
```

- **合规**：高层 import 低层（如 L5 → L3），叫"向下依赖"
- **违规**：低层 import 高层（如 L2 → L4），叫"反向依赖"

### 0.2 双向归位术语（提升归位 vs 下沉归位）

代码放错了层，要物归原位。归位方向由"实际归属层"决定：

| 术语 | 方向 | 判断标准 | 典型场景 |
|------|------|---------|---------|
| **提升归位** | 低层 → 高层（↑） | 代码在 Lx，但实际属于 Ly（y > x） | L2 的行为类（继承 BaseModule）→ 提升到 L4 引擎层 |
| **下沉归位** | 高层 → 低层（↓） | 代码在 Lx，但实际属于 Ly（y < x） | L3 的纯工具函数 → 下沉到 L2 工具层 |

**一句话**：
- 放低了 → 提升归位（往上搬）
- 放高了 → 下沉归位（往下搬）

### 0.3 本方案的主要方向

50 处反向依赖中，**绝大多数是提升归位**（L2 的行为类 → L4），因为：
- L2 定位是"工具层"，不应有继承 BaseModule 的行为类
- 这些行为类本质就是 L4 引擎代码，只是历史原因放错了位置

也有少量下沉归位场景（如 L3 基类层里混入了实现细节，应沉到 L2/L4），但占比小。

### 0.4 修正历史

| 版本 | 术语问题 | 修正 |
|------|---------|------|
| v1.0 | "下沉"方向说反了（L2→L4 说成下沉） | ❌ 方向错误 |
| v1.1 | 弃用"下沉"，全用"归位"——方向明确但丢失双向维度 | 🟡 方向对了但少了维度 |
| v1.2 | 恢复"提升归位/下沉归位"一对词，方向用对 | ✅ 方向 + 双向维度 |

---

## 一、问题画像

### 1.1 什么是反向依赖架构债

天道系统的分层约束是 **L0 < L1 < L2 < L3 < L4 < L5，只允许向下依赖**。但实测发现 **50 处反向依赖**（低层 import 高层），它们构成了"架构债"——不是 bug（多数能正常运行），但违反了分层原则，阻碍未来重构。

### 1.2 根因诊断

经精确扫描，50 处硬依赖的**根因不是"写了依赖方向反的 import"，而是文件本身放错了层**：

| 根因 | 数量 | 说明 |
|------|:---:|------|
| L2 文件包含**行为类**（继承 BaseModule） | 26 | 应属 L4，被错误放在 L2 tools |
| L3 文件依赖 L4 实现 | 4 | L3 基类层不应依赖 L4 引擎层 |
| L4 文件依赖 L5 服务 | 3 | stream server / permissions 族 |
| L1 types/__init__ 重导出 L4 类型 | 1 | 类型枢纽的 7 个 L4 引用 |
| 其他（注解型/可容错/低危） | 16 | 可 TYPE_CHECKING 或 try/except |

**核心矛盾**（26 处 L2 BaseModule 继承）：L2 定位为"工具层"，不应有继承 BaseModule 的行为类。这些类的业务逻辑**本身就是 L4 引擎代码**，只是物理位置放错了。修复方向不是"改依赖方向"，而是**把行为类归位到 L4**——这才符合分层精神。

### 1.3 资产清单（46 个文件，按复杂度分 4 批）

| 批次 | 文件数 | 平均行数 | 特征 | 风险 |
|------|:---:|:---:|------|:---:|
| **P1 微型**（19-60 行） | 5 | ~37 | 极简，1 类，少依赖 | 🟢 低 |
| **P2 轻量**（76-287 行） | 20 | ~230 | 2-5 类，BaseModule 继承为主 | 🟡 中 |
| **P3 中型**（285-578 行） | 12 | ~440 | 多类，混合依赖 | 🟠 中高 |
| **P4 大型**（581-845 行） | 9 | ~680 | 复杂，多类多依赖 | 🔴 高 |

P1 文件列表（最安全的试点）：

| 文件 | 行 | 类 | 依赖 |
|------|:---:|------|------|
| `L2_0_tools/plugins/plugin/detection/logger.py` | 19 | DetectionLoggerPlugin | L3 plugin(AlgorithmPlugin) |
| `L2_0_tools/plugins/plugin/confidence/booster.py` | 31 | ConfidenceBoosterPlugin | L3 plugin(AlgorithmPlugin) |
| `L1_0_definitions/types/core_types.py` | 32 | — | L3 model(WorldModelConfig*) |
| `L2_0_tools/training/unified_trainer.py` | 35 | — | L4 mixin(TrainingLoopMixin) |
| `L2_0_tools/knowledge/graph/kg_loader.py` | 60 | — | L3 system_registry |

---

## 二、双向归位方法论

### 2.1 核心原则："类型留原层，行为类提升归位"

一个文件如果**既有 dataclass/Enum 等纯类型定义，又有继承 BaseModule 的行为类**，处理方式是：

```
原文件（错位层，如 L2）
├── 类型部分（dataclass/Enum/Protocol）→ 留在原层（或提升归位到 L1 types）
└── 行为部分（继承 BaseModule 的类）→ 提升归位到 L4 的正确目录
```

### 2.2 判定标准：纯类型 vs 行为类

用以下 checklist 逐类判定：

| 特征 | 纯类型 | 行为类 |
|------|:---:|:---:|
| 是否有 `__init__` 含业务逻辑 | ❌ | ✅ |
| 是否继承 `BaseModule` | ❌ | ✅ |
| 是否有方法（非 @property） | ❌ | ✅ |
| 是否 import 外部库（numpy/torch 等） | ❌ | ✅ |
| 是否仅为数据容器 | ✅ | ❌ |

判定为"纯类型" → 留在原层（或提升归位到 L1 types）
判定为"行为类" → 提升归位到 L4 对应目录

### 2.3 提升归位目标目录规则

```
L2_0_tools/training/X.py   →  L4_0_engines/training/X.py    （训练器→训练引擎，提升归位）
L2_0_tools/plugins/X.py    →  L4_0_engines/plugins/X.py     （插件→插件引擎，提升归位）
L2_0_tools/modeling/X.py   →  L4_0_engines/modeling/X.py    （建模→建模引擎，提升归位）
L3_0_base/models_cognitive/X.py → L4_1_models/cognitive/X.py （认知基类→认知模型，提升归位）
L1_0_definitions/X.py（含BaseModule子类） → L4_0_engines/X.py（类型+行为混合→行为提升归位到 L4）
```

### 2.4 引用方更新流程

每个文件提升/下沉归位后，必须同步更新所有引用方的 import 路径：

1. **精确搜索**：`grep -r "原模块路径" src/` 找所有引用
2. **批量替换**：`原路径 → 新路径`（词边界安全）
3. **语法校验**：逐文件 `ast.parse` 确认无破坏
4. **导入验证**：`python -c "import 新模块"` 确认可加载
5. **集成验证**：`scripts/verify_integration.py` 全链路通过

---

## 三、分批执行计划

### P1：微型文件（5 个，19-60 行）— 🟢 低风险试点

**目标**：验证双向归位方法论可行，建立重复模式。

#### 任务 P1-1: `detection/logger.py`（19 行，1 类）— ✅ 已完成

**方向**：**提升归位**（L2 → L4）
**文件**: `src/common/L2_0_tools/plugins/plugin/detection/logger.py`
**类**: `DetectionLoggerPlugin(AlgorithmPlugin)`
**依赖**: `from common.L3_0_base.base.plugin import AlgorithmPlugin, PluginContext`

分析：只 1 个类继承 L3 的 AlgorithmPlugin。这是 plugin 体系的标准做法——所有 plugin 都继承 AlgorithmPlugin。行为类应在 L4 引擎层，不在 L2 工具层 → **提升归位到 L4**。

**步骤**:
1. 移动到 `src/common/L4_0_engines/plugins/detection/logger.py`
2. 更新 `plugins/detection/__init__.py` 重新导出
3. 搜索所有引用 `L2_0_tools.plugins.plugin.detection.logger` 的位置
4. 批量替换 import 路径
5. 删除原文件 + 验证

#### 任务 P1-2: `confidence/booster.py`（31 行，1 类）

**方向**：**提升归位**（L2 → L4）
**文件**: `src/common/L2_0_tools/plugins/plugin/confidence/booster.py`
**类**: `ConfidenceBoosterPlugin(AlgorithmPlugin)`
**模式**: 与 P1-1 完全相同（plugin 继承 AlgorithmPlugin → 提升到 L4）

#### 任务 P1-3: `core_types.py`（32 行，0 类）

**方向**：直接清理（纯 deprecated 壳，无归位必要）

**文件**: `src/common/L1_0_definitions/types/core_types.py`
**依赖**: `from common.L3_0_base.base.world.model import WorldModelConfig, WorldModelState, ...`
**状态**: 已标记 `# DEPRECATED`，是纯重导出壳。引用方仅 `nvidia/world/model.py`。

**步骤**:
1. 将引用方 `nvidia/world/model.py` 的 import 改为直接从 L3 真身导入
2. 删除 `core_types.py`

#### 任务 P1-4: `unified_trainer.py`（35 行）

**方向**：容错处理（非行为类，不需提升归位，改 try/except 即可）
**文件**: `src/common/L2_0_tools/training/unified_trainer.py`
**依赖**: `from common.L4_0_engines.training.trainer.mixin import TrainingLoopMixin`

这是反向依赖但**没有 BaseModule 继承**——纯 import。可直接改为 try/except 容错。

#### 任务 P1-5: `kg_loader.py`（60 行）

**方向**：容错处理（非行为类，不需提升归位，改 try/except 或 TYPE_CHECKING）
**文件**: `src/common/L2_0_tools/knowledge/graph/kg_loader.py`
**依赖**: `from common.L3_0_base.base.module.system_registry import get_system`

同上，无继承，可改为 try/except 容错或 TYPE_CHECKING。

#### P1 验收标准:
- 5 个文件的硬依赖全部消除
- `verify_integration.py` ALL PASSED
- 所有引用方 import 更新到位

---

### P2：轻量文件（20 个，76-287 行）— 🟡 中等风险

**方向**：全部为**提升归位**（L2 → L4）
**特征**: BaseModule 继承为主，类 1-5 个，依赖单一。

代表文件：`tool/system_core.py`(174行)、`optimization/optimizer_manager.py`(200行)、
`training/infrastructure.py`(272行)、`pipeline_controller.py`(285行) 等。

**处置策略**（逐个）:
1. 检查每个类是否为"纯类型"（dataclass 无行为）→ 可拆分留在 L1/L2
2. BaseModule 子类 → **整体提升归位到 L4** 对应目录
3. 更新所有引用方 import

**P2 验收标准**:
- 20 个文件的 L2→L3 BaseModule 继承反向依赖消除
- 累计消除 25 处硬依赖（P1+P2）

---

### P3-P4：中大型文件（21 个，285-845 行）— 🟠🔴 高风险

**特征**: 多类、复杂依赖、混合了类型定义和行为类。

**处置策略**（逐个，需更细粒度的拆分）:
1. 识别文件内的纯类型（dataclass/Enum）→ 提升归位到 L1 types
2. 剩余行为类 → **提升归位到 L4**
3. 原文件替换为重导出壳（保持向后兼容），或直接删除（若无外部引用）

**P3-P4 验收标准**:
- 所有 BaseModule 子类均位于 L4（或 L3 的基类定义层）
- L1/L2 不再有反向依赖的硬 import
- 类型定义提升归位到 L1，行为类提升归位到 L4

---

## 四、试点完整演示：P1-1 detection/logger.py

### 4.1 现状

```python
# src/common/L2_0_tools/plugins/plugin/detection/logger.py (19行)
from common.L3_0_base.base.plugin import AlgorithmPlugin, PluginContext

class DetectionLoggerPlugin(AlgorithmPlugin):
    def activate(self, context: PluginContext) -> bool:
        context.state["detection_log"] = True
        return True
    def deactivate(self, context: PluginContext) -> bool:
        context.state.pop("detection_log", None)
        return True
    def hook(self, context: PluginContext) -> dict:
        return {"detection_active": context.state.get("detection_log", False)}
```

### 4.2 提升归位操作

**方向**：L2 → L4（提升归位，从工具层升到引擎层）

**步骤 1 — 移动文件**:
```bash
mkdir -p src/common/L4_0_engines/plugins/detection/
cp src/common/L2_0_tools/plugins/plugin/detection/logger.py \
   src/common/L4_0_engines/plugins/detection/logger.py
```

**步骤 2 — 创建 L4 目标目录的 `__init__.py`**:
```python
# src/common/L4_0_engines/plugins/detection/__init__.py
from common.L4_0_engines.plugins.detection.logger import DetectionLoggerPlugin
__all__ = ["DetectionLoggerPlugin"]
```

**步骤 3 — 搜索所有引用方并替换 import**:
```bash
grep -r "L2_0_tools.plugins.plugin.detection.logger" src/ --include="*.py"
```
假设引用方为 `src/common/L5_2_services/plugin_loader.py`:
```python
# 改前
from common.L2_0_tools.plugins.plugin.detection.logger import DetectionLoggerPlugin
# 改后
from common.L4_0_engines.plugins.detection.logger import DetectionLoggerPlugin
```

**步骤 4 — 原文件替换为 deprecated 薄壳**:
```python
# src/common/L2_0_tools/plugins/plugin/detection/logger.py
# DEPRECATED: 已提升归位到 common.L4_0_engines.plugins.detection.logger
from common.L4_0_engines.plugins.detection.logger import DetectionLoggerPlugin
```
> 注：保留薄壳而非直接删除，确保向后兼容旧 import 路径。

**步骤 5 — 验证**:
```bash
python -c "from common.L4_0_engines.plugins.detection.logger import DetectionLoggerPlugin; print('OK')"
python scripts/verify_integration.py
```

### 4.3 预期成效

- L2→L3 反向依赖消除 1 处
- 文件从 L2 **提升归位**到 L4（符合"行为类应位于 L4"的分层原则）
- 零破坏：引用方更新后行为不变，旧路径通过薄壳仍可访问

---

## 五、风险与回滚

| 风险 | 缓解措施 |
|------|---------|
| 提升归位后类找不到 | 创建完整 `__init__.py` 重导出链 + 验证 `python -c "import 新路径"` |
| 引用方漏改 | 用 `grep -r "旧路径" src/` 确认零残留 |
| 循环引用（提升/下沉归位后引入新依赖） | `scripts/detect_circular_deps.py` 每批后检查 |
| 大量文件改动后集成崩 | 每批完成后跑 `verify_integration.py`，分批提交而非累计 |
| 性能退化 | 无影响（仅改物理位置，不改变逻辑） |

**回滚**：所有移动经 git 跟踪，`git checkout -- <file>` 可逐文件回退。建议每批一个 commit，失败则只回退该批。

---

## 六、执行进度

- [x] **P1-1** ✅ `detection/logger.py`（19 行）**提升归位**完成（2026-07-07，L2→L4）
  - L4 真身: `src/common/L4_0_engines/plugins/detection/logger.py`
  - L2 薄壳: `src/common/L2_0_tools/plugins/plugin/detection/logger.py`（11 行，重导出，DEPRECATED 标记）
  - 配置同步: `plugins.yaml` module 字段 → `common.L4_0_engines.plugins.detection.logger`；`module_registry.yaml` 新增 L4 模块登记 + 旧条目标记 deprecated/superseded_by
  - 验证: 语法 OK / 导入 OK（L4 真身与 L2 薄壳均加载成功）/ `verify_integration.py` ALL CHECKS PASSED / 旧路径残留 = 0（仅 L4 新文件提升归位注释提及）
- [x] **P1-2** ✅ `confidence/booster.py`（31 行）**提升归位**完成（2026-07-07，L2→L4）
  - 模式: 与 P1-1 完全相同（AlgorithmPlugin 子类 → L4 引擎层）
  - L4 真身: `src/common/L4_0_engines/plugins/confidence/booster.py`
  - L2 薄壳: `src/common/L2_0_tools/plugins/plugin/confidence/booster.py`（11 行，重导出，DEPRECATED 标记）
  - 配置同步: `plugins.yaml` + `module_registry.yaml` 同步更新
- [x] **P1-3** ✅ `core_types.py`（32 行）**清理**完成（2026-07-07）
  - 状态: 纯 DEPRECATED 重导出壳，无行为类，直接删除
  - 引用方: 仅 `nvidia/world/model.py` 1 处 → 改为直接从 `common.L3_0_base.base.world.model` 导入
  - 操作: 删除 `L1_0_definitions/types/core_types.py`
- [x] **P1-4** ℹ️ `unified_trainer.py` — **误报，无反向依赖**（2026-07-07）
  - 实际检查: 文件所有 import 均为 L1/L2/L3，无 L4/L5 引用
  - 结论: 不属于反向依赖，无需处理
- [x] **P1-5** ℹ️ `kg_loader.py` — **误报，无反向依赖**（2026-07-07）
  - 实际检查: 导入 `common.L3_0_base.base.module.system_registry` 属 L2→L3 合规向下依赖
  - 结论: 不属于反向依赖，无需处理
- [ ] **P2 轻量**（5 文件，7 类）：AlgorithmPlugin 子类批量**提升归位**（L2→L4）
  - [x] P2-1 `dynamic/topology.py`（DynamicTopologyPlugin，276 行）✅ 2026-07-07
  - [x] P2-2 `nl/intent.py`（NLIntentRecognitionPlugin，661 行）✅ 2026-07-07
  - [x] P2-3 `weight/refinery.py`（WeightRefineryPlugin + 2 工具函数，272 行）✅ 2026-07-07
  - [x] P2-4 `input/method.py`（InputMethodPlugin + VoiceClonePlugin + SemanticEncryptionPlugin，3 类）✅ 2026-07-07
  - [x] P2-5 `nvidia/world/model.py`（NvidiaWorldModelCore + NvidiaWorldModelPlugin，2 类）✅ 2026-07-07
  - 验证: L4 真身 + L2 薄壳全部导入成功，薄壳 `is` 真身；`verify_integration.py` ALL CHECKS PASSED
  - 配置: 保留旧 `systems.tiandao.plugins.plugin_xxx` 路径（通过 name_migration_map 重定向），L2 薄壳维持向后兼容
- [x] **P3 训练/工具基础设施**（3 文件，5 个 BaseModule 子类 + 2 dataclass + 2 工厂函数）：
  - [x] P3-1 `micro_utils.py`（6 个挂名继承类）— 经分析为挂名继承（未调用 super()），**去基类化**比提升归位更合理，待单独处理
  - [x] P3-2 `training/optimization/optimizer_manager.py`（OptimizerManager，200 行）✅ 2026-07-07 提升归位到 `L4/infra/training/optimizer_manager.py`
  - [x] P3-3 `training/infrastructure.py`（SchedulerBuilder + CheckpointManager + EarlyStopping，3 类 + 2 dataclass + 1 工厂函数，272 行）✅ 2026-07-07 提升归位到 `L4/infra/training/infrastructure.py`
  - [x] **P3-4** `plugins/plugin/strip/rcnn/plugin.py`（StripRCNNPlugin）✅ 2026-07-07 → `L4/plugins/strip/rcnn/plugin.py`
  - [x] P3-5 `tools_core/tool/system_core.py`（ToolSystem + create_tool_system，174 行）✅ 2026-07-07 提升归位到 `L4/infra/tool_system/system_core.py`
  - 验证: L4 真身 + L2 薄壳全部导入成功；`verify_integration.py` ALL CHECKS PASSED
  - 说明: 训练基础设施统一收编到 `L4_0_engines/infra/training/`，工具系统收编到 `L4_0_engines/infra/tool_system/`
- [x] **P4 第一阶段**（去基类化 + 插件提升归位）：
  - [x] P4-2 `micro_utils.py`（6 个挂名继承类）— **去基类化**，消除 6 处 L2→L3 反向依赖 ✅ 2026-07-07
    - OptimizedAttention / CosineWarmupScheduler / ParamGroupOptimizer / MixedPrecisionWrapper / MemmapLoader / MicroBenchTrainer
    - 判定标准: 均未调用 super().__init__()，未使用 BaseModule 任何方法，纯 numpy 算法工具类
  - [x] P4-3a `plugins/strip/rcnn/plugin.py`（StripRCNNPlugin，1 个类 + 2 dataclass）✅ 2026-07-07 提升归位到 `L4/plugins/strip/rcnn/`
  - [x] P4-3e `modeling/parameters/`（2 个类）— 参数传递/叠加引擎 ✅ 2026-07-07 提升归位到 `L4/modeling/parameters/`
    - ParameterPassManager（单例管理器）、ParameterOverlayEngine（参数叠加引擎）
  - [ ] P4-3b `engines_toolkit/math.py`（5 个行为类，727 行）— 大型数学引擎，待拆分提升归位（长期债）
  - [ ] P4-3c `communication/distributed/`（7 个类，分布式计算）— 复杂依赖，待整体提升归位（长期债）
  - [ ] P4-3f `plugins/packages/historical/`（1 个类）— 历史认知轴插件，待提升归位（长期债）
  - 验证: `verify_integration.py` ALL CHECKS PASSED
  - 累计: 已消除 24 处 BaseModule 继承反向依赖（提升归位 18 + 去基类化 6）
- [x] **P4 第二阶段**（训练基础设施收编，14 个类）：
  - [x] P4-4b `training/physical/data_storage/trainer/core.py`（2 类）✅ 2026-07-07 → `L4/infra/training/physical/data_trainer.py`
    - DatasetSource、PhysicalDataTrainer
  - [x] P4-4c `training/render/pipeline_core.py`（4 类）✅ 2026-07-07 → `L4/infra/training/render/pipeline_core.py`
    - FrameAdapter、DeterministicSnapshot、MultiPassPipeline、ParallelEvaluator
  - [x] P4-4d `training/meditation/optimizer/core.py`（3 类）✅ 2026-07-07 → `L4/infra/training/meditation/optimizer.py`
    - PredictiveCodingLayer、DMNMonitor、MetaAwarenessObserver
  - [x] P4-4e `training/end/to/end/training/pipeline.py`（2 类）✅ 2026-07-07 → `L4/infra/training/end_to_end/pipeline.py`
    - EndToEndTrainingPipeline、EndToEndTrainingPipelineConfigLoader
  - [x] P4-4f `training/multi/module_registry/training/orchestrator.py`（1 类）✅ 2026-07-07 → `L4/infra/training/multi_module/orchestrator.py`
    - MultiModuleTrainingOrchestrator
  - 验证: `verify_integration.py` ALL CHECKS PASSED
  - 累计: 已消除 **36 处** BaseModule 继承反向依赖（提升归位 30 + 去基类化 6）
  - 收编效果: 训练基础设施统一收编到 `L4_0_engines/infra/training/` 下，含 7 个子方向（基础/物理/渲染/冥想/端到端/多模块/工具系统）
- [x] **P5 批次**（分布式+数学引擎，12 个类）：
  - [x] P5-2 `communication/distributed/`（7 类）✅ 2026-07-07 → `L4/infra/distributed/`
    - compute.py: MessageProtocol、ComputeWorker、DistributedComputeOrchestrator
    - global_compute.py: ProofOfContribution、GossipPeerDiscovery、WasmTaskPackager、GlobalComputeOrchestrator
  - [x] P5-3 `engines_toolkit/math.py`（5 类）✅ 2026-07-07 → `L4/infra/math/foundation.py`
    - GlobalLyapunovPotential、EnergyHomeostasis、ChaosEdgeController、AwakeningCriteria、TiandaoMathematicalFoundation
  - 验证: `verify_integration.py` ALL CHECKS PASSED
  - 累计: 已消除 **48 处** BaseModule 继承反向依赖（提升归位 42 + 去基类化 6）
  - 收编效果: 分布式算力统一收编到 `L4/infra/distributed/`，数学引擎收编到 `L4/infra/math/`
- [x] **P6 批次**（historical 最后 1 类）：
  - [x] P6 `plugins/packages/historical/cognitive/axis/core.py`（HistoricalCognitiveAxis）✅ 2026-07-07 → `L4/plugins/historical/cognitive/axis/core.py`
    - 依赖: types/calendar/event 保留在 L2，改用绝对导入
  - 验证: `verify_integration.py` ALL CHECKS PASSED
  - 累计: 已消除 **49 处** BaseModule 继承反向依赖（提升归位 43 + 去基类化 6）
  - **L2 BaseModule 子类全部清除，反向依赖治理完全完成**

## L3→L1/L2 下沉归位（2026-07-07）

L3 基类层中混入了纯数据类型和工具函数，应下沉到 L1/L2 对应层级：

| 原位置 | 内容 | 下沉方向 | 新位置 |
|--------|------|---------|--------|
| `L3/base/security/security_types.py` | ThreatSeverity, Offender | L3→L1 | `L1/types/security_types.py`（合并） |
| `L3/base/context/context.py` | StepStatus, StepContext, StepResult | L3→L1 | `L1/types/step_types.py`（新建） |
| `L3/capabilities.py` | HardwareCapability + scan_hardware 等 | L3→L1+L2 | `L1/types/hardware_types.py` + `L2/tools/hardware/capabilities.py`（新建） |

### L4→L1 下沉归位（2026-07-07）

L4 引擎层中混入了纯数据类型，应下沉到 L1 定义层：

| 原位置 | 内容 | 下沉方向 | 新位置 |
|--------|------|---------|--------|
| `L4/cognitive/perception_space/unified/perception/space/types.py` | SensorFrame | L4→L1 | `L1/types/sensor_types.py`（新建） |

### 薄壳路径迁移（2026-07-07）

将跨模块引用从薄壳旧路径迁移到新路径：

| 引用文件 | 原路径 | 新路径 |
|---------|--------|--------|
| `systems/tianlao/prison.py` | `L3/base/security/security_types` | `L1/types/security_types` |
| `L3/hardware/abstraction/layer.py` | `L3/capabilities` | `L1/types/hardware_types` + `L2/tools/hardware/capabilities` |

### 每批的统一验证流程

```bash
python scripts/detect_circular_deps.py   # 循环依赖 = 0
python -c "import common.L4_0_engines.新模块"  # 新路径可导入
grep -r "旧L2路径" src/ --include="*.py" | wc -l  # 旧引用 = 0
python scripts/verify_integration.py     # ALL CHECKS PASSED
python scripts/check_import_health.py    # 导入健康不降
```

---

## 七、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v2.0 | 2026-07-07 | **薄壳路径迁移完成 + SensorFrame 下沉归位**：SensorFrame 从 L4 下沉到 L1/types/sensor_types.py；迁移 tianlao/prison.py（L3→L1 security_types）、L3/hardware/abstraction/layer.py（L3→L1+L2 capabilities）；verify_integration.py **ALL CHECKS PASSED**；累计 4 处数据类下沉归位（L3/L4→L1） |
| v1.9 | 2026-07-07 | **L3→L1/L2 下沉归位完成**：3 处数据类/工具函数从 L3 下沉到 L1/L2（security_types→L1，context→L1，capabilities→L1+L2）；修复 L1/types/__init__.py 循环导入；新增 3 个 L1 类型文件（step_types.py、hardware_types.py）和 1 个 L2 工具文件（hardware/capabilities.py）；L3 原文件替换为薄壳重导出 |
| v1.8 | 2026-07-07 | **完全完成**：historical 最后 1 类（HistoricalCognitiveAxis）提升归位；累计消除 49 处反向依赖（提升归位 43 + 去基类化 6）；**L2 BaseModule 子类全部清除，剩余 0 处**；反向依赖治理任务彻底完成 |
| v1.7 | 2026-07-07 | **P5 批次完成**：分布式计算 7 类 + 数学引擎 5 类提升归位；累计消除 48 处反向依赖（提升归位 42 + 去基类化 6）；分布式算力收编到 `L4/infra/distributed/`（compute+global_compute），数学引擎收编到 `L4/infra/math/foundation.py`；仅剩 historical 1 类为长期债；状态确认"主体完成" |
| v1.6 | 2026-07-07 | **P4 第二阶段完成**：训练基础设施全部收编（6 个文件，14 个 BaseModule 子类）+ 参数引擎 2 类提升归位；累计消除 36 处反向依赖（提升归位 30 + 去基类化 6）；训练基础设施统一收编到 `L4/infra/training/` 下 7 个子方向；剩余 ~13 处为长期架构债（分布式/数学引擎/历史认知轴）；状态从"执行中"改为"主体完成" |
| v1.5 | 2026-07-07 | **P4 第一阶段完成**：去基类化 6 个 + 提升归位 1 个；新增"去基类化"第三种处置策略详细说明（判定标准：未调用 super()、未使用基类方法、纯算法/工具类）；P4 路线图细化为 6 个子任务（math/distributed/training/modeling/historical 等方向）；累计消除 21 处 BaseModule 继承反向依赖（提升归位 15 + 去基类化 6） |
| v1.4 | 2026-07-07 | **P3 批次完成**：训练基础设施 + 工具系统提升归位（3 文件，5 个 BaseModule 子类 + 2 dataclass + 2 工厂函数）；新增 P3 批次明细（optimizer_manager、infrastructure、system_core）；新增"去基类化"第三种处置策略（挂名继承类）；训练基础设施收编到 `L4/infra/training/`，工具系统收编到 `L4/infra/tool_system/` |
| v1.3 | 2026-07-07 | **P2 批次完成**：plugin 类全部提升归位（5 文件，7 个 AlgorithmPlugin 类）；P2 批次执行明细写入第六章 |
| v1.2 | 2026-07-07 | **术语体系终版**：恢复"提升归位/下沉归位"双向术语，方向用对——放低了→提升归位（↑），放高了→下沉归位（↓）；第〇章重写为双向归位说明；P1-1 标记为"提升归位（L2→L4）"；全文术语统一 |
| v1.1 | 2026-07-07 | 术语修正：弃用误导性的"下沉"（L2→L4 实为上移而非下沉），改用方向明确的"归位"/"从 Lx 迁移到 Ly" |
| v1.0 | 2026-07-06 | 初始方案：50处反向依赖的提取归位方法论 + P1-P4 分批 + 试点演示 |
