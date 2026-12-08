# 模块路径/名称映射架构分析与优化方案

## 1. 问题概述

系统在金字塔重构过程中，模块会不断下沉、上浮、重命名，但配置文件（wiring_rules.yaml、call_specs.yaml 等）中的路径和名称无法同步更新，导致大量"模块不存在"的激活失败。

**核心矛盾**：
- 配置层使用硬编码路径 → 代码重构时配置失效
- 手工维护 8 层映射文件 → 维护成本极高，遗漏不可避免
- 模块激活检查只看配置里写的路径 → 查不到实际存在的等效模块

---

## 2. 现有映射层审计（8层全盘点）

| # | 层级名称 | 所在文件 | 维护方式 | 覆盖范围 | 时效性 |
|---|---------|---------|---------|---------|--------|
| 1 | 代码实现层 | `src/common/Lx_y_zzz/...` | 代码本身 | 100% | 最新 |
| 2 | 稳定入口层 | `systems/tiandao/__init__.py` | 手工 | ~20个模块 | 部分过时 |
| 3 | 模块注册表 | `configs/model/module_registry/_index.yaml` | 手工 | ~50个模块 | 部分过时 |
| 4 | 模块集成表 | `configs/systems/integration/module_integration.yaml` | 手工 | ~30个模块 | 部分过时 |
| 5 | 别名映射 | `configs/common/registries/alias_registry.yaml` | 手工 | ~100个别名 | 部分过时 |
| 6 | 空壳衍射 | `configs/common/infra/shell_resolution.yaml` | 手工 | ~30个映射 | 严重不足 |
| 7 | 接线规则 | `configs/model/wiring/wiring_rules.yaml` | 硬编码路径 | 126个import_path | 大量过时 |
| 8 | 调用规范 | `configs/model/wiring/call_specs.yaml` | 模块名引用 | ~60个模块 | 部分名称不匹配 |

### 2.1 额外的辅助映射文件

| 文件 | 用途 | 状态 |
|------|------|------|
| `name_migration_map.json` | 旧路径→新路径迁移记录 | 静态快照，不参与运行时 |
| `second_recovery.json` | 二次恢复尝试 | 静态快照，不参与运行时 |
| `wiring_sinking.yaml` | 下沉声明 | 静态记录，不参与运行时 |
| `wiring_migration.yaml` | 迁移提示 | 文档性质，不参与运行时 |
| `ConfigIntegrator` | 运行时统一查询 | **已实现但未充分利用** |

### 2.2 断裂链分析

```
配置文件 (wiring_rules.yaml)
    │  写死 import_path + class_name
    ▼
BootstrapWiringAdapter._instantiate_component()
    │  调用 _ci.get_real_module(import_path)  ← 有尝试！
    │  调用 _ci.resolve_class(class_name)     ← 有尝试！
    ▼
ConfigIntegrator.get_real_module()
    │  查找顺序: module_id → alias → shell → class_name → 直接import
    │  问题: shell_resolution.yaml 里条目太少！
    ▼
返回 None → 激活失败
```

**根因**：ConfigIntegrator 有完整的查询机制，但 `shell_resolution.yaml` 没有把所有已下沉模块的映射录进去。

---

## 3. 典型"缺失"模块真相调查

| 配置中模块名 | 配置路径/预期位置 | 实际存在位置 | 实际类名 | 不匹配类型 |
|-------------|------------------|-------------|---------|-----------|
| reflection_engine | `L4_0_engines/reflection/` | `common/L3_0_base/models_cognitive/reflection_engine.py` | `ReflectionEngine` | 路径下沉(L4→L3) |
| reflection_signature | `L4_0_engines/reflection/` | `common/L3_0_base/models_cognitive/reflection_signature.py` | `ReflectionSignature` | 路径下沉(L4→L3) |
| spiking_rnn | `L3_0_base/models_snn/` | `common/L4_1_models/snn/architectures/spiking_rnn.py` | `SpikingRNN` | 路径上浮(L3→L4) |
| snn_encoder | `L4_0_engines/sensors/` | `common/L4_1_models/snn/brain/fluid/orchestrator.py` | `SNNEncoder` | 路径完全不同 |
| liquid_coordination_engine | `systems/tiandao/models/cognitive/` | `common/L4_1_models/liquid/variants/coordination.py` | `LiquidCoordinationEngine` | 路径+命名变化 |
| unified_vla_model | `L4_1_models/cognitive/vla/` | `common/L4_1_models/cognitive/vla/core.py` | `UnifiedVLAModel` | 文件名变化 |
| state_fingerprinter | (在 L4 引擎层) | `common/L4_1_models/cognitive/fingerprint.py` | `SelfStateFingerprinter` | 类名前缀差异 |
| recursive_consciousness_core | (在 L4 引擎层) | `common/L4_1_models/cognitive/cognition.py` | `RecursiveConsciousnessCore` | 路径变化 |
| env_sensor | `L4_0_engines/sensors/env_sensor.py` | `common/L4_0_engines/world/environment/sensor.py` | `EnvironmentSensor` | 路径+类名变化 |
| self_organizing | `L4_0_engines/cognitive/` | `common/L4_0_engines/evolution/self_evolving/self/evolving/pipeline.py` | `SelfOrganizingSystem` | 路径+类名变化 |

**结论**：10/10 个"缺失"模块都有实际代码！问题全部是映射断裂。

---

## 4. 架构设计：2层映射方案

### 4.1 设计原则

> **配置永远用稳定逻辑名，运行时自动发现真实位置。**

### 4.2 两层架构

```
┌─────────────────────────────────────────────────────┐
│  第1层: 稳定逻辑名层 (配置层)                        │
│  - 所有配置文件只用逻辑名 (如 reflection_engine)     │
│  - 永不写 import_path / class_name                  │
│  - 金字塔重构时这层完全不变                          │
└───────────────────────┬─────────────────────────────┘
                        │ 通过逻辑名查找
                        ▼
┌─────────────────────────────────────────────────────┐
│  第2层: 运行时自动发现层 (ConfigIntegrator 增强)     │
│  - 启动时扫描 src/common/** 所有 Python 文件         │
│  - 自动提取所有 BaseModule 子类                      │
│  - 建立索引: 逻辑名 ↔ 文件路径 ↔ 类名                │
│  - 金字塔重构时自动跟随，零人工维护                   │
└───────────────────────┬─────────────────────────────┘
                        │ 动态加载
                        ▼
                 实际模块代码
```

### 4.3 为什么不是 1 层？也不是 3 层？

- **1 层不够**：配置直接写路径 = 回到老路
- **2 层正好**：配置用稳定名 + 运行时自动发现 = 维护成本最低
- **3 层多余**：中间再加一层"逻辑名→别名"会增加复杂度，自动发现已经能处理别名问题

---

## 5. 优化执行步骤

### 阶段一：紧急修复（立即见效）

| 步骤 | 操作 | 预期效果 |
|------|------|---------|
| 5.1 | 修复 wiring_rules.yaml 中已知模块的 import_path/class_name | 10个"缺失"模块可激活 |
| 5.2 | 修复 call_specs.yaml 中的模块名不匹配 | 调用链打通 |
| 5.3 | 删除之前错误新建的冗余空壳文件 | 避免混淆 |

### 阶段二：架构升级（长期治本）

| 步骤 | 操作 | 预期效果 |
|------|------|---------|
| 5.4 | 增强 ConfigIntegrator：自动扫描 src/common 下所有 BaseModule 子类 | 自动发现新模块，零配置 |
| 5.5 | BootstrapWiringAdapter 改为先用逻辑名查询，再用路径兜底 | 配置写逻辑名也能工作 |
| 5.6 | shell_resolution.yaml 批量补全（从扫描结果自动生成） | 衍射层完整覆盖 |

### 阶段三：验证

| 步骤 | 操作 | 通过标准 |
|------|------|---------|
| 5.7 | 运行模块激活检查 | 激活率 ≥ 90% (41/46) |
| 5.8 | 运行现有测试 | 不引入回归 |

---

## 6. 详细修复清单

### 6.1 wiring_rules.yaml 修复

| 模块名 | 当前 import_path | 正确 import_path | 当前 class_name | 正确 class_name |
|--------|-----------------|------------------|----------------|----------------|
| reflection_engine | (待查) | `common.L3_0_base.models_cognitive.reflection_engine` | (待查) | `ReflectionEngine` |
| spiking_rnn | (待查) | `common.L4_1_models.snn.architectures.spiking_rnn` | (待查) | `SpikingRNN` |
| snn_encoder | (待查) | `common.L4_1_models.snn.brain.fluid.orchestrator` | (待查) | `SNNEncoder` |
| liquid_coordination | (待查) | `common.L4_1_models.liquid.variants.coordination` | (待查) | `LiquidCoordinationEngine` |
| unified_vla_model | (待查) | `common.L4_1_models.cognitive.vla.core` | (待查) | `UnifiedVLAModel` |
| state_fingerprinter | (待查) | `common.L4_1_models.cognitive.fingerprint` | (待查) | `SelfStateFingerprinter` |
| recursive_consciousness_core | (待查) | `common.L4_1_models.cognitive.cognition` | (待查) | `RecursiveConsciousnessCore` |
| env_sensor | `common.L4_0_engines.sensors.env_sensor` | `common.L4_0_engines.world.environment.sensor` | `EnvSensor` | `EnvironmentSensor` |
| self_organizing | `common.L4_0_engines.cognitive.self_organizing` | `common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline` | `SelfOrganizingSystem` | `SelfOrganizingSystem` |

### 6.2 call_specs.yaml 修复

| 模块名 | 当前名 | 正确名 |
|--------|--------|--------|
| (已修复) moe_router | `moe_router` | `cognitive_moe_router` |
| (已修复) feedback_learning | `feedback_learning` | `feedback_learning_system` |
| (已修复) self_state_fingerprinter | `self_state_fingerprinter` | `state_fingerprinter` |

### 6.3 待删除冗余文件

| 文件 | 创建原因 | 状态 |
|------|---------|------|
| `src/common/L4_0_engines/sensors/env_sensor.py <!-- 死路径治理核查 -->` | 误判为缺失，实际已有 EnvironmentSensor | 待删除 |
| `src\common\L3_0_base\models_cognitive\reflection_signature.py` | 误判为缺失，实际 L3 已有 | 待删除 |
| `src/common/L4_0_engines/cognitive/self_organizing.py` | 误判为缺失，实际 evolution 层已有 | 待删除 |

<!-- 历史路径 2026-08-17 死路径治理核查：src/common/L4_0_engines/sensors/env_sensor.py <!-- 死路径治理核查 --> 与 src/common/L4_0_engines/cognitive/self_organizing.py <!-- 死路径治理核查 --> 无对应实现（真实落点分别为 L4_0_engines/world/environment/sensor.py 与 L4_0_engines/evolution/self_evolving/self/evolving/pipeline.py） -->

---

## 7. 验证标准

- **激活成功率**：从当前 ~56.5% (26/46) 提升到 ≥ 90% (≥41/46)
- **"模块不存在"错误数**：从 ~10 个降至 ≤ 2 个
- **配置回归**：不破坏现有正常工作的模块
- **自动发现能力**：新增 BaseModule 子类后，无需修改配置即可被发现

---

## 8. 重复逻辑/重复概念/概念变体：项目最大的问题

### 8.1 统计数据

对 `src/common` 下 10 个核心概念类别的全量扫描结果：

| 概念类别 | 总匹配 | 重复逻辑(同名跨文件) | 重复概念(不同名同功能) | 概念变体(同概念变体) |
|---------|--------|---------------------|---------------------|-------------------|
| Attention | 89 | 6组 | 7组 | 5组 |
| Encoder | 82 | 7组 | 7组 | 5组 |
| Engine | 50 | 1组 | 8组 | 3组 |
| System | 50 | 2组 | 6组 | 3组 |
| Learning | 31 | 1组 | 7组 | 3组 |
| Sensor | 36 | 3组 | 7组 | 2组 |
| Cognitive | 30 | 2组 | 6组 | 3组 |
| Spiking/SNN | 26 | 0组 | 5组 | 4组 |
| Reflection | 13 | 2组 | 2组 | 2组 |
| Processor | 17 | 0组 | 4组 | 0组 |
| **合计** | **424** | **24组** | **59组** | **30组** |

**这三种情况合计 113 组，确实是项目中最多的问题类型。**

### 8.2 三种情况的定义与典型例子

#### 情况1：重复逻辑（同名类跨文件重复定义）

同一个类名在多个文件中出现，代码相同或高度相似。

**最严重的案例**：
- `VisionEncoder` — 3个文件重复定义
- `ImprovedReflectionEngine` — 3个文件重复定义
- `LearningEpisode` — 3个文件重复定义

**危害**：import 时不确定加载哪个版本，行为不可预测。

#### 情况2：重复概念（不同类名做同一件事）

名字不同但功能高度重叠，是"同一个东西的多种命名"。

**典型例子**：
- 视觉编码：`VisionEncoder` / `VisualEncoder` / `VisionFeatureEncoder` / `ConvEncoder`
- 认知系统：`LightweightCognitiveSystem` / `EmergentCognitiveSystem` / `CognitiveExecutionSystem` / `IntegratedCognitiveSystem`（7个变体！）
- 注意力基类：`BaseAttention` / `BaseSparseAttention` / `BaseCognitiveAttention` / `UnifiedAttention` / `ModularAttention`（5个！）

**危害**：配置用一个名字，实际代码是另一个名字，导致"模块不存在"。

#### 情况3：概念逻辑变体（同概念的不同变体）

同一概念族的演化变体，功能有差异但核心逻辑相似。

**典型例子**：
- 四头注意力系列：`FourHeadAttention` → `EnhancedFourHeadAttention` → `FinalOptimizedFourHeadAttention` → `OptimizedFourHeadAttention` → `SlidingWindowFourHeadAttention`（5代演化）
- SNN后端系列：`NumPySNN` / `NumbaAcceleratedSNN` / `NPUSNNWrapper` / `LifecycleAwareSNN`（4种后端）
- JEPA编码器系列：`BaseJEPAEncoder` / `JEPAEncoder` / `LightweightJEPAEncoder` / `MultiModalJEPAEncoder` / `PerceptionJEPAEncoder`（5个变体）

**危害**：配置写 `FourHeadAttention`，但实际想用的是优化版 `OptimizedFourHeadAttention`，导致用了过时的版本。

### 8.3 为什么会大量出现这三种情况？

```
金字塔重构周期
    │
    ├─ 第1次重构：从 systems/tiandao/ 下沉到 common/L4_0_engines/
    │   └─ 旧代码没删 → 重复逻辑
    │
    ├─ 第2次重构：从 L4_0_engines/ 下沉到 common/L3_0_base/
    │   └─ 新版本改了名 → 重复概念
    │
    ├─ 第3次重构：从 L3_0_base/ 上浮到 common/L4_1_models/
    │   └─ 演化出新变体 → 概念变体
    │
    └─ 每次"下沉→上浮"循环都会新增一层重复
```

**根因**：金字塔重构时只搬代码不删旧代码，每次重构都在累积债务。

### 8.4 解决方案：三层治理

#### 层1：自动扫描时的冲突检测（在 ConfigIntegrator 中）

扫描时如果发现同名类出现在多个文件中，自动标记为"冲突"，并按优先级选出一个"权威版本"：

```
优先级规则：
  L5_0_core > L4_1_models > L4_0_engines > L3_0_base > L2_0_tools > L1_0_definitions
  （高层优先，因为高层是最新重构的目标位置）
```

#### 层2：概念等价注册表（concept_equivalence.yaml）

用配置文件声明"这些不同名字的类是同一个概念"：

```yaml
# 概念等价注册表
equivalences:
  vision_encoder:
    canonical: VisionEncoder          # 权威类名
    aliases:                          # 等价别名
      - VisualEncoder
      - VisionFeatureEncoder
      - ConvEncoder
    preferred_path: common.L4_1_models.sensory.vision_encoder

  cognitive_system:
    canonical: IntegratedCognitiveSystem
    aliases:
      - LightweightCognitiveSystem
      - EmergentCognitiveSystem
      - CognitiveExecutionSystem
    preferred_path: common.L3_0_base.cognitive.core
```

#### 层3：变体族谱注册表（concept_variants.yaml）

用配置文件声明"这些变体属于同一个族"，并标记默认使用哪个变体：

```yaml
# 变体族谱注册表
variant_families:
  four_head_attention:
    default: OptimizedFourHeadAttention    # 默认使用的变体
    variants:
      FourHeadAttention: { generation: 1, status: deprecated }
      EnhancedFourHeadAttention: { generation: 2, status: legacy }
      OptimizedFourHeadAttention: { generation: 3, status: active }
      FinalOptimizedFourHeadAttention: { generation: 4, status: active }
      SlidingWindowFourHeadAttention: { generation: 3, status: experimental }

  snn_backend:
    default: NumbaAcceleratedSNN
    variants:
      NumPySNN: { backend: numpy, status: legacy }
      NumbaAcceleratedSNN: { backend: numba, status: active }
      NPUSNNWrapper: { backend: npu, status: active }
      LifecycleAwareSNN: { backend: numpy, status: experimental }
```

### 8.5 运行时查询流程（增强后的 ConfigIntegrator）

```
配置中使用逻辑名 "four_head_attention"
    │
    ▼
ConfigIntegrator.resolve("four_head_attention")
    │
    ├─ 1. 查 concept_equivalence.yaml → 找到等价族
    │     canonical = "OptimizedFourHeadAttention"
    │
    ├─ 2. 查 concept_variants.yaml → 找到变体族
    │     default = "OptimizedFourHeadAttention"
    │     如果配置指定了 variant=experimental，则用 "SlidingWindowFourHeadAttention"
    │
    ├─ 3. 查自动扫描索引 → 找到类的真实路径
    │     OptimizedFourHeadAttention @ common.L4_1_models.transformer.four.head.compat
    │
    ├─ 4. 冲突检测 → 如果同名类出现在多个文件
    │     按优先级选出 L4_1_models 的版本（高层优先）
    │
    └─ 5. 返回: python_path + class_name
```

### 8.6 治理优先级

| 优先级 | 治理对象 | 操作 | 预期效果 |
|--------|---------|------|---------|
| P0 | 24组重复逻辑 | 标记权威版本，其余标记为 deprecated | 消除 import 歧义 |
| P1 | Attention 的26个变体 | 建立变体族谱，标记 deprecated | 减少89个匹配到~10个活跃 |
| P1 | Encoder 的21个变体 | 建立等价映射 | 减少82个匹配到~15个活跃 |
| P2 | System 的7个认知系统变体 | 确定权威版本 | 消除"哪个认知系统"的歧义 |
| P3 | 其余重复 | 逐步清理 | 降低整体复杂度 |

---

## 9. 相关文件

- `docs/design/case_module_completeness.md` - 前序专项文档（模块完整性）
- `configs/model/wiring/wiring_rules.yaml` - 接线规则（主要修复目标）
- `configs/model/wiring/call_specs.yaml` - 调用规范（名称修复）
- `src/common/L1_0_definitions/config/integrator.py` - ConfigIntegrator（增强目标）
- `src/common/L2_0_tools/connectors/bootstrap_adapter.py` - Bootstrap 适配器
- `configs/common/registries/concept_equivalence.yaml` - 概念等价注册表（待创建）
- `configs/common/registries/concept_variants.yaml` - 变体族谱注册表（待创建）
