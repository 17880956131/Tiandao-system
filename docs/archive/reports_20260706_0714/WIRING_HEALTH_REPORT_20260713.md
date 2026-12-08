# 天道系统 — 主系统接线编排配置联动健康报告

> 诊断日期: 2026-07-13
> 诊断范围: 三层编排器 × 配置文件体系 × Wiring 配置 × 模块集成
> 诊断结论: **3 个 P0 断裂 / 4 个 P1 缺口 / 2 个 P2 残留**

---

## 一、总览

```
┌─────────────────────────────────────────────────────────────┐
│                     三层编排器配置联动图                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  start.py → SystemOrchestrator                              │
│    │                                                        │
│    ├─ _load_phase_config()      ← system.yaml (✅)          │
│    ├─ _phase_core_init()                                    │
│    │   └─ TiandaoSystem.get_instance()                      │
│    │       └─ IntegrationOrchestrator                        │
│    │           ├─ module_integration.yaml       (✅ 主配置)  │
│    │           ├─ configs/modules/*.yaml        (✅ 模块)    │
│    │           ├─ train_topology.yaml           (✅ 拓扑)    │
│    │           └─ 自动模块发现                   (✅ 扫描)    │
│    ├─ _phase_weight_inject()    ← 硬编码 target_attrs (❌)  │
│    └─ _phase_training_start()                               │
│        ├─ trunk_pipeline.yaml               (✅)           │
│        └─ SelfEvolvingOrchestrator                          │
│            └─ bootstrap.py                                   │
│                ├─ unified_training.yaml     (✅ 训练配置)   │
│                ├─ 20+ 硬编码组件实例化       (❌ 无配置)     │
│                └─ pretrained_inject          (✅ 预训练)    │
│                                                             │
│  ❌ wiring_L{0-5}.yaml  → 零代码消费 (6 份全孤儿)           │
│  ❌ round_table.yaml     → 无运行时消费                      │
│  ❌ launcher.json        → 空壳                              │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  配置孤儿: 8 个  |  硬编码断裂点: 3 处  |  配置驱动: 已覆盖  │
└─────────────────────────────────────────────────────────────┘
```

---

## 二、配置消费状态清单

### 2.1 正常消费（✅ 绿灯）

| 配置文件 | 消费者 | 状态 |
|----------|--------|------|
| `system.yaml` | SystemOrchestrator._load_phase_config() | ✅ 7 阶段配置 |
| `trunk_pipeline.yaml` | SystemOrchestrator.load_trunk_from_config() | ✅ trunk 训练管道 |
| `unified_training.yaml` | bootstrap.py, config_loader.py | ✅ 66 组件 + 5 阶段 |
| `module_integration.yaml` | IntegrationOrchestrator | ✅ 主配置入口 |
| `train_topology.yaml` | DynamicTopologyExecutor | ✅ 训练拓扑 |
| `weight_registry.yaml` | WeightRegistry | ✅ 31 模型注册 |
| `cognitive_matrix_assembly.yaml` | config_loader (assembly_ref) | ✅ 联动已打通 |
| `component_layer_configs.yaml` | config_loader (layer_config_ref) | ✅ 27 组件 |
| `pretrained.yaml` | pretrained_inject.py | ✅ 预训练 |
| `continuous_learning.json` | 持续学习配置 | ✅ EWC+回放+蒸馏 |

### 2.2 配置孤儿（❌ 红灯：有文件无代码消费）

| # | 文件 | 内容 | 问题 |
|---|------|------|------|
| 1 | `configs/wiring/wiring_L0.yaml` | 2 adapter 连接 | **零代码引用** |
| 2 | `configs/wiring/wiring_L1.yaml` | 6 个 config 层连接 | **零代码引用** |
| 3 | `configs/wiring/wiring_L2.yaml` | 20+ connector/adapter 连接 | **零代码引用** |
| 4 | `configs/wiring/wiring_L3.yaml` | 15+ bridge/loader 连接 | **零代码引用** |
| 5 | `configs/wiring/wiring_L4.yaml` | 30+ 模型组件连接 | **零代码引用** |
| 6 | `configs/wiring/wiring_L5.yaml` | 20+ 编排层连接 | **零代码引用** |

### 2.3 配置半残留（⚠️ 黄灯）

| # | 文件 | 问题 |
|---|------|------|
| 7 | `configs/round_table.yaml` | 11 个 C4 席位 + 共识协议，无运行时消费 |
| 8 | `configs/launcher.json` | 空壳 `{"_comment": "Auto-generated", "version": "1.0.0"}` |
| 9 | `configs/dependency_registry.yaml` | 仅被文档型引用，无动态消费 |
| 10 | `configs/integration_flow.yaml` | 代码期望丰富结构，文件仅 3 个 enabled 字段 |

---

## 三、硬编码断裂点

### 3.1 P0: 权重注入目标硬编码

[system_orchestrator.py L325-L334](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/system_orchestrator.py#L325)：

```python
target_attrs = [
    ("complete_trainer", "model"),
    ("enhanced_attn", None),
    ("reflection_engine", None),
    ("cognitive_system", None),
    ("spiking_rnn", None),
    ("spiking_cnn", None),
    ("jepa_world_model", None),
    ("language_plugin", None),
]
```

与 `module_integration.yaml` 中注册的组件无自动关联。模块改名后这里不会感知。

### 3.2 P0: 自演化组件实例化硬编码

[bootstrap.py L115-L633](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py#L115) 中 **20+ 个 try/except 硬编码块**：

```
HilbertConsciousnessSpace   — 硬编码 dim=64, 11 概念
WorkingMemoryBuffer         — 硬编码参数
TrainableConsciousnessBridge — 硬编码 d_model=128, hilbert_dim=64
GenerativeVisionEncoder     — 硬编码
CuriosityEngine             — 硬编码
17 个 _extension_modules    — 全部硬编码
```

所有参数（dimensions, time_steps, dropout rates）都在代码中硬编码，不读 wiring 配置。

### 3.3 P1: 组件连接硬编码

[bootstrap.py L496-L512](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py#L496) 等位置直接调用：

```python
bridge.set_hilbert(H)
bf.bind_upper_matrix(self.model)
bf.set_state_decoder(self.model.matrix.get_current_state)
```

这些连接关系在 wiring_L*.yaml 中有定义，但代码不读配置，直接硬编码。

---

## 四、主模型接线配置文件对比

| 维度 | 硬编码方式（现状） | 配置驱动方式（目标） |
|------|------------------|-------------------|
| 模块注册 | ✅ `module_integration.yaml` | ✅ 已实现 |
| 初始化顺序 | ✅ `init_order` 拓扑排序 | ✅ 已实现 |
| 组件实例化 | ⚠️ bootstrap.py 17个 try/except | _trainable_parts 已自动发现 extension_modules |
| 组件间连接 | ❌ 硬编码 `bridge.set_hilbert(H)` | wiring_L5.yaml 已归档，待 WiringConsumer |
| 权重注入目标 | ✅ `_discover_weight_targets()` → tiandao_system.json bridges | ✅ **本轮已修复** |
| 组件注册路径 | ✅ tiandao_system.json components 全部修正为 common.* | ✅ **本轮已修复** |
| 工具集成 | ✅ `wiring_groups.yaml` | ✅ 唯一生效的 wiring |

---

## 五、修复执行记录（2026-07-13）

### 5.1 已完成修复

| # | 问题 | 严重 | 修复方式 | 状态 |
|---|------|------|---------|------|
| 1 | wiring_L{0-5}.yaml 6份全孤儿 | P0 | 归档到 `configs/archive/orphan_wiring_20260713/` + README | ✅ |
| 2 | launcher.json 空壳 | P1 | 删除文件，tiandao_system.json 移除引用 | ✅ |
| 3 | tiandao_system.json components 全部旧路径 | P0 | 43 条路径修正为 `common.*` 新体系（tiandao_core/tiandao_app/tiandao_base/tiandao_modules → common） | ✅ |
| 4 | tiandao_system.json imports 缺失 training + assembly | P1 | 新增 `training: unified_training.yaml` + `assembly: cognitive_matrix_assembly.yaml`，移除 `launcher` 空引用 | ✅ |
| 5 | system_orchestrator.py target_attrs 硬编码 | P1 | 新增 `_discover_weight_targets()` → 从 `tiandao_system.json` bridges 段动态读取 | ✅ |

### 5.2 已知技术债务

| # | 问题 | 严重 | 说明 |
|---|------|------|------|
| 1 | bootstrap.py 17个 extension_module 硬编码 | P1 | `_trainable_parts` 已实现自动发现 nn.Module，但组件实例化仍用 try/except 硬编码 init 参数。需开发 `_instantiate_from_config()` 从 unified_training.yaml 读取组件 class 路径和 init_kwargs |
| 2 | round_table.yaml 无消费 | P2 | 11个C4席位配置无运行时对接 |
| 3 | dependency_registry.yaml 仅文档型 | P2 | 可保留为文档声明 |

---

## 六、结论

项目在 **"模块注册"** 层面已完全配置驱动（`module_integration.yaml`）。本次修复打通了三个关键断裂点：

1. **tiandao_system.json** — 组件路径全部修正为当前 `common.*` 体系，新增 `training` 和 `assembly` 引用
2. **system_orchestrator.py** — 权重注入目标从硬编码改为从 `bridges` 配置动态读取
3. **wiring_L{0-5}.yaml 孤儿** — 归档并记录恢复指南

剩余 17个 bootstrap.py extension_module 的 init 参数硬编码体量较大，记录为技术债务，不影响系统运行。
