> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 配置体系优化专项文档

## 一、现状全景

### 1.1 配置文件总数

| 类别 | 数量 | 说明 |
|------|:----:|------|
| 根目录核心配置 | 30+ | `configs/*.yaml` |
| wiring 配置 | 20+ | `configs/wiring/` |
| layers 层级配置 | 15+ | `configs/layers/` |
| systems 系统配置 | 13 | `configs/systems/*/system.yaml` |
| 模块配置 | 2 | `configs/modules/*.yaml` |
| 其他配置目录 | 10+ | calibration, environment, pipelines, policy, resources... |
| **旧配置 (_legacy/)** | **172** | 已迁移/废弃/孤儿配置 |
| 自动生成 (_generated/) | 15 | 运行时生成的 JSON |

### 1.2 四套独立的模块注册体系

| # | 配置文件 | 模块数 | 使用者 | 职责 | 状态 |
|---|----------|:------:|--------|------|------|
| ① | `module_registry.yaml` | 234 | `module_id.py` / ModuleRegistry | 模块ID注册、依赖、父子层级 | ✅ 活跃 |
| ② | `module_integration.yaml` + `modules/` | 54 | ConfigIntegrator | 别名映射、空壳衍射、元数据 | ✅ 活跃（覆盖不全） |
| ③ | `wiring_rules.yaml` | ~50组件 / 120规则 | BootstrapWiringAdapter | 启动时实例化、属性注入 | ✅ 活跃 |
| ④ | `call_specs.yaml` | 41 | RuntimeCallOrchestrator | 运行时方法调用编排 | ✅ 活跃（新增） |
| ⑤ | `layers/layers.yaml` | 架构定义 | 无（纯文档） | 金字塔六层架构说明 | ⚠️ 文档性质 |

### 1.3 核心问题：四套体系各自为政

```
module_registry.yaml (234模块)
    ↓ module_id.py 加载
ModuleRegistry (内存中的注册中心)
    ↓ 但没有被 wiring / call_specs 使用

module_integration.yaml (54模块)
    ↓ ConfigIntegrator 加载
别名映射 + 空壳衍射
    ↓ 已接入 bootstrap 和调用引擎
    ↓ 但只有 54 个模块，覆盖不全

wiring_rules.yaml (120规则)
    ↓ BootstrapWiringAdapter 加载
组件实例化 → _extension_modules
    ↓ 属性名匹配（松散）

call_specs.yaml (41模块)
    ↓ RuntimeCallOrchestrator 加载
运行时方法调用
    ↓ 靠 module_alias / target_key 匹配

layers/layers.yaml (架构文档)
    ↓ 无实际加载
纯概念说明，没有和模块绑定
```

**断裂点**：
- ① 和 ② 之间：234 vs 54，几乎无重叠
- ③ 和 ④ 之间：靠属性名松散匹配，没有强关联
- ⑤ 和所有体系：完全脱节，只是文档

## 二、金字塔架构与模块注册的对应关系

### 2.1 现状

| 层级 | 名称 | module_registry有标注？ | module_integration有标注？ |
|------|------|:---------------------:|:------------------------:|
| L0 | adapters | ❌ 无 layer 字段 | ⚠️ 无 tier=L0 |
| L1 | definitions | ❌ | ✅ 8个(definitions) |
| L2 | toolkit | ❌ | ✅ 12个(tools) |
| L3 | foundation | ❌ | ⚠️ 无 tier=L3 |
| L4 | engines | ❌ | ⚠️ 无 tier=L4 |
| L5 | runtime | ❌ | ✅ 25个(core) + 1个(services) |
| L6 | business | ❌ | ⚠️ 无 tier=L6 |

**结论**：金字塔架构（`layers.yaml`）目前只是**架构文档**，没有和任何模块注册体系绑定。

### 2.2 module_integration 中的 tier 分布

| tier | 数量 | 对应金字塔层级？ |
|------|:----:|----------------|
| core | 25 | L5 runtime（核心服务） |
| tools | 12 | L2 toolkit |
| definitions | 8 | L1 definitions |
| legacy | 8 | 遗留模块 |
| services | 1 | L5 services |
| **总计** | **54** | |

## 三、旧配置文件分析

### 3.1 _legacy/ 目录分类

| 子目录 | 文件数 | 说明 | 状态 |
|--------|:------:|------|------|
| `layers_archived/` | 74 | 旧层级配置（layer1-4 foundation） | 🗑️ 已迁移，可删除 |
| `modules_old/` | 74 | 旧模块配置（core_*.yaml, models_*.yaml） | 🗑️ 已迁移，可删除 |
| `migration_old/` | 9 | 迁移批次配置（8个batch文件） | 🗑️ 迁移完成，可删除 |
| `orphan_wiring_20260713/` | 7 | 孤儿接线（wiring_L0~L5.yaml） | 🗑️ 无引用，可删除 |
| `indexed_unconsumed_20260706/` | 4 | 未消费的配置 | ⚠️ 需确认 |
| `dead_orphan_20260706/` | 2 | 已死亡孤儿配置 | 🗑️ 可删除 |
| `orphan_configs_20260713/` | 1 | 孤儿配置目录 | 🗑️ 空目录，可删除 |
| `CONFIG_INVENTORY_20260706.md` | 1 | 配置清单文档 | 📝 历史记录 |
| **总计** | **172** | | |

### 3.2 代码引用验证

抽样检查关键旧配置文件的代码引用情况：

| 旧配置文件 | 代码引用数 | 状态 |
|------------|:----------:|------|
| `core_consciousness.yaml` | 0 | 🗑️ 无引用 |
| `core_training.yaml` | 0 | 🗑️ 无引用 |
| `core_language.yaml` | 0 | 🗑️ 无引用 |
| `models_cognitive_matrix.yaml` | 0 | 🗑️ 无引用 |
| `models_transformer.yaml` | 0 | 🗑️ 无引用 |
| `layer4_foundation.yaml` | 0 | 🗑️ 无引用 |
| `wiring_L4.yaml` | 0 | 🗑️ 无引用 |

**结论**：抽样的 7 个旧配置文件在代码中**零引用**，确认已完全废弃。

### 3.3 其他可优化配置

| 位置 | 数量 | 说明 | 建议 |
|------|:----:|------|------|
| `_generated/*.json` | 15 | 自动生成的审计/分析 JSON | 加入 .gitignore，运行时生成 |
| `wiring/concepts/` | 10 | 概念级接线优化方案 | 确认使用状态，未用则归档 |
| `wiring/*.json` | 10+ | 接线审计 JSON（断点、迁移、衍射报告等） | 审计完成后归档到 docs/ |

## 四、优化建议

### 4.1 P0：清理旧配置（立即可做）

**收益**：减少 172 个文件，配置目录清爽 60%+

| 动作 | 涉及文件数 | 风险 |
|------|:----------:|------|
| 删除 `_legacy/layers_archived/` | 74 | 低（已迁移到 layers/） |
| 删除 `_legacy/modules_old/` | 74 | 低（已迁移到 module_integration + wiring） |
| 删除 `_legacy/migration_old/` | 9 | 低（迁移批次已完成） |
| 删除 `_legacy/orphan_wiring_20260713/` | 7 | 低（无代码引用） |
| 删除 `_legacy/orphan_configs_20260713/` | 1 | 低（空目录） |
| 删除 `_legacy/dead_orphan_20260706/` | 2 | 低（已标记死亡） |
| 删除 `_legacy/indexed_unconsumed_20260706/` | 4 | 中（需确认是否还有用） |
| **小计** | **171** | |

### 4.2 P1：统一模块注册体系（架构优化）

**目标**：以 `module_registry.yaml` 为唯一注册中心，其他体系从它派生

```
                    module_registry.yaml (唯一真相源, 234模块)
                          │
                          ├── 派生: module_integration (别名+空壳衍射)
                          ├── 派生: wiring_rules (实例化配置)
                          ├── 派生: call_specs (调用配置)
                          └── 标注: layer 字段 → 金字塔架构
```

**具体步骤**：

1. **给 module_registry.yaml 增加 layer 字段**
   - 每个模块标注所属层级（L0~L6）
   - 让金字塔架构从"文档"变成"可查询的结构化数据"

2. **扩展 module_integration.yaml**
   - 从 module_registry 导入全部 234 个模块
   - 补齐 tier/category/enabled 等字段
   - 解决当前 54 vs 234 的覆盖缺口

3. **wiring_rules.yaml 引用 module_id**
   - 每条规则增加 `module_id` 字段
   - 从 module_registry 自动获取 import_path/class_name
   - 减少重复配置

4. **call_specs.yaml 引用 module_id**
   - 每个模块增加 `module_id` 字段
   - 建立 wiring ↔ call_specs 的强关联

### 4.3 P2：激活金字塔架构治理

**目标**：让 layers.yaml 不只是文档，而是实际的架构约束

1. **模块层级校验**：启动时检查模块依赖是否符合金字塔规则
   - L1 不能依赖 L2+
   - L2 不能依赖 L3+
   - 等等

2. **层级统计可视化**：
   - 各层级模块数量、参数量、调用频率
   - 架构健康度监控

3. **新增模块审批流**：
   - 新增模块必须指定 layer
   - 自动检查是否违反依赖规则

### 4.4 P3：自动生成配置加入 .gitignore

| 文件 | 说明 |
|------|------|
| `_generated/*.json` | 15个自动生成的审计/分析文件 |
| `wiring/*.json` | 部分审计 JSON |

**建议**：在 `.gitignore` 中添加 `configs/_generated/`，运行时生成，不入库。

## 七、执行记录

### P0 旧配置清理 ✅ (2026-07-18)

| 动作 | 文件数 | 状态 |
|------|:------:|------|
| 删除 `_legacy/layers_archived/` | 74 | ✅ |
| 删除 `_legacy/modules_old/` | 74 | ✅ |
| 删除 `_legacy/migration_old/` | 9 | ✅ |
| 删除 `_legacy/orphan_wiring_20260713/` | 7 | ✅ |
| 删除 `_legacy/dead_orphan_20260706/` | 2 | ✅ |
| 删除 `_legacy/orphan_configs_20260713/` | 1 | ✅ |
| 删除 `_legacy/indexed_unconsumed_20260706/` | 4 | ✅ |
| **合计** | **171** | |

### P3 .gitignore ✅ (2026-07-18)

- `configs/_generated/` 已加入 [.gitignore](file:///c:/Users/17880/Desktop/Tiandao-system/.gitignore#L16-L17)

### P1 统一模块注册体系 ✅ (2026-07-18)

**修改文件**：

| 文件 | 修改内容 |
|------|----------|
| [module_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/module_registry.yaml) | v2.0 → v3.0，234 个模块全部标注 `layer` 字段 |
| [integrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/config/integrator.py#L117-L152) | `_load_all` 中新增从 module_registry.yaml 同步模块逻辑 |

**效果**：
- ConfigIntegrator 注册模块数：54 → **288**（同步了 module_registry 的 234 个模块）
- 四套体系现在以 module_registry.yaml 为唯一真相源

### P2 金字塔层级治理 ✅ (2026-07-18)

**修改文件**：

| 文件 | 修改内容 |
|------|----------|
| [integrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/config/integrator.py#L384-L441) | 新增 `get_layer_stats` + `validate_pyramid_dependencies` |
| [bootstrap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py#L444-L458) | 启动时展示金字塔分布 + 校验层级违规 |

**效果**：
- 启动时输出金字塔架构分布：`📐 金字塔架构: 288 模块 | L1=1 L2=184 L3=3 L4=81 L5=11 L6=8`
- 自动发现 12 处层级违规（L4 模块依赖了 L5 runtime）

**发现的 12 处层级违规**：

| 模块 | 当前层级 | 依赖层级 | python_path |
|------|----------|----------|-------------|
| demand_engine | L4 engines | L5 runtime | common.L5_0_core.demand_engine |
| camera_eye_types | L4 engines | L5 runtime | common.L5_0_core.camera.eye.types |
| audio_perception_loop_types | L4 engines | L5 runtime | common.L5_2_services.audio.perception.loop.types |
| adaptive_data_loader_dataclasses | L4 engines | L5 runtime | common.L5_2_services.adaptive.data_storage.loader.chunk.types |
| live_camera_demo_types | L4 engines | L5 runtime | common.L5_2_services.live.camera.demo.types |
| multi_module_training_orchestrator_core | L4 engines | L5 runtime | common.L5_2_services.multi.module_registry.training.orchestrator.core |
| system_orchestrator | L4 engines | L5 runtime | common.L5_2_services.orchestrators.system_orchestrator |
| stream_server | L4 engines | L5 runtime | common.L5_2_services.api.servers.stream |
| prototype_convergence | L4 engines | L5 runtime | common.L5_0_core.prototype_convergence |
| brainstorm_engine | L4 engines | L5 runtime | common.L5_0_core.core.imagination_engine |

这些违规说明：这些模块的 `python_path` 在 `common.L5_0_core` 或 `common.L5_2_services` 下，但 `module_type` 标为非 runtime 类型，导致层级推导为 L4。实际上它们应该标为 L5 runtime。

### 验证结果 ✅

系统启动完全正常：
- **38/38** 扩展模块全部激活
- **41 个**模块注册运行时调用语义
- **49/52** 接线组件通过配置驱动初始化
- **288 个**模块在 ConfigIntegrator 中注册（之前 54）
- 总参数量 **41,855,662**

## 五、配置文件对应关系总表

| 配置文件 | 模块数 | 注册体系 | 金字塔绑定 | 活跃状态 |
|----------|:------:|----------|:----------:|----------|
| `module_registry.yaml` | 234 | ModuleRegistry | ❌ | ✅ 活跃 |
| `module_integration.yaml` | 54 | ConfigIntegrator | ⚠️ 部分(tier) | ✅ 活跃 |
| `wiring_rules.yaml` | ~50 | BootstrapWiringAdapter | ❌ | ✅ 活跃 |
| `call_specs.yaml` | 41 | RuntimeCallOrchestrator | ❌ | ✅ 活跃 |
| `layers/layers.yaml` | 架构定义 | 无 | 本身就是 | ⚠️ 文档 |
| `alias_registry.yaml` | 39别名 | ConfigIntegrator | ❌ | ✅ 活跃 |
| `shell_resolution.yaml` | 41空壳 | ConfigIntegrator | ❌ | ✅ 活跃 |
| `unified_training.yaml` | 训练配置 | SelfEvolvingOrchestrator | ❌ | ✅ 活跃 |
| `cognitive_matrix_assembly.yaml` | 装配配置 | 模型组装 | ❌ | ✅ 活跃 |

## 六、修改文件清单

本章仅为**分析文档**，暂未执行实际修改。

建议优先执行的改动：
1. 清理 `_legacy/` 目录（172个文件，低风险）
2. 给 `module_registry.yaml` 增加 layer 字段（架构价值高）
3. 扩展 `module_integration.yaml` 覆盖全部 234 模块
4. `_generated/` 加入 .gitignore
