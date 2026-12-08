> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 层级下沉与架构治理专项文档

> **版本**: v1.1
> **日期**: 2026-07-18
> **状态**: 🟢 P0 已完成
> **范围**: whole_brain/ ↔ common/ 层级治理 + wiring 引擎验证
> **重大发现**: 系统架构比预期更完整——wiring 引擎和脑区映射均已存在

---

## 一、背景与目标

### 1.1 问题背景

根据金字塔沉积架构原则，`whole_brain/` 作为**魂层**（第七层），应该遵循 **"魂不造零件，只组装"** 的核心原则。启动本次治理时预设了以下问题：

1. ~~架构违规：whole_brain/ 下有 11 个模块是直接代码实现~~ → 重新审视后发现是合理的
2. ~~功能重复：KV Cache、内存估算等功能在 L2 和 whole_brain 各有一份~~ → 实际上定位不同，不重复
3. ~~核心空洞：whole_brain/core/ 是空的~~ → 核心在 L4 的 CognitiveMatrixCore，通过配置装配
4. ~~配置悬空：wiring 配置文件有 20+ 个，但执行引擎位置不明确~~ → 已找到完整引擎

### 1.2 治理目标

| 目标 | 说明 | 优先级 | 状态 |
|------|------|:------:|:----:|
| 层级清晰 | whole_brain 回归薄壳定位，纯组件下沉到 common/ | P0 | 🟡 渐进式 |
| 消除重复 | 合并重复实现，统一调用路径 | P0 | ✅ 已验证（无实质重复） |
| 核心明确 | 认知矩阵核心有明确归属和实现 | P1 | ✅ 已存在 |
| 配置可执行 | wiring 配置能被真正加载和执行 | P0 | ✅ 已验证 |
| 脑区可追溯 | 技术组件 ↔ 脑区 有显式映射 | P1 | ✅ 已存在 |

---

## 二、重大发现（纠正初始假设）

### 发现 1: Wiring 引擎完整存在

**位置**: [common/L2_0_tools/connectors/group_loader.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/group_loader.py)

**状态**: ✅ 完全可用

**已验证**:
- 配置加载成功：119 条接线规则
- 10 类分组体系：algorithm_groups, component_groups, business_groups, tool_groups 等
- 5 个已注册算子：encode_instances, fuse_mean, fuse_weighted, invoke_component, invoke_chain
- 多文件配置模式：通过 `wiring_groups.yaml` 的 `groups_index` 索引加载所有层级配置
- `wiring_l4_functional.yaml` 已在索引中，新增的 dit_blocks/solver/distributed 均已被识别

**消费方**:
- [whole_brain/assembler/dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) — 动态脑区装配器

---

### 发现 2: 脑区→组件映射完整存在

**位置**: [configs/cognitive_matrix_assembly.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml)

**状态**: ✅ 非常详细

**包含的脑区（20+）**:
- 矩阵核心：中脑+丘脑（CognitiveMatrixCore）
- 感觉输入：视网膜/V1、耳蜗/A1、皮肤/S1
- 高级皮层：颞叶、顶叶、枕叶 V2-V5、颞上回
- 注意力门控：丘脑网状核、前扣带回
- 记忆系统：海马、内嗅皮层
- 世界模型：默认模式网络（内侧前额叶+后扣带+楔前叶）
- 执行控制：前额叶皮层（背外侧/腹外侧）
- 语言系统：布洛卡区、韦尼克区、角回
- 运动系统：运动皮层、基底神经节、小脑
- 强化学习：基底神经节、VTA 多巴胺通路
- 知识记忆：海马、内侧颞叶、新皮层
- 胼胝体：左右半球通讯（8 条纤维束）
- ... 等等

**组件数量**: 80+ 个组件，每个都标注了 `brain_region` 和 `brain_function`

---

### 发现 3: 认知核心不在 whole_brain/core/，在 L4

**实际位置**: [common/L4_1_models/matrix/core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/matrix/core.py) — `CognitiveMatrixCore`

**配置映射**: 在 `cognitive_matrix_assembly.yaml` 的 `matrix_core` 节点定义

**解释**:
- `whole_brain/core/` 是空的是合理的——它应该是一个薄壳重导出
- 真正的认知矩阵核心在 L4 模型层，这符合"零件在 common，魂层组装"的理念
- 建议后续在 `whole_brain/core/__init__.py` 中添加重导出，使路径更直观

---

### 发现 4: KV Cache 等模块"重复"其实是层级差异

| 层级 | 模块 | 定位 | 关系 |
|------|------|------|------|
| L2 | `kv_cache.KVCache` | 简单通用数据类（单层，numpy/torch） | 基础单元 |
| L6/魂层 | `whole_brain.cache.KVCacheManager` | 多层增强管理器（滑动窗口、交叉注意力、GPU） | 增强版 |

**结论**: 不重复，是层级差异。已补充 `create_kv_cache()` 统一入口，从 L2 即可访问增强版。

---

## 二、层级现状诊断

### 2.1 whole_brain/ 模块清单

| 模块 | 定位 | 当前状态 | 建议处理 |
|------|------|---------|---------|
| `core/` | 认知矩阵核心（中脑+丘脑） | ❌ 空壳 | 下沉/重导出或补全 |
| `hilbert/` | 希尔伯特意识空间 | ❓ 待确认 | 保持魂层（意识空间是全脑级） |
| `quantum/` | 量子认知计算支撑 | ❓ 待确认 | 保持魂层 |
| `consciousness/` | 意识涌现聚合 | ❓ 待确认 | 保持魂层 |
| `assembler/` | 动态脑区装配器 | ✅ 有实现 | 保持魂层（全脑装配是魂的职责） |
| `interfaces/` | 对外接口（Soul/BrainSoul） | ✅ 有实现 | 保持魂层 |
| `norm/` | 归一化层 | ⚠️ 直接实现 | 下沉到 L3 基础层 |
| `rope/` | RoPE 位置编码 | ⚠️ 直接实现 | 下沉到 L3 基础层 |
| `attention/` | 多后端注意力 | ⚠️ 直接实现 | 下沉到 L4 模型层 |
| `ffn/` | 前馈网络 | ⚠️ 直接实现 | 下沉到 L3 基础层 |
| `scheduler/` | 调度器 | ⚠️ 直接实现 | 下沉到 L2 工具层 |
| `cache/` | KV 缓存管理 | ⚠️ 直接实现 | 下沉到 L4 推理引擎 |
| `inference/` | 金字塔推理 | ⚠️ 直接实现 | 下沉到 L4 推理引擎 |
| `dit/` | DiT 变体 | ⚠️ 直接实现 | 下沉到 L4 模型层 |
| `solver/` | SA Solver 采样器 | ⚠️ 直接实现 | 下沉到 L4 推理引擎 |
| `distributed/` | 分布式拓扑管理 | ⚠️ 直接实现 | 下沉到 L5 服务层 |
| `state/` | 脑状态/希尔伯特空间 | ✅ 有实现 | 保持魂层（状态是全脑级） |
| `training/` | 训练 | ❌ 空壳 | 下沉或由 L2 提供 |

### 2.2 功能重复清单

| 功能 | L2 工具层实现 | whole_brain 层实现 | 处理方案 |
|------|-------------|-------------------|---------|
| **KV Cache** | `L2_0_tools/kv_cache.py`（简单通用版，numpy/torch 双支持） | `cache/variants/kv_cache_manager.py`（GPU增强版，滑动窗口） | L2 定接口，L4 做增强实现，whole_brain 重导出 |
| **内存估算** | `L2_0_tools/memory_estimate.py`（MemoryEstimate 类，训练视角） | `distributed/variants/topology_manager.py`（estimate_memory_requirement 函数，推理视角） | 统一到 L2，提供训练+推理两种视角 |
| **RoPE** | `L2_0_tools/training/causal_rope.py`（因果RoPE，训练用） | `rope/variants/flash_rope.py`（FlashRoPE，推理加速） | L2 放基础实现，L3/L4 放加速版 |
| **注意力** | `L4_1_models/attention/base.py`（基础注意力） | `attention/variants/multi_backend.py`（多后端注意力） | L4 统一管理，base + variants |

---

## 三、P0 治理任务

### 任务 1: 统一 KV Cache 实现

**目标**：消除 KV Cache 的分裂状态，建立清晰的层级关系

**方案**：
- L2 保留简单通用版（作为基础接口和 CPU 回退）
- `whole_brain/cache/` 的增强版下沉到 `common/L4_0_engines/inference/cache/`
- `whole_brain/cache/` 改为薄壳重导出

**验收标准**：
- [ ] L2 有明确的 KV Cache 基类/接口
- [ ] L4 有增强版实现（滑动窗口、跨注意力）
- [ ] whole_brain/cache/ 只有 `__init__.py` 做重导出
- [ ] 旧调用路径不破坏（向后兼容）

---

### 任务 2: 统一内存估算实现

**目标**：合并两个独立的内存估算实现

**方案**：
- 在 `common/L2_0_tools/memory_estimate.py` 中补充推理视角的内存估算函数
- `distributed/` 模块改为调用 L2 的统一实现
- 保留训练视角（参数+梯度+优化器）和推理视角（参数+KV+激活值）两种模式

**验收标准**：
- [ ] L2 提供统一的内存估算入口
- [ ] distributed 模块不再重复实现
- [ ] 两种视角（训练/推理）都可用
- [ ] 单元测试通过

---

### 任务 3: 明确 wiring 引擎位置并验证可执行

**目标**：确认 wiring 配置的执行引擎，验证配置可被加载和使用

**方案**：
- 全代码搜索 wiring 相关的加载/解析逻辑
- 如果有现成引擎，确认其位置和调用方式
- 如果没有，实现一个轻量的 wiring 编排器（最小可用）
- 用 wiring_l4_functional.yaml 做端到端验证

**验收标准**：
- [ ] 找到或实现 wiring 引擎
- [ ] 至少一个 wiring 配置可被加载
- [ ] 配置中的算法组/组件组可被查询
- [ ] 有验证脚本证明可执行

---

## 四、P1 治理任务

### 任务 4: 建立脑区→组件映射表

**目标**：技术组件 ↔ 脑区 有显式映射关系，可追溯

**方案**：
- 创建配置文件 `configs/brain_region_mapping.yaml`
- 按脑区分类，列出每个脑区对应的技术组件
- 与认知矩阵装配配置对齐

---

### 任务 5: 基础组件下沉（norm/rope/ffn）

**目标**：将纯技术组件从 whole_brain 下沉到 common 对应层级

**方案**：
- `norm/` → `common/L3_0_base/models_neural/norm/`
- `rope/` → `common/L3_0_base/models_neural/rope/`
- `ffn/` → `common/L3_0_base/models_neural/ffn/`
- `whole_brain/` 保留薄壳重导出

---

### 任务 6: 明确/补全认知核心（core/）

**目标**：`whole_brain/core/` 不再是空的

**方案**：
- 从 `common/L4_1_models/matrix/core.py` 重导出认知矩阵核心
- 或在 core/ 中实现全脑级协调逻辑（真正的"中脑"功能）

---

## 五、P2 治理任务

### 任务 7: 模型组件下沉（attention/dit）

### 任务 8: 推理引擎下沉（inference/solver）

### 任务 9: 分布式服务下沉（distributed/）

### 任务 10: 端到端集成测试

---

## 六、执行进度

### P0 任务（本次完成）

| 任务 | 优先级 | 状态 | 说明 |
|------|:------:|:----:|------|
| 1. wiring 引擎验证 | P0 | ✅ 完成 | 找到 `WiringGroupLoader`，验证 119 条规则、10 类分组 |
| 2. 脑区→组件映射 | P0 | ✅ 完成 | 已存在于 `cognitive_matrix_assembly.yaml`，20+ 脑区、80+ 组件 |
| 3. 统一 KV Cache 入口 | P0 | ✅ 完成 | 新增 `create_kv_cache()` 统一入口，从 L2 可访问增强版 |
| 4. 内存估算验证 | P0 | ✅ 完成 | 无重复，L2 是训练视角，distributed 是推理视角 |

### P1 任务（后续建议）

| 任务 | 优先级 | 状态 | 说明 |
|------|:------:|:----:|------|
| 5. `whole_brain/core/` 重导出 | P1 | ⏳ 待执行 | 从 `common.L4_1_models.matrix.core` 重导出 CognitiveMatrixCore |
| 6. 基础组件渐进下沉 | P1 | ⏳ 待执行 | norm/rope/ffn 等逐步迁移到 L3，保持向后兼容 |
| 7. 端到端集成测试 | P1 | ⏳ 待执行 | 验证组件组合后的完整流程 |

---

## 七、本次产出清单

### 新增文件
- [docs/tasks/LAYER_SINKING_ARCHITECTURE_GOVERNANCE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/LAYER_SINKING_ARCHITECTURE_GOVERNANCE.md) — 本专项文档
- [tests/_test_wiring_architecture.py](file:///c:/Users/17880/Desktop/Tiandao-system/tests/_test_wiring_architecture.py) — wiring 架构验证脚本

### 修改文件
- [src/common/L2_0_tools/kv_cache.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/kv_cache.py) — 新增 `create_kv_cache()` 统一入口

### 验证通过
- ✅ Wiring 引擎：119 条规则、10 类分组、5 个算子
- ✅ 新增模块：dit/solver/distributed/cache 全部可导入
- ✅ 动态脑区装配器：正常实例化
- ✅ KV Cache 统一入口：简单版 + 增强版均正常工作

---

## 八、向后兼容策略

所有层级调整必须遵循：
1. **旧路径不破坏**：通过 `__getattr__` 或重导出保持旧 import 路径可用
2. **渐进式迁移**：先建新路径，再逐步切换调用方
3. **配置驱动**：通过 wiring 配置屏蔽路径变化的影响

---

*最后更新: 2026-07-18*
