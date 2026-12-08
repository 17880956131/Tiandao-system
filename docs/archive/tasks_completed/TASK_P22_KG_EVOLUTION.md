> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P2-2 知识图谱自演化专项方案

> **文档版本**: v1.0  
> **创建时间**: 2026-07-25  
> **优先级**: P2（长期演进）  
> **关联文档**: [CURRENT_PROJECT_STATUS_AND_TASKS_20260725.md](./CURRENT_PROJECT_STATUS_AND_TASKS_20260725.md)

---

## 一、问题定义

### 1.1 现状

知识图谱（KnowledgeGraph）已实现 7254 节点 / 8316 边，具备以下基础能力：
- 节点/边的增删改查
- 基于源计数的置信度分层（transient / semi_solid / solidified）
- 同义词扩展 + 模糊关键词查询
- JSON 文件持久化加载/保存

### 1.2 不足

| 问题 | 影响 |
|------|------|
| 知识增长依赖外部输入 | 训练过程中无法自动从语言模型中提取知识 |
| 无自演化机制 | 知识图谱是静态的，不随训练动态增长 |
| 无知识验证机制 | 新增知识的质量无法保证 |
| 无知识遗忘/修剪 | 低置信度知识长期占用存储 |

---

## 二、目标

1. **训练驱动的知识提取**：从训练文本中自动提取新概念和关系
2. **置信度演化**：知识置信度随出现频次和验证结果动态调整
3. **自演化闭环**：训练 → 提取 → 验证 → 固化 → 反哺认知
4. **知识修剪**：低置信度知识自动遗忘，保持图谱精简

---

## 三、技术方案

### 3.1 自演化架构

```
训练文本 → 概念提取器 → 候选知识
                      ↓
              知识验证器（置信度评估）
                      ↓
              知识图谱更新（分层存储）
                      ↓
              高置信度知识 → 反哺认知模块
```

### 3.2 核心组件

#### 1. 概念提取器 (ConceptExtractor)
- 从训练文本中提取高频名词短语
- 识别新概念、新关系
- 生成候选知识三元组

#### 2. 知识验证器 (KnowledgeValidator)
- 基于语言模型输出验证知识一致性
- 置信度分层：transient → semi_solid → solidified
- 冲突检测与消解

#### 3. 演化管理器 (EvolutionManager)
- 知识增长调度：控制增长速度，避免爆炸
- 知识遗忘：定期修剪低置信度知识
- 知识固化：高置信度知识标记为稳定

### 3.3 M12 知识演化损失

在训练流程中新增 M12 辅助损失：
```python
# 知识一致性损失：让模型输出与知识图谱一致
kg_consistency_loss = kg_alignment_loss(hidden, kg_embedding)

# 知识多样性损失：鼓励发现新概念
kg_diversity_loss = -log(新奇度)

M12 = w1 * kg_consistency + w2 * kg_diversity
```

---

## 四、实施计划

| 阶段 | 任务 | 优先级 |
|------|------|--------|
| 阶段一 | 自演化核心机制实现（提取+验证+演化管理） | 高 |
| 阶段二 | 训练集成（M12 知识演化损失） | 中 |
| 阶段三 | 知识修剪与遗忘机制 | 低 |
| 阶段四 | 效果验证与文档更新 | 中 |

---

## 五、验证标准

1. 知识图谱节点数随训练逐步增长（非爆炸式）
2. 高置信度知识比例持续提升
3. 训练 loss 不因知识演化引入波动
4. 知识查询命中率提升

---

## 六、执行状态

| 阶段 | 状态 |
|------|------|
| 方案设计 | ✅ 完成 |
| 阶段一：自演化核心机制 | ✅ 完成 |
| 阶段二：训练集成（M12损失） | ✅ 完成 |
| 阶段三：知识修剪与遗忘 | ✅ 完成 |
| 阶段四：效果验证 | ✅ 完成 |

### 验证结果

- **概念提取**: ✅ 从文本中提取高频名词短语
- **关系提取**: ✅ 模式匹配提取 is_property_of / belongs_to / contains / related_to
- **知识验证**: ✅ 基于存在性和关联度计算置信度
- **自演化闭环**: ✅ evolve_from_text 提取→验证→添加全流程
- **知识修剪**: ✅ prune_low_confidence 低置信度知识遗忘
- **演化统计**: ✅ get_evolution_stats 置信度分布统计
- **参数配置**: ✅ set_evolution_params 动态调整演化参数

### 代码变更

| 文件 | 变更内容 |
|------|---------|
| [graph.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/kg/graph.py) | 新增 8 个自演化方法 + 状态属性 |
| [trainer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/self/evolving/orchestrator/trainer.py) | 新增 M12 知识演化损失 |
| [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) | 新增 m12_kg_evolution_weight 配置 |
| [_test_kg_evolution.py](file:///c:/Users/17880/Desktop/Tiandao-system/_test_kg_evolution.py) | 7项测试全部通过 |
