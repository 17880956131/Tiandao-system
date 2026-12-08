> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P1：知识库扩容专项方案

> **文档版本**：v1.0  
> **创建日期**：2026-07-16  
> **优先级**：P1（影响认知推理质量）  
> **来源**：DATA_LAYER_DIAGNOSIS_20260713.md §待修复  
> **当前状态**：320 实体知识图谱（已合并 Ownthink 320 实体）

---

## 一、问题陈述

### 1.1 现状

| 指标 | 当前值 | 问题 |
|------|:------:|------|
| KG 节点数 | 320 | 概念覆盖严重不足（常识知识应有 10000+） |
| KG 边数 | ~327 | 概念间关系稀疏 |
| Ownthink 外部数据 | 320 实体已合并 | 但 Ownthink 最大可提供 1000 万+ 三元组 |
| 知识更新 | 静态 JSON 文件 | 无增量更新、无版本管理 |
| 知识权重映射 | `knowledge_weight_mappings.json` | schema 简单，无法表达概念层级 |

### 1.2 目标

**Phase 1（本方案）**：KG 节点从 320 扩展到 ≥3000，增加概念层级和关系多样性。

## 二、任务拆解

### 2.1 `P1-K1`：Ownthink 完整数据接入 — 难度: 低，工作量: 0.5d

**产物**：`data/knowledge/ownthink_v2.json`（≥3000 三元组）

**操作**：
1. 下载 Ownthink 完整数据集（公开：`https://github.com/ownthink/KnowledgeGraphData`）
2. 使用现有 `scripts/archive/_merge_ownthink_kg.py` 作为模板
3. 创建 `scripts/expand_ownthink_kg.py`：
   - 从 Ownthink 完整数据集中筛选高频关系（如 `DESC`/`TAG`/`PROPERTY`）
   - 去重并与现有 `knowledge_graph.json` 合并
   - 标注 `source: "ownthink_v2"` + `confidence` 字段

**验收**：KG 节点数 ≥ 3000，边数 ≥ 5000

### 2.2 `P1-K2`：概念层级补全 — 难度: 低，工作量: 0.3d

**产物**：`data/knowledge/concept_taxonomy.json`

**内容**：从现有 KG 中抽取高频概念，构建 IS-A 层级：
```json
{
  "root": "实体",
  "tree": {
    "物质": ["物体", "材料", "食品", "工具"],
    "抽象": ["概念", "情感", "关系", "过程"],
    "生物": ["人", "动物", "植物"]
  }
}
```

**脚本**：`scripts/build_concept_taxonomy.py`
- 分析 `knowledge_graph.json` 中的概念频率
- 基于关系类型（IS_A/PART_OF/HAS_PROPERTY）自动构建层级
- 手动审核和补充顶层分类

**验收**：`concept_taxonomy.json` 包含 ≥100 概念，层级深度 ≥3

### 2.3 `P1-K3`：知识版本管理 — 难度: 低，工作量: 0.2d

**产物**：`data/knowledge/VERSIONS.json`

**内容**：
```json
{
  "versions": [
    {"version": "1.0.0", "date": "2026-07-13", "nodes": 320, "source": "初始+ownthink"},
    {"version": "1.1.0", "date": "2026-07-16", "nodes": 3000, "source": "ownthink_v2+taxonomy"},
  ],
  "latest": "1.1.0"
}
```

**操作**：
- 每次 KG 修改都记录版本号、节点数、来源、日期
- 保留 `knowledge_graph.json.bak_YYYYMMDD` 备份
- 集成到 `scripts/expand_ownthink_kg.py` 自动版本管理

**验收**：修改 KG 后自动更新 `VERSIONS.json`

### 2.4 `P1-K4`：知识权重映射增强 — 难度: 低，工作量: 0.2d

**产物**：增强 `data/knowledge/knowledge_weight_mappings.json`

**当前**：简单概念→权重映射

**增强**：
```json
{
  "concepts": {
    "苹果": {
      "weight": 0.8,
      "taxonomy_path": ["物质", "食品", "水果"],
      "frequency": 42,
      "source": "ownthink_v2",
      "relations": ["颜色", "形状", "味道", "营养"]
    }
  },
  "taxonomy_weights": {
    "物质": 1.0,
    "食品": 0.8,
    "水果": 0.6
  }
}
```

**验收**：`knowledge_weight_mappings.json` 包含 taxonomy_path 字段，支持层级权重衰减

---

## 三、依赖

```
P1-K1（Ownthink 完整接入）
    ↓
P1-K2（概念层级补全）← 可并行
    ↓
P1-K3（版本管理）← 可并行
P1-K4（权重映射增强）← 可并行
```

## 四、数据目录结构（完成后）

```
data/knowledge/
├── knowledge_graph.json           # 主 KG（≥3000 节点）
├── knowledge_graph.json.bak_*     # 自动备份
├── ownthink_v2.json               # Ownthink 完整数据集缓存
├── concept_taxonomy.json          # 概念层级树
├── knowledge_weight_mappings.json  # 概念权重+层级路径
├── VERSIONS.json                  # 版本管理
└── snapshots/                     # KG 快照（按分类）
```

## 五、交付物

| 文件 | 类型 |
|------|:----:|
| `scripts/expand_ownthink_kg.py` | 扩展脚本 |
| `scripts/build_concept_taxonomy.py` | 层级构建脚本 |
| `data/knowledge/ownthink_v2.json` | 数据 |
| `data/knowledge/concept_taxonomy.json` | 数据 |
| `data/knowledge/VERSIONS.json` | 元数据 |

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*KG: 4057节点/8361边, concept_taxonomy 108概念4大类, VERSIONS v1.2.0, expand_ownthink_kg.py可重复运行*
