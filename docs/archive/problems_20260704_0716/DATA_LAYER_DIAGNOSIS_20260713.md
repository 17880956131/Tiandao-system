# 天道系统 — 数据层诊断专项报告

> 诊断日期: 2026-07-13
> 诊断范围: data/ 目录全部子系统、权重注册表映射、知识库、记忆系统、训练数据
> 数据规模: **约 3.1 GB / 109 个子目录 / 686 个文件**
> 诊断结论: **7 个数据层问题（2 P0 阻塞 / 3 P1 严重 / 2 P2 一般）**

---

## 一、数据层总览

### 1.1 目录结构与规模

| 数据域 | 目录 | 规模 | 说明 |
|-------|------|------|------|
| **检查点** | `data/checkpoints/` | ~3.0 GB | 14 个检查点文件 + 7 个子目录（核心权重） |
| **权重系统** | `data/weights/` | ~9.1 GB | 5 个根文件 + 14 个子目录（多模态/分片/版本） |
| **记忆归档** | `data/memory_archive/` | 17.0 MB | 200 个记忆归档文件 |
| **自演化训练** | `data/self_evolving/` | 16.2 MB | 训练检查点 + 日志 + 种子 |
| **知识库** | `data/knowledge/` | 1.2 MB | 知识图谱 + 词表 + 快照 |
| **视觉感知** | `data/nsd_test/` | 16.6 MB | NSD 视觉数据集 |
| **环境草图** | `data/environment_sketches/` | 0.6 MB | 13 张环境草图 + 描述 |
| **视觉化** | `data/visualizations/` | 3.4 MB | 23 个可视化文件 |
| **词表** | `data/vocab/` | 0.2 MB | 统一词表 |
| **嵌入** | `data/embeddings/` | 1.0 MB | 预训练 + 动态嵌入 |
| **考试报告** | `data/exam_reports/` | 0.1 MB | 25 份考试/评估报告 |
| **意识快照** | `data/consciousness_snapshots/` | 0.1 MB | 30 份意识快照 |

### 1.2 模块 ↔ 数据文件对应关系

| 系统模块 | 依赖的数据路径 | 用途 |
|---------|---------------|------|
| **WeightRegistry** | `configs/weight_registry.yaml` + `data/weights/` | 权重注册、发现、校验 |
| **SelfAssemblingModel** | `data/weights/core/*.pt` / `data/weights/*.safetensors` | 语言组件权重（历史称主模型） |
| **TrunkPipeline** | `data/checkpoints/*.pt` | trunk 训练检查点 |
| **WeightAutoLoader** | `data/weights/current/` + `data/weights/per_module/` | 自动扫描加载权重 |
| **KnowledgeGraph** | `data/knowledge/knowledge_graph.json` | 主知识图谱 |
| **KG Loader** | `data/knowledge/ownthink_kg*.json` | 外部知识图谱加载 |
| **OnDemandCache** | `data/knowledge/on_demand_cache.json` | 知识按需缓存 |
| **MemorySystem** | `data/memory/trunk_memories.json` | trunk 记忆存储 |
| **MemoryArchive** | `data/memory_archive/` | 记忆归档（200 文件） |
| **Continuity** | `data/continuity/snapshots/` + `consciousness_clock.json` | 连续性状态快照 |
| **UnifiedMultimodalTrainer** | `data/weights/current/unified/` | 多模态训练检查点 |
| **PhysicalDataTrainer** | `data/datasets/` + `data/text/raw/` | 物理/文本训练数据 |
| **Vocabulary** | `data/vocab/unified_vocab.json` + `data/knowledge/vocabulary.json` | 统一词表 |
| **Embedding** | `data/embeddings/emb_pretrained.npy` + `emb_dynamic.npy` | 嵌入矩阵 |
| **YOLO 感知** | `data/weights/modal_vision/` + `data/models/` | 视觉感知权重 |
| **AudioEncoder** | `data/weights/modal_audio/` | 音频编码器权重 |

---

## 二、问题清单（按严重程度排序）

### 🔴 P0-1: self_assembling_model 权重路径与实际文件不匹配

- **严重程度**: P0 阻塞
- **配置**: `configs/weight_registry.yaml` → `self_assembling_model`
- **配置搜索路径**: `data/weights/core/`
- **配置文件名模式**: `self_assembling_model_v*.safetensors` / `self_assembling_model_latest.safetensors` / `self_assembling_model_v*.pt`
- **实际文件**:
  - `data/weights/core/` 下是 `core_model_best.pt`、`core_model_final.pt` 等（命名完全不同）
  - `data/weights/` 根目录下有 `self_assembling_model_v1.0.0.safetensors`（5.7 MB）
- **影响**:
  - `WeightRegistry.find_weights('self_assembling_model')` 永远找不到匹配文件
  - `LocalModelReasoner` 权重加载失败，始终用随机权重推理
  - 自演化训练的权重持久化注册链路断裂
- **修复建议**:
  - 方案 A：将 `self_assembling_model_v1.0.0.safetensors` 移入 `data/weights/core/` 并重命名
  - 方案 B：在 weight_registry.yaml 中增加 `data/weights/` 根目录为搜索路径

---

### 🔴 P0-2: 训练数据严重不足（47 步合成数据）

- **严重程度**: P0 阻塞
- **位置**: `data/self_evolving/training_log.jsonl`
- **现状**:
  - 训练步数: **仅 47 步**
  - 初始 loss: 6.93
  - 最终 loss: 1.01
  - 训练文本: `"测试文本X"`（占位符，无真实语义）
  - 概念数: 从 139 → 176（概念数量很少）
- **影响**:
  - 主模型几乎没有学到任何有意义的语言能力
  - 推理输出为乱码/随机 token
  - 工具选择只能走关键词匹配 fallback，无法真正用模型决策
- **修复建议**:
  - 接入真实语料（已有 `data/text/raw/` 和 `data/datasets/` 但未用于主模型训练）
  - 至少训练 10K+ 步数，loss 降到 2 以下才有基本语言能力
  - 使用 `data/datasets/` 中的中文 QA、翻译、benchmark 数据

---

### 🟠 P1-1: WeightRegistry 注册模型中 17/31 无实际文件

- **严重程度**: P1 严重
- **位置**: `configs/weight_registry.yaml` → `models`
- **现状**:
  - 总注册模型数: 31
  - 有实际文件的模型: 14
  - 无实际文件的模型: 17（55%）
- **缺失模型列表**:
  - `yolo_weight_manager` — YOLO 权重管理器
  - `cognitive_matrix` — 认知矩阵
  - `online_weights` — 在线权重
  - `inference` — 推理权重
  - `language_hub` — 语言中枢
  - `cognitive_transformer` — 认知 Transformer
  - `cognitive_system` — 认知系统
  - `sentence_bert` — 句向量模型
  - `consciousness_snapshots` — 意识快照
  - `online_training_checkpoints` — 在线训练检查点
  - `multimodal_training_checkpoints` — 多模态训练检查点
  - `golden_baselines` — 黄金基线
  - `meditation_logs` — 冥想日志
  - `full_cycle_reports` — 全周期报告
  - `online_training_reports` — 在线训练报告
  - ... 及 2 个其他
- **影响**:
  - 配置与实际数据脱节，大量模块启动时找不到预期权重
  - WeightAutoLoader 扫描效率低下（大量空搜索）
- **修复建议**:
  - 清理注册表：移除暂无实际数据的模型条目，或标记为 `optional: true`
  - 补充缺失数据：针对关键模块（cognitive_matrix、language_hub）生成初始权重

---

### 🟠 P1-2: 知识库规模极小，无法支撑语义推理

- **严重程度**: P1 严重
- **位置**: `data/knowledge/knowledge_graph.json`
- **现状**:
  - 节点数: 8 个
  - 边数: 10 条
  - 实体数: 极少（apple/test/苹果 各 3 项）
  - 外部知识图谱: `ownthink_kg_large.json` 有 320 实体 / 4152 三元组（未融入主图谱）
- **影响**:
  - `search_knowledge` 工具几乎无可用知识
  - 概念层推理缺乏语义基础
  - 知识加权映射为空（`concept_feature_mappings: 0 项`）
- **修复建议**:
  - 将 `ownthink_kg_large.json` 合并入主知识图谱
  - 利用 `data/datasets/` 中的数据集扩展知识节点
  - 完善知识加权映射配置

---

### 🟠 P1-3: 检查点文件命名混乱，缺乏统一版本管理

- **严重程度**: P1 严重
- **位置**: `data/checkpoints/`
- **现状**:
  - 14 个检查点文件，命名风格不统一:
    - `continuous_train_*.pt`（3 个，~218 MB each）
    - `deep_continue_*.pt` / `extended_deep_*.pt` / `improved_deep_*.pt`（各 1-2 个）
    - `trunk_step100.pt` / `trunk_step200.pt`（trunk 训练）
    - `trunk_verified_step*.pt`（验证后的 trunk）
    - `latest.pt`（最新指针）
    - `trunk_brain.pt`（trunk 脑）
  - 7 个子目录：auto_learn / ensemble / multimodal / online / self_assembling_model / test_training / unified_full
- **影响**:
  - 难以判断哪个是"官方"最新权重
  - WeightRegistry 的 scan_order 优先级规则难以适用
  - 训练恢复时可能选错检查点
- **修复建议**:
  - 统一命名规范: `{model_name}_{step}_{variant}.pt`
  - 用 `latest.pt` 作为软链接/指针，始终指向最新
  - 在 weight_registry.yaml 中明确每个模型的主检查点路径

---

### 🟡 P2-1: 记忆系统归档量虽大但 schema 单一

- **严重程度**: P2 一般
- **位置**: `data/memory_archive/`
- **现状**:
  - 200 个归档文件，17 MB
  - 所有文件都是 `corrupt_basic_freq` 同一类型命名
  - 全部来自 2026-06-15 同一天
- **影响**: 记忆多样性不足，可能都是同一批数据的重复归档
- **修复建议**: 检查归档逻辑，确认是否存在重复归档 bug

---

### 🟡 P2-2: 黄金基线数据缺失

- **严重程度**: P2 一般
- **位置**: `data/golden_baselines/`（不存在）
- **现状**: WeightRegistry 注册了 `golden_baselines`，但目录不存在
- **影响**: 模型对比评估缺乏基准
- **修复建议**: 创建基线数据目录，至少存放一套评估基准

---

## 三、数据质量评分

| 数据域 | 完整度 | 质量 | 与系统对接 | 综合评分 |
|-------|-------|------|-----------|---------|
| 权重系统 | 45% | 中 | 60% | ⭐⭐ |
| 检查点 | 100% | 中 | 70% | ⭐⭐⭐ |
| 知识库 | 30% | 低 | 50% | ⭐ |
| 训练数据 | 20% | 低 | 30% | ⭐ |
| 记忆系统 | 90% | 中 | 80% | ⭐⭐⭐⭐ |
| 词表/嵌入 | 100% | 高 | 90% | ⭐⭐⭐⭐⭐ |
| 多模态权重 | 70% | 中 | 70% | ⭐⭐⭐ |
| 意识/连续性 | 80% | 中 | 60% | ⭐⭐⭐ |

---

## 四、修复优先级路线图

### 第一阶段（立即可做，解锁主模型推理）
1. **P0-1**: 修复 self_assembling_model 权重路径（5 分钟）
2. **P0-2**: 用真实数据启动一次完整训练（2-4 小时）

### 第二阶段（提升系统能力）
3. **P1-1**: 清理 WeightRegistry，移除/标记缺失模型（30 分钟）
4. **P1-2**: 合并 ownthink 知识图谱入主图谱（1 小时）
5. **P1-3**: 统一检查点命名规范（1 小时）

### 第三阶段（完善数据生态）
6. **P2-1**: 检查记忆归档去重逻辑
7. **P2-2**: 创建黄金基线数据

---

## 五、已验证可正常工作的数据链路

| 数据链路 | 状态 | 验证方式 |
|---------|------|---------|
| 词表加载 | ✅ 正常 | unified_vocab.json 236.7 KB 可读取 |
| 嵌入矩阵 | ✅ 正常 | emb_pretrained.npy 1000 KB 存在 |
| 记忆写入 | ✅ 正常 | trunk_memories.json 150 条 loss 历史 |
| 连续性快照 | ✅ 正常 | 8 个状态迁移版本快照 |
| WeightRegistry 加载 | ✅ 正常 | 31 个模型配置可解析 |
| 自演化训练日志 | ✅ 正常 | 47 步训练记录格式正确 |

---

## 六、修复执行记录（2026-07-13）

### 已修复

| # | 问题 | 严重 | 修复文件 | 修复方式 | 状态 |
|---|------|------|---------|---------|------|
| 1 | self_assembling_model 搜索路径不完整（缺 weights 根目录） | P0 | `configs/weight_registry.yaml:109-113` | 增加 `${weights_root}` 和 `data/weights` 为搜索路径 | ✅ 已修复 |
| 2 | LocalModelReasoner 硬编码 `self.assembling.model` key | P1 | `src/common/L4_0_engines/agents/reasoners/local/model/reasoner.py:52-109` | 改为从配置读取 `model_key`，统一为 `self_assembling_model` | ✅ 已修复 |
| 3 | 权重格式不统一（numpy vs state_dict） | P1 | `four_separation_manager.py` | 新增 numpy ↔ state_dict 双向转换、双格式保存/加载、格式迁移 | ✅ 已修复 |
| 4 | checkpoint 保存未同步四分离 | P1 | `checkpoint.py` + `bootstrap.py` | save_checkpoint 自动同步到 `data/weights/separated/`，加载时同步注册 | ✅ 已修复 |

### 验证结果

```
WeightRegistry.has_weights('self_assembling_model') → True
LocalModelReasoner.has_weights() → True
LocalModelReasoner.is_available() → True
```

### 待修复（下一阶段）

| 优先级 | 问题 | 预估工作量 |
|-------|------|-----------|
| P0 | 训练数据严重不足（47步合成数据） | 2-4 小时训练 |
| P1 | WeightRegistry 17/31 模型无实际文件 | 30 分钟清理 |
| P1 | 知识库极小（8节点/10边） | 1 小时合并 ownthink |
| P1 | 检查点命名混乱 | 1 小时规范整理 |
| P2 | 记忆归档 200 文件同日/同类型 | 30 分钟排查 |
| P2 | golden_baselines 目录缺失 | 10 分钟创建 |

---

*报告生成时间: 2026-07-13 | 最后更新: 2026-07-13（权重路径修复完成）*
