# 文档状态与失效设计说明

> 日期：2026-09-15
> 目的：记录项目文档的有效性状态，标记已失效的设计描述，禁止在新开发中引用

## 一、目录结构变更说明

### 1.1 已失效的目录结构

| 旧路径 | 状态 | 新路径 | 变更日期 |
|--------|------|--------|----------|
| `data/seeds/` | ❌ 已删除 | `data/models/gguf/` | 2026-09-15 |
| `data/quarantine/` | ❌ 已删除 | 内容已提取到`checkpoints/` | 2026-09-15 |
| `data/_archive_legacy/` | ❌ 已删除 | 有价值内容已提取 | 2026-09-15 |
| `data/text/` | ❌ 已合并 | `data/datasets/text/` | 2026-09-15 |
| `data/audio/` | ❌ 已合并 | `data/datasets/audio/` | 2026-09-15 |
| `data/vision/` | ❌ 已合并 | `data/datasets/multimodal/vision/` | 2026-09-15 |
| `data/movies/` | ❌ 已合并 | `data/datasets/video/` | 2026-09-15 |
| `data/cache/` | ❌ 已合并 | `data/tmp/cache/` | 2026-09-15 |
| `data/self_evolving/` | ❌ 已合并 | `data/models/self_evolving/` | 2026-09-15 |
| `data/consciousness_uploads/` | ❌ 已合并 | `data/memory/consciousness/` | 2026-09-15 |
| `data/snapshots/` | ❌ 已合并 | `data/memory/snapshots/` | 2026-09-15 |
| `data/state/` | ❌ 已合并 | `data/memory/state/` | 2026-09-15 |
| `data/tmp/` | ❌ 已删除 | `tmp/`（项目根目录） | 2026-09-15 |
| `data/training_cache/` | ❌ 已改名 | `data/cache/` | 2026-09-15 |

### 1.2 当前权威目录结构（10个）

```
data/
├── checkpoints/      训练checkpoint + 全脑权重
├── datasets/         数据集（text/video/audio/generations等）
├── models/           统一模型存储（gguf/SD/YOLO/Piper等）
├── weights/          权重分片
├── cache/            可重建缓存（原training_cache）
├── memory/           记忆存储
├── archive/          历史归档
├── knowledge/        知识库
├── reports/          报告
└── generated/        生成内容

tmp/                  临时文件（项目根目录，可随时删除）
```

## 二、已失效的设计描述

### 2.1 权重加载相关

| 失效描述 | 所在文档 | 替代方案 |
|----------|----------|----------|
| "GGUF模型存放在data/seeds/" | P188/P190/P191/P226/P294等 | `data/models/gguf/` |
| "WeightMappingLoader只支持.pt/.bin格式" | P310 | 已支持GGUF/safetensors/PyTorch |
| "需要单独实现GGUF反量化" | 多个设计文档 | 复用`pretrained_inject.gguf_to_state_dict()` |

### 2.2 模型存储相关

| 失效描述 | 所在文档 | 替代方案 |
|----------|----------|----------|
| "第三方模型分models/和seeds/两个目录存储" | 多个设计文档 | 统一存储在`data/models/`下按格式分子目录 |
| "seeds/目录用于存放种子模型" | SEED_AUTO_REGISTER_CASE等 | 种子模型已合并到`data/models/gguf/` |

### 2.3 数据目录相关

| 失效描述 | 所在文档 | 替代方案 |
|----------|----------|----------|
| "data/目录有130+子目录" | 早期审计文档 | 已治理为11个顶层目录 |
| "training_cache/占用16GB" | 早期文档 | 已清理备份，现为642MB |
| "weights/有46535个文件" | 早期文档 | 已修复bug，现为87个文件 |

## 三、禁止事项

### 3.1 路径使用禁止

1. **禁止**在新代码中使用`data/seeds/`路径
2. **禁止**在新文档中描述`data/seeds/`目录结构
3. **禁止**创建新的独立模型存储目录（如`data/pretrained/`、`data/third_party/`）
4. **禁止**在`data/`下创建临时目录，临时文件统一放项目根目录`tmp/`
5. **禁止**在`data/`下创建`training_cache/`目录，缓存统一放`data/cache/`
6. **禁止**将验证脚本产生的权重文件直接放入`data/models/`或`data/weights/`

### 3.2 实现方式禁止

1. **禁止**在WeightMappingLoader之外重复实现GGUF加载逻辑
2. **禁止**新创建独立的权重加载器，统一使用`load_weights_from_file()`
3. **禁止**硬编码模型路径，必须通过配置文件管理
4. **禁止**在训练循环中直接读取模型文件，必须通过权重加载接口

### 3.3 文档引用禁止

1. **禁止**将历史验证文档中的目录结构作为当前实现参考
2. **禁止**引用已归档文档（`docs/archive/`）中的设计作为新开发依据
3. **禁止**在新文档中复制粘贴旧的路径描述，必须使用当前权威路径

## 四、历史文档清单

以下文档为历史验证记录，内容仅供追溯，**不代表当前实现**：

### 4.1 权重加载相关历史文档
- P187_权重加载与循环机制架构对齐分析.md
- P188_完整第三方权重加载与循环机制方案与执行记录.md
- P190_三Qwen版本世代循环加载方案与执行记录.md
- P191_架构自适应权重迁移引擎方案与执行记录.md
- P226_语言区域标准层接入与第三方权重加载.md
- P227_架构适配库建设专项文档.md
- P294_语言模型树标准注意力声明修复专项文档.md
- P294补_自适应循环Transformer加载效率量化验证.md
- P294补2_真实GGUF种子端到端反量化注入验证.md

### 4.2 种子模型相关历史文档
- SEED_AUTO_REGISTER_CASE.md
- 种子模型归位与自动扫描注册专项方案.md
- 预训练加载机制链路跑通专项方案.md
- 预训练种子三版本迭代叠加专项方案.md
- 预训练种子到全脑落地专项方案联动总纲.md

### 4.3 数据目录相关历史文档
- FULL_PROJECT_AUDIT_P45.md
- TASK_P42_DATA_LOADING_GAP.md
- 冷启动审计与修复专项方案.md

## 五、当前权威参考文档

以下文档代表当前最新实现，新开发应参考这些文档：

1. **P311_数据目录治理专项方案.md** — 数据目录结构、合并记录、格式支持
2. **P310_第三方权重对齐与语言模型树缺失事故分析.md** — 权重映射、语言模型树
3. **PROJECT_RULES.md** — 项目规则、开发规范
4. **AGENTS.md** — AI操作指南
5. **configs/** — 所有配置文件（路径、参数的权威来源）

## 六、更新记录

| 日期 | 变更内容 |
|------|----------|
| 2026-09-15 | 初始创建，记录data/seeds/目录合并和格式兼容优化 |
