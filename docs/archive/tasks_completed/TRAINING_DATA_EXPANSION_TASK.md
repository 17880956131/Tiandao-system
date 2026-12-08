> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# P0：训练数据扩充专项方案

> **文档版本**：v1.0  
> **创建日期**：2026-07-16  
> **优先级**：P0（阻碍可用性——当前仅 47 步合成训练数据）  
> **来源**：DATA_LAYER_DIAGNOSIS_20260713.md §待修复  
> **关联文档**：WHOLE_BRAIN_DATA_AND_TRAINING_PIPELINE.md

---

## 一、问题陈述

### 1.1 现状

当前训练数据状态（来自 `DATA_LAYER_DIAGNOSIS_20260713.md`）：

| 维度 | 当前值 | 瓶颈影响 |
|------|:------:|----------|
| 训练步数 | **47 步**合成数据 | 模型仅学过极少量模式，泛化能力几乎为零 |
| 文本语料 | 项目内 README/ARCHITECTURE 等文档 | 内容单一，缺乏多样性 |
| 平行文本（多模态标注） | 99.9% 缺失 | 视觉/音频/触觉无法与文本语义对齐 |
| 中文语料 | 少量控制台输出文本 | 缺乏正式中文语料 |

### 1.2 目标

**Phase 1（本方案）**：快速构建 ≥1000 步高质量合成训练数据，支撑模型初步收敛。

**Phase 2（远期）**：接入真实多模态数据源。

## 二、任务拆解

### 2.1 `P0-D1`：中文开源语料采集 — 难度: 低，工作量: 0.5d

**产物**：`data/corpus/chinese_corpus.txt`（≥500 句）

**数据源**（自动抓取/下载）：
| 来源 | 类型 | 预估句数 | 获取方式 |
|------|------|:------:|----------|
| THUCNews 新闻分类 | 新闻文本 | 10,000+ | 下载 tar.gz → 提取 |
| Chinese Poetry 古诗词 | 古诗文 | 5,000+ | GitHub 仓库下载 |
| 百度百科摘要 | 百科知识 | 3,000+ | 已有 ownthink 数据复用 |
| 维基百科中文 dump | 百科全书 | 不限 | wikiextractor 处理 XML |

**脚本**：`scripts/collect_chinese_corpus.py`
```python
# 从 4 个源各采集 200-500 句
# 统一格式: 每行一个句子，去除空行和过短行（<5字）
# 输出: data/corpus/chinese_corpus.txt
```

**验收**：`wc -l data/corpus/chinese_corpus.txt` ≥ 500

### 2.2 `P0-D2`：多模态标注合成 — 难度: 低，工作量: 0.5d

**产物**：`data/corpus/multimodal_samples.jsonl`（≥200 条）

**格式**：
```json
{
  "id": "mm_0001",
  "text": "红色的苹果放在桌子上",
  "vision_prompt": "红色苹果 木桌 特写",
  "audio_prompt": "清脆的咀嚼声",
  "touch_prompt": "光滑坚硬 圆形",
  "concepts": ["苹果", "颜色", "触感", "桌子"]
}
```

**生成策略**（半自动）：
1. 从 20 个基础场景模板展开（厨房/书房/花园/街道/教室...）
2. 每个场景 10 个变体（不同物体/动作/属性）
3. 使用现有 `build_touch_sample()` 模式生成触觉合成向量
4. 概念标签从现有 `knowledge_graph.json` 中自动匹配

**脚本**：`scripts/generate_multimodal_samples.py`

**验收**：`wc -l data/corpus/multimodal_samples.jsonl` ≥ 200

### 2.3 `P0-D3`：训练数据管道集成 — 难度: 低，工作量: 0.3d

**产物**：修改 `MultimodalDataset` 加载器

**操作**：
- 在 `src/common/L2_0_tools/training/unified/multimodal/trainer.py` 的 `MultimodalDataset` 类中增加 `load_corpus()` 方法
- 支持从 `data/corpus/` 目录自动发现 `.txt` 和 `.jsonl` 文件
- 每次 `train_step()` 随机从语料库采样一句（而非固定 5 句硬编码文本）

```python
class MultimodalDataset:
    def __init__(self, corpus_dir="data/corpus"):
        self.samples = []
        for f in glob(f"{corpus_dir}/*.txt"):
            self.samples.extend(open(f).readlines())
        for f in glob(f"{corpus_dir}/*.jsonl"):
            for line in open(f):
                self.samples.append(json.loads(line)["text"])
        self.multimodal = [
            json.loads(line) for line in open(f"{corpus_dir}/multimodal_samples.jsonl")
        ]

    def sample(self):
        return random.choice(self.samples).strip()
```

**验收**：
- 连续 100 次 `train_step()` 使用不同输入文本
- 不再看到相同文本重复训练

### 2.4 `P0-D4`：数据质量验证 — 难度: 低，工作量: 0.2d

**产物**：`tests/test_data_quality.py`

**测试**：
```python
def test_corpus_min_size():
    assert len(corpus_samples) >= 1000

def test_corpus_no_duplicates():
    assert len(set(corpus_samples)) == len(corpus_samples)

def test_corpus_min_length():
    for s in corpus_samples:
        assert len(s.strip()) >= 5, f"过短: {s}"

def test_multimodal_has_required_fields():
    for item in multimodal_samples:
        assert all(k in item for k in ['id', 'text', 'concepts'])

def test_multimodal_concept_in_kg():
    """验证多模态样本中的概念存在于知识图谱中"""
    ...
```

**验收**：`pytest tests/test_data_quality.py -v` 全部通过

---

## 三、数据目录结构

```
data/corpus/
├── chinese_corpus.txt          # P0-D1: ≥500 句中文语料
├── multimodal_samples.jsonl     # P0-D2: ≥200 条多模态标注
├── README.md                    # 数据说明（来源/格式/刷新方式）
└── sources.md                   # 数据源清单 + 许可证说明
```

## 四、依赖

```
P0-D1（中文语料采集）
    ↓
P0-D2（多模态标注合成）← 可并行
    ↓
P0-D3（管道集成）
    ↓
P0-D4（质量验证）
```

## 五、远期规划（Phase 2，超出本方案范围）

| 任务 | 内容 |
|------|------|
| 真实摄像头数据采集 | 用摄像头采集 1000+ 帧真实场景图像 |
| 真实麦克风数据采集 | 用麦克风录制 500+ 条环境音频片段 |
| 平行文本标注 | 为视觉/音频数据手工标注对应文本描述 |
| 触觉物理模拟 | 接入 MuJoCo/IsaacGym 生成真实物理触觉数据 |

## 六、交付物

| 文件 | 类型 |
|------|:----:|
| `scripts/collect_chinese_corpus.py` | 采集脚本 |
| `scripts/generate_multimodal_samples.py` | 生成脚本 |
| `data/corpus/chinese_corpus.txt` | 数据 |
| `data/corpus/multimodal_samples.jsonl` | 数据 |
| `tests/test_data_quality.py` | 质量测试 |

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*数据: chinese_corpus.txt 500句, multimodal_samples.jsonl 200条, 9/9质量测试通过*
