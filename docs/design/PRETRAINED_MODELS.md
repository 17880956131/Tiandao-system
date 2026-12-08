# 预训练模型引用声明

> **目的**：透明记录天道系统可能参考的开源预训练模型、其许可证与使用方式，避免"套壳/蒸馏"嫌疑。
> **生效日期**：2026-06-02
> **维护者**：天道系统开发团队

---

## 一、核心原则

| 原则 | 说明 |
|------|------|
| **默认不使用** | 系统启动时权重随机初始化，词汇表使用基础词表，不依赖任何外部模型 |
| **可选插件** | 预训练提取是 `pretrained_config.yaml` 中的可选项，默认 `enabled: false` |
| **仅作参考初始化** | 提取的信息（词表、配置参数统计、嵌入层初始化值）仅用于加速冷启动，不用于日常推理 |
| **实时学习为主** | 系统核心能力来自用户交互、经验积累、SNN/STDP 在线学习、遗传算法进化 |
| **不包含权重发布** | 最终发布的软件中不包含任何预训练模型的权重文件 |

---

## 二、可能引用的开源模型清单

以下模型仅在用户**手动启用**预训练提取功能后，系统可能从 Hugging Face Hub 或本地目录加载。所有模型均为公开可获取的开源模型。

### 2.1 语言模型（词汇表 / 嵌入初始化参考）

| 模型 | 组织 | 许可证 | 商业使用 | 蒸馏允许 | 使用范围 |
|------|------|--------|----------|----------|----------|
| BERT (bert-base-*) | Google | Apache 2.0 | ✅ | ✅ | 词表结构参考、嵌入维度参考 |
| RoBERTa | Meta | MIT | ✅ | ✅ | 子词分割算法参考 |
| GPT-2 | OpenAI | MIT | ✅ | ✅ | Transformer 层配置参考 |
| LLaMA 2 | Meta | Llama 2 Community | ✅(条件) | ✅ | 架构参数参考、词表初始化 |
| LLaMA 3 | Meta | Llama 3 Community | ✅(条件) | ✅ | 架构参数参考、词表初始化 |
| Mistral | Mistral AI | Apache 2.0 | ✅ | ✅ | 滑动窗口注意力参考 |
| Qwen2 | Alibaba | Apache 2.0 | ✅ | ✅ | 中文词表处理参考 |
| Gemma | Google | Gemma Terms | ✅(条件) | ✅ | 嵌入层初始化参考 |
| BLOOM | BigScience | RAIL v1.0 | ✅ | ✅ | 多语言词表结构参考 |
| Sentence-BERT (paraphrase-multilingual-MiniLM-L12-v2) | SBERT | Apache 2.0 | ✅ | ✅ | KG 实体语义向量编码 |

### 2.2 视觉模型（特征提取架构参考）

| 模型 | 组织 | 许可证 | 商业使用 | 蒸馏允许 | 使用范围 |
|------|------|--------|----------|----------|----------|
| ViT (vit-base-*) | Google | Apache 2.0 | ✅ | ✅ | 视觉编码器架构参考 |
| ResNet | Microsoft | MIT | ✅ | ✅ | CNN 特征提取层参考 |
| CLIP | OpenAI | MIT | ✅ | ✅ | 多模态对齐方式参考 |
| DINOv2 | Meta | Apache 2.0 | ✅ | ✅ | 自监督视觉特征参考 |
| YOLOv8n (yolov8n.pt) | Ultralytics | AGPL-3.0 | ✅(条件) | ✅ | 实时目标检测 + COCO 概念映射 |
| YOLOv8s (yolov8s.pt) | Ultralytics | AGPL-3.0 | ✅(条件) | ✅ | 更高精度的目标检测备选 |

> **注意**：YOLO 权重通过 `configs/common/weights/weight_registry.yaml` 管理，系统会自动搜索本地 `.pt` 文件或通过 ultralytics 自动下载。不使用完整 YOLO 输出作为教师信号——仅用检测到的类名作为概念种子输入认知波值学习器。

### 2.3 多模态模型（融合架构参考）

| 模型 | 组织 | 许可证 | 商业使用 | 蒸馏允许 | 使用范围 |
|------|------|--------|----------|----------|----------|
| SigLIP | Google | Apache 2.0 | ✅ | ✅ | 视觉-语言对齐参考 |
| BLIP-2 | Salesforce | BSD-3 | ✅ | ✅ | Q-Former 桥接架构参考 |
| LLaVA | UW/Microsoft | Apache 2.0 | ✅ | ✅ | 多模态投影层设计参考 |

### 2.4 模型文件格式（解析器参考）

| 格式 | 规范 | 许可证 | 用途 |
|------|------|--------|------|
| GGUF | llama.cpp 项目 | MIT | GGUF 格式解析器实现参考 |
| Safetensors | Hugging Face | Apache 2.0 | 权重存储格式解析参考 |

---

## 三、提取内容与使用方式

### 3.1 仅提取以下元信息与统计量

| 提取内容 | 源文件 | 数据类型 | 用途 | 发布包含 |
|----------|--------|----------|------|----------|
| 模型架构配置 | config.json | 参数键值对 | 确定层数/维度/激活函数 | ✅ |
| 词汇表 | vocab.txt / vocab.json / tokenizer.json | token→id 映射 | 初始化基础词表 | ✅ |
| 分词器元信息 | tokenizer_config.json / special_tokens_map.json | 特殊token/最大长度 | 对齐输入处理 | ✅ |
| BPE合并规则 | merges.txt | 合并规则列表 | 理解分词粒度 | ❌ |
| SentencePiece模型 | tokenizer.model / spiece.model | 子词规则 | 重建分词器 | ❌ |
| 生成配置 | generation_config.json | 温度/top_p/最大长度 | 语言解码器默认参数 | ✅ |
| 预处理参数 | preprocessor_config.json | 图像尺寸/均值/标准差 | 天网视觉预处理初始化 | ✅ |
| 训练元信息 | trainer_state.json / training_args.bin | 损失/超参数 | 遗传算法初始种群参考 | ❌ |
| 模型卡片 | README.md / LICENSE | 描述/许可证/引用 | 合规记录存入元数据 | ❌ |
| 权重统计 | *.bin / *.safetensors | 均值/方差/分布 | 初始化权重的先验分布 | ✅ |
| 权重完整值 | *.bin / *.safetensors | 浮点数组 | ❌ 不提取完整权重 | ❌ |

### 3.2 绝不包含在发布中的内容

| 禁止内容 | 原因 |
|----------|------|
| 完整的 `.bin` / `.pth` / `.safetensors` 权重文件 | 侵犯原模型知识产权 |
| 原模型的推理代码 | 仅参考，不复制 |
| 原模型的训练数据集 | 使用自己的实时交互数据 |
| 软标签蒸馏产物（如未获许可） | 遵守原模型许可证条款 |

---

## 四、许可证合规性说明

### 4.1 各许可证的主要义务与天道系统的遵守情况

| 许可证 | 主要义务 | 遵守方式 |
|--------|----------|----------|
| **Apache 2.0** | 保留版权声明、修改说明 | `PRETRAINED_MODELS.md` 记录所有引用；提取代码标注来源 |
| **MIT** | 保留版权声明 | `PRETRAINED_MODELS.md` 记录所有引用 |
| **BSD-3** | 保留版权声明、禁止背书 | `PRETRAINED_MODELS.md` 记录所有引用；不声称模型方背书 |
| **Llama Community** | 月活>700M 需申请 | 天道系统为个人开发工具，不达商业门槛 |
| **RAIL v1.0** | 禁止有害用途 | 天道系统内置 AutonomousSafetyProtocol 拒绝有害请求 |
| **Gemma Terms** | 遵守禁止用途清单 | 天道系统内置安全约束三件套 |

### 4.2 OpenAI 竞争条款规避

- ❌ 不使用 ChatGPT/GPT-4 API 输出来训练天道系统的模型
- ❌ 不将 OpenAI 模型的输出作为蒸馏的教师信号
- ✅ 天道系统完全通过用户真实交互和环境反馈学习
- ✅ 任何蒸馏仅使用 Apache 2.0 / MIT 等明确允许蒸馏的模型

---

## 五、可追溯性与审计

### 5.1 系统启动日志

系统在任何涉及预训练模型的启动阶段都会记录：

```
TiandaoOS x.y.z 启动 | realtime 模式
预训练提取: 关闭 — 实时自学习模式
```

如果用户手动启用了预训练功能：

```
TiandaoOS x.y.z 启动 | hybrid 模式
预训练提取: 已启用 (source=llama3/Meta/Llama 3 Community)
提取内容: vocab=128,000 tokens | embed_dim=4096 | layers=32
```

### 5.2 ExtractionProcessLog

每次提取操作都会在 `data/extraction/` 下保存审计日志：

```json
{
  "timestamp": "2026-06-02T10:30:00",
  "model_source": "bert-base-chinese",
  "license": "Apache 2.0",
  "extracted": ["vocab", "config", "embeddings_stats"],
  "explicitly_not_extracted": ["weights", "training_data", "inference_code"],
  "user_initiated": true
}
```

---

## 六、如何添加新的参考模型

如果你计划参考新的开源模型，请：

1. 在本文件的 2.1-2.4 节中记录该模型的名称、组织、许可证
2. 确认该模型的许可证允许提取元信息/配置
3. 确认该模型的使用条款不禁止将参数用于参考初始化
4. 在 `unified_vocabulary_manager.py` 的 `LicenseTier` 中确认对应分级
5. 提交 PR 时附带许可证合规性审查

---

## 七、结论

| 问题 | 答案 |
|------|------|
| 天道系统是否"套壳"其他模型？ | **否**。系统完全本地独立运行，不调用任何外部 API |
| 天道系统是否"蒸馏"了其他模型？ | **否（默认）**。预训练提取默认关闭；如启用，仅提取元信息作为可选初始化参考 |
| 天道系统是否遵守开源许可证？ | **是**。仅引用 Apache 2.0 / MIT 等宽松许可证的模型，并遵守其条款 |
| 是否有独立的知识来源？ | **是**。核心知识来自实时交互、SNN/STDP 学习、遗传算法进化、认知矩阵世界建模 |

---

*最后更新: 2026-06-05 | 版本: 1.1.0*
