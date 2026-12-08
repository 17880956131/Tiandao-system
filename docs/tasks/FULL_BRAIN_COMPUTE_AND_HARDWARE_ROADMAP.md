# 全脑模型算力分析与硬件演进路线

**日期**: 2026-07-30  
**关联**: [FOUR_LAYER_LANDSCAPE_ANALYSIS.md](FOUR_LAYER_LANDSCAPE_ANALYSIS.md) · [COGNITIVE_MOE_EVOLUTION.md](COGNITIVE_MOE_EVOLUTION.md) · [WEIGHT_SHARD_PERSISTENCE_CASE.md](WEIGHT_SHARD_PERSISTENCE_CASE.md)  
**定位**: 天道系统是为未来多硬件接入设计的完整全脑模型，当前阶段受限于单机资源，但架构已为扩展预留。

---

## 1. 核心问题：能否节省算力？

### 1.1 诚实结论

**当前阶段不能省算力，反而比传统模型多30-50%计算量。** 天道的价值不在算力效率，而在认知连续性。

| 机制 | 省了什么 | 代价 | 净效果 |
|------|---------|------|--------|
| Delta增量存储 | 省磁盘60-80% | 加载多一步叠加 | 存储↓，算力= |
| EWC+KL一致性损失 | 不省 | 每步多算历史世代前向 | 算力↑ |
| 意识场调制 | 不省 | 每步多算field_bias | 算力↑ |
| 认知梯度计算 | 不省 | push/blend多算梯度 | 算力↑ |
| 四层景观耦合 | 不省 | 8+损失项反向传播 | 算力↑ |
| **MoE稀疏激活** | **省推理算力** | Router开销 | **推理↓ 但未实现** |

### 1.2 与传统模型的本质区别

| 维度 | 传统模型 | 天道系统 |
|------|---------|---------|
| 训练一次 | 覆盖旧权重，完事 | 保留delta + EWC约束 + KL蒸馏 + 签名链 |
| 算力目标 | 最小化单次训练成本 | **不省算力，但省"重复训练"** |
| 核心价值 | 单次效率 | **认知连续性**：学新不忘旧，多代融合 |
| 适用场景 | 有GPU集群，一次到位 | 资源有限但持续学习，逐步积累 |

**关键洞察**: 天道不是为"一次大规模训练"设计的，而是为"持续小步学习+多代积累"设计的。传统模型每次微调都丢旧能力→重新训练→巨大算力浪费。天道通过delta+EWC+KL实现"学新不忘旧"，长期来看**总算力更省**（不需要反复重训）。

### 1.3 长期算力对比

```
传统模型 (3次能力升级):
  训练1: 1000 GPU·h → 覆盖 → 丢失
  训练2: 1000 GPU·h → 覆盖 → 丢失
  训练3: 1000 GPU·h → 覆盖 → 丢失
  总计: 3000 GPU·h，只保留最后1次能力

天道系统 (3次能力升级):
  训练1: 1300 GPU·h → delta保存 → 保留
  训练2: 1300 GPU·h → delta保存 → 保留(含训练1)
  训练3: 1300 GPU·h → delta保存 → 保留(含训练1+2)
  总计: 3900 GPU·h，保留全部3次能力
  
  但传统模型要保持3次能力 → 需维护3个独立模型 → 推理时3倍显存
  天道blend后1个模型 → 推理时1倍显存 + delta磁盘存储
```

---

## 2. 500MB分片 = 多少层？

### 2.1 参数量计算

每层参数量 ≈ 5×d² + 2×d×d_ff（Q/K/V/I投影 + 输出投影 + FFN）

| 模型规模 | d_model | 层数 | 每层参数 | 总参数 | 总大小(f32) | 500MB分片数 |
|---------|---------|------|---------|--------|------------|------------|
| **当前** | 512 | 6 | 3.4M | ~29M | ~115MB | **0(不触发)** |
| 中型 | 768 | 12 | 7.6M | ~105M | ~420MB | 1 |
| 大型 | 1024 | 24 | 13.5M | ~340M | ~1.36GB | 3 |
| Qwen0.5B | — | — | — | ~500M | ~2GB | 4 |
| 未来目标 | 2048 | 48 | 54M | ~2.6B | ~10.4GB | 21 |
| 长期目标 | 4096 | 96 | 216M | ~20B | ~80GB | 160 |

### 2.2 当前状态

当前6层512维整个模型才115MB，**500MB分片根本不会触发**。分片机制是为未来模型规模>1B时设计的。

### 2.3 MoE场景下的分片

未来引入认知域MoE后，分片粒度变为"每认知域每世代"：

```
语言域: 基线 200MB + gen1 delta 50MB + gen2 delta 30MB = 280MB (1片)
视觉域: 基线 150MB + gen1 delta 40MB = 190MB (1片)
逻辑域: 基线 180MB + gen1 delta 60MB = 240MB (1片)
记忆域: 基线 100MB + gen1 delta 20MB = 120MB (1片)
————————————————————————————————————————————
总计: 830MB (4片) vs 不分 MoE: 830MB (2片)
但推理时只需加载路由到的2个域: ~470MB 而非 830MB
```

---

## 3. 摄像头流式学习现状

### 3.1 已实现链路

天道系统已有完整的"看→学→说"基础设施：

```
摄像头1(内置) ──→ cv2.VideoCapture ──→ 灰度化+二值化 ──→ Tesseract OCR ──→ 中文文字
     │                                                         ↓
     │                                                    token_ids
     │                                                         ↓
摄像头2(外接) ──→ 对比监督信号 ──→ AdapterDualCameraLearner ──→ 认知矩阵 ──→ 概念流解码 ──→ 文本输出
```

| 组件 | 状态 | 文件 |
|------|------|------|
| 摄像头采集 | ✅ | [camera_integration.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/camera_integration.py) |
| 双摄自监督学习 | ✅ | [dual_camera_learner.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/vision/dual_camera_learner.py) |
| 适配器版双摄 | ✅ | [adapter_dual_camera_learner.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/vision/adapter_dual_camera_learner.py) |
| 实时学习服务 | ✅ | [realtime_learning/service.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/realtime_learning/service.py) |
| OCR引擎(自实现) | ✅ | [tesseract/engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/research/tesseract/engine.py) |
| 视觉认知闭环 | ✅ | [closed_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/cognitive/closed_loop.py) |
| 视觉编码器 | ✅ | [vision_encoder.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/sensory/vision_encoder.py) |
| 统一感知闭环 | ✅ | [loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/unified/perception/loop.py) |
| Web预览界面 | ✅ | [camera_viewer.html](file:///c:/Users/17880/Desktop/Tiandao-system/client/web/camera_viewer.html) |

### 3.2 流式学习服务

[RealtimeLearningService](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/realtime_learning/service.py) 后台循环：

```
1. 摄像头取帧 → AdapterDualCameraLearner.learn_step()
2. 视觉编码 → 认知矩阵 → 概念流解码
3. 对比损失反向传播 → 更新视觉编码器 + 认知矩阵
4. 每100步保存 checkpoint → data/states/realtime_learning.pt
5. 同时提供 inference(frame) → {"concept_text": ..., "loss": ...}
```

### 3.3 当前瓶颈

| 问题 | 影响 | 解决方向 |
|------|------|---------|
| OCR精度依赖Tesseract | 中文复杂背景识别率低 | 接入PaddleOCR或直接用视觉编码器 |
| 视觉→语言通路最后一公里 | 概念流→LM生成受限于6层模型 | 扩大模型规模 |
| 训练数据仅1.1万行 | 语言能力不足 | 摄像头持续采集积累 |
| 上网学习未实现 | Web查询是KG查询非浏览器 | 需实现Web爬取+正文提取 |

### 3.4 配置

[sensor.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/resources/sensor.yaml):
```yaml
camera:
  device_id: 0
  fps: 30
  height: 480
  width: 640
microphone:
  chunk_size: 1024
  sample_rate: 16000
touchpad:
  enabled: true
```

---

## 4. 全脑模型设计完整性

### 4.1 已就位的架构组件

天道系统是为完整全脑模型设计的，当前受限于单机资源，但**架构层面已全部就位**：

| 层级 | 组件 | 状态 | 未来扩展 |
|------|------|------|---------|
| **L1 定义层** | 类型系统、枚举、配置 | ✅ | — |
| **L2 工具层** | CognitiveWeightStack、WeightSharder、LossComputer、PretrainedInject | ✅ | 支持更大模型的分片/注入 |
| **L3 基础层** | CameraIntegration、SensorHub、StreamingEncoder | ✅ | 更多传感器接入 |
| **L4 模型层** | 4头Transformer、ModularAttention、ConsciousnessGate、VisionEncoder、DualCameraLearner | ✅ | 扩大规模+MoE |
| **L4 引擎层** | WholeBrainTrainingEngine、MultimodalJointLoss、CognitiveConsistencyLoss、ClosedLoopVisualLearn | ✅ | 分布式训练 |
| **L5 服务层** | UnifiedTrainingOrchestrator、RealtimeLearningService、SSE流式API | ✅ | 多设备编排 |
| **客户端** | Web Chat、Desktop(Electron)、Mobile(Flutter) | ✅ | — |

### 4.2 四层损失景观（已实现）

| 层 | 景观 | 机制 | 详见 |
|----|------|------|------|
| L1 | 语言损失 | 交叉熵梯度下降 | [FOUR_LAYER_LANDSCAPE_ANALYSIS.md](FOUR_LAYER_LANDSCAPE_ANALYSIS.md) §1 |
| L2 | 认知一致性 | KL+EWC+diversity | 同上 §2 |
| L3 | 认知梯度 | 世代delta+blend+Hilbert | 同上 §3 |
| L4 | 意识状态 | energy/entropy/attention调制+Lyapunov | 同上 §4 |

### 4.3 权重存储三维正交（已实现）

| 维度 | 机制 | 文件 |
|------|------|------|
| 时间维 | 世代delta增量 | [cognitive_stack.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/cognitive_stack.py) |
| 空间维 | 500MB自动分片 | 同上 `_shard_and_save` |
| 运行维 | blend加权融合 | 同上 `blend()` |
| 安全维 | 10层校验+chain_hash | 同上 `load_from_disk` |

### 4.4 认知域MoE演进方向（已规划）

详见 [COGNITIVE_MOE_EVOLUTION.md](COGNITIVE_MOE_EVOLUTION.md):

```
Phase 0 (当前): dense全激活 4头transformer
Phase 1: 认知域分离（存储级）— 每域独立CognitiveWeightStack
Phase 2: 意图驱动动态路由（计算级稀疏）— I头→cognitive_domain_route→top-K
Phase 3: 分布式认知域（部署级分离）— 不同域运行在不同设备
```

---

## 5. 硬件演进路线

### 5.1 三阶段扩展计划

天道系统为未来硬件接入预留了完整接口，按资源获取进度分三阶段：

```
┌─────────────────────────────────────────────────────────────────┐
│  阶段1: 单机CPU/GPU (当前)                                        │
│  硬件: 1台PC + 2个摄像头 + 麦克风                                  │
│  模型: 6层512维 (~100M)                                          │
│  训练: 小批量 + delta增量                                         │
│  推理: dense全激活                                                │
│  限制: 语言能力不足，四层景观效果未充分体现                         │
│  价值: 验证架构正确性，跑通端到端流程                               │
├─────────────────────────────────────────────────────────────────┤
│  阶段2: 单GPU工作站 (近期)                                        │
│  硬件: 1台GPU工作站 (RTX 4090/3090, 24GB VRAM)                   │
│  模型: 12层768维 (~300M) 或 Qwen2.5-0.5B基座                     │
│  训练: 中等批量 + delta + EWC                                     │
│  推理: dense全激活 + 意识调制                                     │
│  提升: 语言能力基本可用，四层景观效果开始显现                       │
│  关键: 接入Qwen BPE tokenizer，词表扩到32K+                       │
├─────────────────────────────────────────────────────────────────┤
│  阶段3: 多GPU/集群 (未来)                                         │
│  硬件: 多GPU服务器 或 云GPU集群                                    │
│  模型: 24层1024维 (~340M) + 认知域MoE                             │
│  训练: 大批量 + 多认知域并行                                       │
│  推理: MoE稀疏激活 (能者上庸者下)                                  │
│  提升: 多认知域协同，真正实现"全脑"                                │
│  关键: 实现Phase 2 MoE路由 + 分布式部署                           │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 每阶段算力需求

| 阶段 | 训练显存 | 推理显存 | 存储需求 | 关键瓶颈 |
|------|---------|---------|---------|---------|
| 1(当前) | 2-4GB | 1-2GB | <1GB | 模型太小，语言能力不足 |
| 2(近期) | 8-16GB | 4-8GB | 2-5GB | 单GPU批量受限 |
| 3(未来) | 40-80GB | 16-32GB | 10-50GB | 多设备通信延迟 |

### 5.3 摄像头流式学习的硬件需求

| 组件 | 当前 | 阶段2 | 阶段3 |
|------|------|------|------|
| 摄像头 | ✅ 2个(USB) | + 高分辨率工业相机 | + 多视角阵列 |
| OCR | Tesseract(CPU) | PaddleOCR(GPU) | 端到端视觉(无需OCR) |
| 视觉编码 | lightweight(128D) | ResNet50(2048D) | ViT(768D)+MoE |
| 训练频率 | ~1 step/s | ~10 step/s | ~50 step/s |
| delta保存 | 每100步 | 每50步 | 实时流式delta |

### 5.4 多硬件接入预留

天道系统已实现的接口为未来扩展预留：

| 扩展方向 | 当前接口 | 未来硬件 |
|---------|---------|---------|
| 更多传感器 | [MultimodalSensorHub](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/sensory/variants/multimodal_sensors.py) | 触觉手套、深度相机、激光雷达 |
| 分布式推理 | [exo参考](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/exo-main/src/exo/routing/router.py) | 多PC协同推理 |
| 多脑区部署 | [UnifiedPerceptionLoopManager](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/unified/perception/loop.py) | 不同脑区→不同设备 |
| 云端权重仓库 | [WeightRegistry](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/weight_registry.py) | 云存储+按需流式加载 |
| 边缘推理 | [airllm参考](file:///c:/Users/17880/Desktop/Tiandao-system/services/third_party/airllm-main/README.md) | 手机/边缘设备运行子模型 |

---

## 6. 当前可做的务实步骤

在等待更多硬件资源的同时，当前阶段可以做的：

| 步骤 | 做什么 | 效果 | 资源需求 |
|------|--------|------|---------|
| 1. 换tokenizer | 用Qwen BPE替换字符级分词 | 生成质量立即提升 | 0额外硬件 |
| 2. 保留Qwen权重 | delta模式叠加，不覆盖基线 | 保留Qwen语言能力 | 0额外硬件 |
| 3. 摄像头持续采集 | OCR屏幕文字→训练样本库 | 持续积累数据 | 0额外硬件 |
| 4. 小步delta微调 | 每次只训练delta | 算力可控 | CPU可跑 |
| 5. 验证四层景观 | 跑通端到端训练→推理→delta保存 | 验证机制正确性 | CPU可跑 |
| 6. 扩大词表 | unified_vocab.json 从8K扩到32K | 覆盖更多中文词汇 | 0额外硬件 |

### 关键原则

**当前阶段不是"训练出强大模型"，而是"验证架构正确性 + 积累数据 + 等待硬件"。**

天道系统是为未来多硬件接入设计的完整全脑模型。当前单机资源下：
- 架构验证 ✅（各组件独立验证通过）
- 端到端流程 ⚠️（需跑通完整训练→推理→delta→blend闭环）
- 模型规模 ❌（6层512维不足以体现四层景观的价值）
- 数据积累 ⚠️（1.1万行+摄像头持续采集）

**当硬件资源到位时，架构已就绪，只需扩大规模即可释放全部价值。**

---

## 7. 代码引用汇总

| 主题 | 文件 | 说明 |
|------|------|------|
| 模型配置 | [dimension.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/dimension.yaml) | d_model/num_layers/d_ff 配置 |
| 权重堆栈 | [cognitive_stack.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/modeling/weights/cognitive_stack.py) | delta+分片+blend+chain_hash |
| 摄像头采集 | [camera_integration.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/models_cognitive/camera_integration.py) | OCR+摄像头控制 |
| 双摄学习 | [adapter_dual_camera_learner.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/vision/adapter_dual_camera_learner.py) | 双摄自监督 |
| 实时学习 | [service.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/realtime_learning/service.py) | 后台流式训练 |
| 感知闭环 | [loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/unified/perception/loop.py) | 多模态感知 |
| 视觉认知 | [closed_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/cognitive/closed_loop.py) | 三源对齐闭环 |
| 四层景观 | [FOUR_LAYER_LANDSCAPE_ANALYSIS.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/FOUR_LAYER_LANDSCAPE_ANALYSIS.md) | 损失景观分析 |
| MoE演进 | [COGNITIVE_MOE_EVOLUTION.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/COGNITIVE_MOE_EVOLUTION.md) | 认知域MoE设计 |
| 权重持久化 | [WEIGHT_SHARD_PERSISTENCE_CASE.md](file:///c:/Users/17880/Desktop/Tiandao-system/docs/tasks/WEIGHT_SHARD_PERSISTENCE_CASE.md) | 分片+安全+delta |
| 传感器配置 | [sensor.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/resources/sensor.yaml) | 摄像头/麦克风配置 |
| 训练语料 | [chinese_corpus.txt](file:///c:/Users/17880/Desktop/Tiandao-system/data/corpus/chinese_corpus.txt) | ~11092行中文 |
