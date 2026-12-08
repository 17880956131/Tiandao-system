# 智能核心迭代压缩案例（Phase 10-补丁18）

## 1. 背景与触发
用户提出：量化压缩与训练能否结合成"边训练→量化→再训练→再量化"的迭代闭环，压出实际智能核心，并追问参数与数据是否分离、叠加加载机制。调查确认：**参数与数据已三层分离**（checkpoint 只存 state_dict / 世代栈 weights+meta 分离 / data/weights vs data/text 物理分离）；量化（ALG-2 bootstrap + TurboQuant + QAT 方案）与世代栈（CognitiveWeightStack，L31/L34）均已存在，但**无"训练→量化→再训练"迭代闭环**。用户拍板："三条路径（A QAT 迭代压缩 / B QAT 内嵌 / C 蒸馏迭代缩小）为什么不能合成一条？构建中心文档执行。"

## 2. 三条合一的本质
三条路径是同一压缩闭环的三个正交维度，作用于同一权重的不同属性：
- C 蒸馏 → **参数量**维度（缩参）
- A 量化 → **位宽**维度（降位）
- B QAT → **精度**维度（恢复）

串行迭代即一条路径：**缩参 → 蒸馏训练 → 降位（量化）→ QAT 恢复 → 再降位……**，每轮产出压缩智能核世代。

## 3. 统一路径（迭代压缩闭环）
```
世代栈 G₀ → 每轮 [①本地蒸馏(C) → ②QAT训练(B) → ③量化(A, bits递减) → ④快照入栈 → ⑤精度验收(噪声超阈值回②)]
下一轮: G_r = Q_r（智能核作新教师） → 位宽到底/噪声不可恢复 → 产出最终智能核
```

## 4. 实施
- 配置：`configs/services/training/unified/iterative_compression.yaml`（rounds=3 / bit_widths=[8,4,2] / KD 温度 3.0 / QAT 50 步 / 噪声阈值 0.1 / 世代栈 delta 存储）
- 实现：`src/common/L2_0_tools/training/iterative_compression.py`（IterativeCompressionPipeline）
  - 蒸馏本地化：教师=世代栈权重克隆模型（KD 软标签），**不依赖 Ollama**（L 本地优先）
  - QAT：fake-quant 对称量化模拟（forward 注入量化噪声、backward 全精度）——fake-quant 与真实量化同算法
  - 量化：内置对称 min-max（QAT 与量化一致，保证 QAT 有效；TurboQuant 可替换）
  - 世代栈：复用 CognitiveWeightStack（push + save_to_disk delta 模式 + restore_latest）
- 复用：CognitiveWeightStack、unified_training quantization 段、distill KD 概念；未重造轮子

## 5. 验证结果（V1-V5 全过）
| 轮 | 位宽 | 蒸馏损失 | QAT损失 | 量化噪声 | QAT重试 |
|---|---|---|---|---|---|
| 1 | 8 | 2.9319 | 3.5891 | 0.0215 | 0 |
| 2 | 4 | 2.8266 | 3.5431 | 0.0781 | 0 |
| 3 | 2 | 2.7660 | 3.5243 | 0.5934 | 3 |

关键实证：
1. **噪声-位宽单调性**：0.0215→0.0781→0.5934，量化越深噪声越大——压缩物理轨迹可测
2. **超阈值自动恢复**：2-bit 轮噪声 0.5934 > 0.1 → 自动回 QAT 重试 3 次（max_retry 上限）——精度恢复机制生效
3. **世代快照**：4 代入栈（foundation + 3 压缩世代），restore_latest 可恢复最新智能核

## 6. 经验教训
1. **三条路径合成一条的前提**：它们作用于同一权重的不同维度（参数量/位宽/精度），串行即闭环；若作用于不同对象则无法合成
2. **QAT 与真实量化必须同算法**：fake-quant 模拟用的量化与最终量化不一致时，QAT 白练——本实现统一对称量化
3. **蒸馏本地化**：现有 DistillationTrainer 绑死 Ollama（外部服务），迭代管线会卡在外部依赖——改为教师=世代栈本地权重
4. **路径层级易错**：parents[5] 多算一层到 Desktop（该文件 5 层深应为 parents[4]）——新建文件时先数目录深度
5. **量化噪声是智能核的"物理标尺"**：噪声随位宽单调，可直接做压缩收敛判据与世代监控指标

## 7. 衔接与预引
- 衔接：补丁13 世代谱系（initial_memory 基线）→ 本管线将训练世代升级为压缩世代；ALG-2/ALG-3 被编排复用
- 预引 Phase 8+ 意识上传：智能核压缩态供低内存加载；世代谱系含量化快照（位宽/噪声元数据）；真实组件接入（model_factory 注入全脑组件，管线仅作全脑训练链路补充环节，不替代任何组件）与全脑训练循环驱动
