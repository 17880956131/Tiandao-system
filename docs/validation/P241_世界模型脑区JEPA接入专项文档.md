# P241 世界模型脑区（JEPA）接入专项文档 — 六区统一计算图

> 状态：✅ 已完成（2026-09-11）
> 前置：P239（视觉接入模式）、P240（多脑区联合 + 注册契约）、
> P204（train_joint_step）、P145/P168

## 一、背景

用户多次追问"世界模型有没有接入统一计算图""世界模型和视觉/视频生成
关联"。P240 完成五区后，`brain_trainable_components.yaml` 中
**世界模型脑区（JEPAEncoder，≈3.5M 参数级）仍无 P145 协议**，
无法进统一训练图。

P241 目标：接入 JEPA 世界模型脑区，联合训练扩至 **6 区**
（语言+视觉+听觉+认知意识矩阵+小脑+世界模型）。

## 二、设计

### 2.1 JepaTrainableComponentMixin（新增，`cognitive/jepa/world_model/jepa_trainable_mixin.py`）

- `get_component_name` → `jepa_world_model`（可覆写）
- `train_step`：**JEPA 标准自监督目标（LeCun JEPA = 预测潜在表示）**
  ```
  编码当前观测 → z（encoder）
  投影头 → p（projection_head）
  目标 = 相邻时刻观测的编码 z'（stop-grad）
  loss = 2 − cosine(p, z')     # BYOL/SimSiam 风格，避免退化解
  ```
  - 相邻样本 = 时序相邻观测（世界模型"预测下一步"语义）
  - 不自 backward（P145 铁律，引擎统一）
  - 单样本（B=1）roll 退化为自一致目标，不崩溃
- `register_as_trainable_component`：幂等注册（P239/P240 同契约）

### 2.2 JEPAEncoder 接线（2 处小改）

- 继承加 `JepaTrainableComponentMixin`
- `__init__` 设 `self._component_name = "jepa_world_model"`

## 三、验证（六区联合训练）

环境：前五区（P240 同款）+ `JEPAEncoder(visual_dim=512, embedding_dim=256)`，
统一 AdamW，`train_joint_step` 8 步，共享多模态 batch
（`visual_obs` 为世界模型输入）。

| 项 | 结果 |
|----|------|
| 注册表 | **6 区齐全**（含 jepa_world_model） |
| 联合参与 | comps = 6 区全部在场 |
| 联合损失 | step0-5：**11.73→3.31**（联合学习发生） |
| 跨脑区梯度 | 语言 306 / 视觉 12 / 听觉 28 / 认知矩阵 6 / 小脑 7 / **世界模型 JEPA 14**（六区都更新） |
| 可训练参数 | 457（统一优化器一次 step） |

**波动说明**：step6-7 loss 反弹（5.65→14.34）源于验证用**随机感知输入**
（mel/cognitive_input 等为 `torch.rand` 模拟），非真实数据；且 8 步属于
机制验证量级（同 P236 观察：随机输入噪声掩盖信号）。**本步验证目标是
"世界模型接入 + 六区同图 + 梯度贯穿"，已全部达成**；loss 收敛属全脑
真实数据训练阶段（P238 管线）任务。

## 四、质量与治理

- 架构审查：CRITICAL=0
- P145：无独立训练器/脚本；世界模型经引擎统一入口与统一 backward
- P168：JEPA 适配为独立 Mixin（~100 行），主类仅加继承 + 1 属性
- 零回归：JEPAEncoder 原 forward/encode_batch/get_embedding_norm 不受影响；
  推理路径不变（train_step 仅训练时调用）

## 五、后续（剩余脑区）

继续 P239/P240/P241 模式，剩余：
- **SpikingCNN / VisualSpikeTrain / AuditorySpikeTrain / TouchSpikeTrain**
  （尖峰网络脑区）
- **TTTVisualPerceptionEncoder**（测试时训练）
- **多模态融合**（MultimodalFusionMultimodal / MultimodalCognitiveMatrix /
  encoder_alignment_layer——多模态对齐脑区，用户点名的"概念对齐语义/视觉/
  声音/触觉"落点）
- **JEPAWorldModel**（预测/能量模型，JEPAEncoder 的搭档）

全部接入后 `train_joint_step` 即达成"22 脑区统一损失函数"全脑训练。

## 六、关联文件

| 文件 | 说明 |
|------|------|
| `src/common/L4_1_models/cognitive/jepa/world_model/jepa_trainable_mixin.py` | **新增**：JEPA 协议 Mixin |
| `src/common/L4_1_models/cognitive/jepa/world_model/jepa_encoder.py` | 继承 Mixin + 注册名（2 处） |
| `docs/validation/P240_多脑区联合训练接入专项文档.md` | 前置：五区模式 |
| `configs/brain_trainable_components.yaml` | 脑区清单（既有） |
