# P246 分层JEPA世界模型脑区接入专项文档 — 十三区统一计算图

> 状态：✅ 已完成（2026-09-12）
> 前置：P245（多模态融合，十二区）、P241（JEPAEncoder 表示区）、
> P239-P244（Mixin 模式与注册契约）、P145/P168、杨立昆 JEPA 架构

## 一、背景

`brain_trainable_components.yaml` 世界模型区除 JEPAEncoder（P241 已接，
表示区）外，还有 **HierarchicalJEPAWorldModel**（分层 JEPA：编码 + 预测 +
能量 + 对比，`hierarchical/world/model.py`）——负责"用动作预测环境下一步
状态"的**预测区**，与表示区互补成闭环。无 P145 协议，未进统一训练图。

## 二、设计

### 2.1 HierarchicalJEPAWorldModelTrainableMixin（新增，
`hierarchical/world/jepa_world_model_trainable_mixin.py`）

- `get_component_name` → `jepa_hierarchical_world_model`
  （避开 P241 已占用的 `jepa_world_model` 注册名）
- `train_step`：**标准 JEPA 自监督**（不自 backward）
  ```
  z_t        = encoder(visual_obs)                当前观测 → 抽象表示
  z_t1_pred  = predictor(z_t, action)             预测下一时刻表示
  z_t1_target = encoder(next_obs).detach()        真实下一帧编码（stop-grad）
  L = w_p·MSE(z_t1_pred, z_t1_target)             预测损失
    + w_e·mean(energy(z_t, action, pred))         能量最小化
    + w_c·对比一致性（批内相似度 → 单位阵）       表示空间结构
  ```
- batch：`visual_obs`（必需）+ `visual_obs_next`/`action`（可选；
  缺省退化自预测 = 当前帧 + 小噪声）
- `register_as_trainable_component`：幂等注册

### 2.2 接线（hierarchical/world/model.py，2 处小改）

- 继承加 Mixin；`__init__` 设注册名

## 三、验证

### 3.1 十三区联合训练（随机输入）

注册表 13 区齐全；**十三区全部梯度生效**（分层 JEPA 42 参数）；
但联合 loss 尾段上涨——根因：`visual_obs_next` 为**随机噪声**，
JEPA 预测目标不可预测（数据问题，非机制问题，与 P241 随机输入反弹同源）。

### 3.2 JEPA 单区收敛验证（时序关联输入）

构造 `next = base + 小扰动`（可预测的时序关联输入），8 步：

| 项 | 结果 |
|----|------|
| JEPA 损失 | **0.145→0.034**（8 步单调下降） |
| 验证结论 | 预测-能量-对比机制**收敛有效**；随机输入下不收敛属预期 |

**工程结论**：接入真实数据时，`visual_obs_next` 必须来自**视频/传感器
连续帧**（时间相邻观测），JEPA 才获得可学习目标——这印证了"真实数据
装配链路"（视频解复用 → 相邻帧对）的必要性。

## 四、质量与治理

- 架构审查：CRITICAL=0
- P145：无独立训练器/脚本；经引擎统一入口与统一 backward
- P168：适配为独立 Mixin（~120 行），主类仅加继承 + 1 属性
- 零回归：forward/predict_sequence/sample 旧接口不变

## 五、后续（剩余脑区）

继续同模式，剩余：
- **SpikingCNN**（`snn/architectures/spiking_cnn.py:122`，卷积尖峰网络；
  旧 train_step/train_sensory_step 自带 backward，需治理）
- **TTTVisualPerceptionEncoder**（numpy 实现，需先 torch 化专项——遗留）

已接 13 区。全部接入后 `train_joint_step` 即达成"22 脑区统一损失函数"
全脑训练。

## 六、关联文件

| 文件 | 说明 |
|------|------|
| `src/common/L4_1_models/cognitive/jepa/world_model/hierarchical/world/jepa_world_model_trainable_mixin.py` | **新增**：JEPA 世界模型协议 Mixin |
| `src/common/L4_1_models/cognitive/jepa/world_model/hierarchical/world/model.py` | 继承 Mixin + 注册名（2 处） |
| `docs/validation/P241_世界模型脑区JEPA接入专项文档.md` | 前置：JEPAEncoder 表示区 |
| `docs/validation/P245_多模态融合矩阵脑区接入专项文档.md` | 前置：十二区模式 |
| `configs/brain_trainable_components.yaml` | 脑区清单（既有） |
