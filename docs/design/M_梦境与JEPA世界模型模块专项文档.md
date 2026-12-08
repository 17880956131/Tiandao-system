# 梦境系统与 JEPA 世界模型模块专项文档

> 状态：🟢 已文档化（模块已实现并通过 P45/P47 算法验证）
> 日期：2026-08-11（文档补齐，对账表 🟡→🟢）
> 代码位置：`src/common/L4_1_models/dream/core.py <!-- 死路径治理核查 -->`（梦境）+ `src/common/L3_0_base/base/world/model.py`（JEPA 世界模型，`L4_1_models/jepa` 为其重导出）
> 关联：P45 未验证算法验证（R5 JEPA 壳修复）、P47 冒烟级算法验证（V12 JEPA 组）

---

# 一、梦境系统（DreamCoreMixin）

## 1.1 设计原理

模拟睡眠-做梦的记忆巩固机制：
- **睡眠阶段机**：awake → NREM → REM ↔ NREM 循环（`dream_interval` 秒一跳）；
- **梦境内容生成**：在记忆拓扑（dream_topology）中随机取位置 → `navigate` 取内容向量；
- **可训练编码器**：梦境内容 → 稠密向量（`_dream_encoder`）→ 解码重建（`_dream_decoder`）+ 睡眠阶段预测（`_sleep_predictor`）——梦的内容本身可学习；
- **记忆巩固**：`consolidate_memory` 对近期记忆加权强化（模拟睡眠期记忆回放）。

## 1.2 代码结构

| 成员 | 说明 |
|---|---|
| `init_dream(topology_dims=128, topology_res=64)` | 初始化拓扑 + 可训练组件（encoder/decoder/stage_predictor/stage_embeddings） |
| `forward(x)` | 可微编码→解码重建 |
| `train_step(dream_content, sleep_stage, optimizer)` | 训练步：重建 MSE + 阶段预测 CE（0.1 权重） |
| `start_sleep()/stop_sleep()` | 睡眠状态切换 |
| `dream_cycle()` | 梦境循环：按间隔切换阶段 + 拓扑取内容，记录 dream_sequence（最多 50 条） |
| `consolidate_memory(memories)` | 记忆巩固（近期 10 条加权） |
| `get_dream_status()` | 状态查询 |

## 1.3 使用方法

```python
from common.L4_1_models.dream.core import DreamCoreMixin

dream = DreamCoreMixin()
dream.init_dream(topology_dims=128, topology_res=64)
dream.start_sleep()
dream.dream_cycle()                     # 首次可能未达 dream_interval（300s）
# 训练梦境编码（内容重建 + 阶段预测）
dream.train_step(dream_content_tensor, "REM")
# 记忆巩固
dream.consolidate_memory(recent_memories)
print(dream.get_dream_status())
```

## 1.4 验证状态
- 拓扑加载 L8 兜底（`get_dream_class("dream_topology")` 失败 → None，不 crash）；
- 梦境序列与记忆巩固为 numpy/规则实现，可训练部分（encoder/decoder）走反向传播。

---

# 二、JEPA 世界模型（BaseWorldModel）

## 2.1 设计原理

**JEPA（Joint Embedding Predictive Architecture）**——世界模型联合嵌入预测：
- 观测（图像）经卷积编码器 → 潜在状态（latent）；
- 动态预测器（MLP）从 latent_t 预测 latent_{t+1}——在**表示空间**做预测（无需重建像素，比 VAE 预测更抽象）；
- 训练目标：预测的下一潜在状态与真实编码的下一潜在状态对齐（MSE）。

## 2.2 代码结构

| 成员 | 说明 |
|---|---|
| `__init__(config/latent_dim/hidden_dim/device/lr/dynamics_hidden_layers)` | 构造：卷积编码器 + MLP 动态预测器 + Adam 优化器 |
| `_build_encoder(latent_dim)` | 标准卷积编码器（3→32→64→64，AdaptiveAvgPool2d 适应任意尺寸）；子类可覆盖 |
| `encode(observation_np)` | 观测 (H,W,C)/(B,H,W,C) → latent 张量 |
| `predict_dynamics(latent)` | latent_t → 预测 latent_{t+1} |
| `step(observation, **kwargs)` | 世界模型单步更新（子类实现） |
| `train_step(observation_sequence)` | 观测序列训练：编码 + 动态预测 + MSE |

## 2.3 使用方法

```python
from common.L3_0_base.base.world.model import BaseWorldModel, WorldModelConfig

wm = BaseWorldModel(latent_dim=128, hidden_dim=256, device="cpu", learning_rate=1e-4)
obs = np.random.randn(64, 64, 3)          # 一帧观测
z = wm.encode(obs)                        # (128,) 潜在状态
z_next_pred = wm.predict_dynamics(z)      # 预测下一潜在状态
# 训练：喂观测序列
loss = wm.train_step([obs, obs2, obs3])
```

## 2.4 验证状态
- **P45-R5**：修复 `create_world_model` 导入不存在的 `JepaTaskType` 枚举 → ImportError（真实缺陷修复）；
- **P47-V12**：JEPA 组冒烟验证通过（47/47 检查项）；
- 上游接入：`L5_0_core/kg`/世界模型运行时通过工厂 `create_world_model` 创建，L8 降级。

## 2.5 与全脑架构的关系
- 世界模型（预测能力）接入"想象力世界模型幻觉率闭环"专项方案（KAN 可解释幻觉判定）；
- `JepaTaskType` 枚举由世界模型任务注册使用（P45 修复后可用）。
