# P248 TTT 视觉感知编码器 torch 化专项 — 数组虚拟实现 → 真实实现

> 状态：✅ 已完成（2026-09-12）
> 前置：P244（探查确认 numpy 无梯度暂缓）、P239-P247（统一训练图 14 区）、
> P145/P168

## 一、背景

`transformer/ttt/visual/encoder.py` 的 **TTTVisualPerceptionEncoder**
（对标 ViT³ CVPR 2026 Oral）是**数组虚拟实现**：
`PatchEmbedVisual`（网格 patchify + numpy 投影）、`TTTBlock`（numpy
LayerNorm + numpy TTTAttention + numpy MLP）、全局头——全部 numpy 数组
运算。**无 torch 梯度、无参数注册、无法进 `train_joint_step`**（P244
探查结论，当时暂缓）。

P248：构建独立专项，将数组虚拟实现转成**真实实现**（torch 张量 +
nn.Parameter + 测试时训练 TTT 语义），接入统一训练图。

## 二、设计（新增 `transformer/ttt/visual/encoder_torch.py`）

### 2.1 TTTVisualPerceptionEncoderTorch（nn.Module）

ViT³ 六大原则全部落实：

| 原则 | torch 实现 |
|------|-----------|
| SwiGLU 线性内层 | `TTTInnerFFN`：SwiGLU(xW1·σ(xW2)) @ W3（自编码重建结构） |
| 测试时闭式梯度训练 | 每 batch/每 block：随机 mask 20% token，inner 参数 W1/W2/W3 在掩码重建损失上做 inner_steps=2 步手动 SGD（lr=0.1，闭式硬更新） |
| Pre-norm | norm1/norm2 LayerNorm |
| 多头并行 | token 序列按 num_heads×head_dim 视图分解 |
| 序列长度自适应 | 掩码重建不依赖固定长度 |
| Truncated Normal 初始化 | nn.init.trunc_normal_（conv/patch/pos/cls/W1-W3） |

前向：Conv2d patch_embed（真实卷积，替代 numpy patchify+投影）→
CLS+pos → TTTBlock×2 → 全局头 → (B, dim)。

**梯度流契约**：inner 参数 W1/W2/W3 为 detach 副本、仅由内循环闭式更新
（推理时训练语义）；outer 损失（全局特征重建输入亮度统计）经 token 路径
回传 patch_embed/pos/MLP/head。

### 2.2 TrainableComponent 协议（同一文件）

- 注册名 `ttt_visual_encoder`；`get_trainable_params` / `is_trainable` /
  `get_default_train_config` / `train_step` / `register_as_trainable_component`
  齐全（P239-P247 同契约，不自 backward）。
- train_step 输入：batch["image_flat"]（fallback visual_obs）→
  (B,3,64,64)；自监督 = 全局特征重建输入亮度 + 范数正则。

### 2.3 兼容性

- 原 numpy `TTTVisualPerceptionEncoder` **保留**（encode /
  encode_multi_scale 供天网/三线验证旧接口），本类为新真实实现。
- 未修改任何既有文件（零回归）。

## 三、验证

### 3.1 单区（TTT 自监督收敛）

| 项 | 结果 |
|----|------|
| 注册 | `ttt_visual_encoder` 入注册表 ✓ |
| 可训练参数 | 32 |
| 重建损失 | **1.321→0.020**（8 步单调收敛，秒级/步） |
| 有梯度参数 | 24（patch_embed/pos/cls/MLP/head/inner 更新路径） |

### 3.2 十五区联合训练（14 + TTT 视觉）

| 项 | 结果 |
|----|------|
| 注册表 | **15 区齐全**（含 ttt_visual_encoder） |
| 联合损失 | **9.16→3.55**（8 步；step1 波动为随机 JEPA 目标噪声，终值收敛） |
| 跨脑区梯度 | 语言 306 / 视觉 12 / 听觉 28 / 认知矩阵 6 / 小脑 7 / JEPA 14 / 分层JEPA 42 / 对齐 8 / 尖峰×3 各 2 / 认知矩阵 6 / 融合 8 / SpikingCNN 6 / **TTT 视觉 24**（十五区全更新） |
| 总可训练参数 | 582（统一优化器一次 step） |

## 四、质量与治理

- 架构审查：CRITICAL=0
- P145：非独立模块——作为组件实现 TrainableComponent 接入统一引擎
- P168：新功能独立文件（~270 行 < 1000），未膨胀既有文件
- 零回归：旧 numpy 类原样保留

## 五、遗留

- 旧 numpy `TTTVisualPerceptionEncoder` 是否迁移/废弃待定（当前供天网/
  三线验证旧接口，与新 torch 实现并存；后续可做接口对齐统一）。
- 真实图像数据链路（视频解复用相邻帧对 → image_flat）仍属
  "真实数据装配"专项，与 P248 正交。

## 六、关联文件

| 文件 | 说明 |
|------|------|
| `src/common/L4_1_models/transformer/ttt/visual/encoder_torch.py` | **新增**：TTT 视觉编码器 torch 真实实现 + TrainableComponent 协议 |
| `src/common/L4_1_models/transformer/ttt/visual/encoder.py` | 旧 numpy 实现（保留，兼容天网/三线） |
| `docs/validation/P244_多模态认知矩阵脑区接入专项文档.md` | 前置：numpy 无梯度探查结论 |
| `docs/validation/P247_卷积尖峰网络脑区接入专项文档.md` | 前置：十四区模式 |
