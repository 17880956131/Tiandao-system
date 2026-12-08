# P283 真实时序投影联合优化专项：_temporal_proj 纳入 JEPA 统一优化

- **编号**：P283
- **日期**：2026-09-13
- **状态**：已完成（核心引擎接入 + 验证通过）
- **关联**：P282（监控相邻帧进统一计算图）、P281（世界模型在线学习机制）、
  P241（JEPA 世界模型脑区）
- **用户指令原话**：「继续」——执行 P282 §六 候选 2：`_temporal_proj`
  （1024→512 投影层）纳入 JEPA 联合优化。

---

## 一、目标

P282 中真实时序对经 `_temporal_proj`（1024→512）投影，但该层在
`no_grad` 下运行、未进统一优化器——融合特征到 JEPA 语义空间的对齐学习
被切断。本专项将其纳入 JEPA 联合优化：**预创建 + parameters 收录 + 梯度
端到端反传**，让世界模型真实时序学习完整闭环。

## 二、实现（`world_model_train.py`）

1. **预创建**（`_on_init`）：`self._temporal_proj = nn.Linear(1024,
   visual_dim)` + `train()`——训练引擎启动时收集 parameters() 即包含该层，
   消除懒加载时序（引擎启动早于首次 compute_loss）。
2. **parameters() 收录**：统一优化器收集 encoder + predictor +
   `_temporal_proj` 参数（L2426-2436 自动纳入）。
3. **梯度反传**（`_load_monitor_temporal_pair`）：投影从 `with
   torch.no_grad()` 改为可训练——JEPA 预测误差经 obs/z_t 反传到投影层；
   融合编码器（MultiViewFusionEncoder）保持 no_grad 冻结（特征提取器）。

## 三、验证结果

| 环节 | 结果 |
|------|------|
| 投影层预创建 | Linear(1024→512) ✓ |
| parameters 收录 | temporal_proj=True ✓ |
| 真实时序命中 | temporal=1, mock=0（compute_loss 单次）✓ |
| 投影层梯度 | weight grad norm=0.000457（端到端反传）✓ |
| 20 步回归训练 | 8.18→6.39 收敛、24 组件、25 键全参与、无退化 ✓ |
| 编译/审计 | py_compile ✓ / 无 CRITICAL、无新增 WARNING ✓ |

## 四、闭环链路（端到端）

```
监控多帧缓冲 (T,N,3,64,64)
  → MultiViewFusionEncoder（冻结，特征提取）→ (2,1024)
  → _temporal_proj（可训练 1024→512）→ (2,512) 真实相邻帧对
  → JEPA 预测下一真实帧（z_t → z_t1_pred vs z_target=真实帧 t+1）
  → 预测误差 → 统一训练 loss
  → 统一优化器（encoder+predictor+_temporal_proj）→ 梯度端到端反传
    ├─ JEPA 世界模型学真实环境时序
    └─ 投影层学融合特征→世界模型语义空间对齐
```

## 五、如实边界

- 融合编码器仍冻结（每次调用新建实例 + no_grad）：融合特征提取本身不
  学习——如需融合编码器也参与联合训练，需缓存实例并纳入优化器，改动面
  较大（候选 1 融合特征进视觉自监督主路径），留后续；
- 20 步回归确认无退化；投影层梯度 norm 量级小（0.0005）符合单步世界
  模型损失权重（0.05）预期，长训练下投影层持续对齐；
- 监控未运行时回退模拟目标路径不变（投影层参数仍收录优化器，但无梯度
  反传时按参数纪律不衰减——parameters 仅在有真实时序计算时产生梯度）。

## 六、产物与后续

- 改动：`src/common/L4_0_engines/cognitive/world_model_train.py`
  （预创建投影 + parameters 收录 + 梯度反传）；py_compile 通过；临时脚本
  已清理；已入文档索引。
- 后续候选：
  1. **融合特征进视觉自监督训练主路径**（multi_view →
     VisionEncoderL425，候选 1）；
  2. **多麦声源分离**（波束成形，候选 3）。
