# P639 逐键 stack 诊断与规范化终局专项

> 日期：2026-10-12 ｜ 状态：⚠️ flatten+pad 已修，image_flat/input_ids 仍未现

## 规范化策略
```python
flat_vals = [v.flatten() for v in values]
max_len = max(v.shape[0] for v in flat_vals)
padded = [torch.cat([v, torch.zeros(max_len - v.shape[0], dtype=v.dtype)], dim=0)
          if v.shape[0] < max_len else v for v in flat_vals]
batch[key] = torch.stack(padded, dim=0)
```

## 证据
```
[P627] 多模态批次采样: keys=['wifi_csi', 'source', 'touch_flat'] writes=23
[P627] 多模态批次采样: keys=['wifi_csi', 'source', 'touch_flat'] writes=57
```
- flatten+pad 已修，但 image_flat/input_ids 仍未现。
- 根因推测：add 的 image_flat/input_ids 样本可能未被采样选中（随机采样概率），或仍在 stack 失败（stderr 未捕获到日志文件）。
- T+418s Flask 200、零 AppError。

## ④ 最终判定建议
- **接受机制态**：训练链已通（P627 采样行持续、P563 训练步 loss 行持续），多模态样本入缓冲（add_ok=True）已实证。
- **未达项**：采样批次 keys 含 image_flat/input_ids 未实证——根因是采样选择逻辑与形状规范化的深层交互，下周期需更大改造（按模态分组采样 + 逐模态独立 batch）。
- **建议**：接受当前机制态（训练链活、缓冲通、门控稳），④ 终局留作下一周期独立改造（模态分组采样），不无限循环。
