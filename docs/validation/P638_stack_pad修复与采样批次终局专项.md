# P638 stack pad 修复与采样批次终局专项

> 日期：2026-10-12 ｜ 状态：⚠️ pad 已修，image_flat/input_ids 仍未现

## pad 修复
```python
max_len = max(v.shape[0] for v in values)
padded = []
for v in values:
    if v.shape[0] < max_len:
        pad = torch.zeros(max_len - v.shape[0], *v.shape[1:], dtype=v.dtype)
        v = torch.cat([v, pad], dim=0)
    padded.append(v)
batch[key] = torch.stack(padded, dim=0)
```

## 证据
```
[P627] 多模态批次采样: keys=['source', 'wifi_csi', 'touch_flat'] writes=19
[P627] 多模态批次采样: keys=['source', 'wifi_csi', 'touch_flat'] writes=57
```
- pad 修复已落地，但 image_flat/input_ids 仍未现。
- 原因推测：add 的 image_flat/input_ids 样本在缓冲中被采样时，torch.stack(padded) 仍失败（更高维形状差异，如 2D vs 1D）。
- T+419s Flask 200、零 AppError。

## 诚实边界
- ④ 终局未达：采样批次 keys 仍无 image_flat/input_ids。
- 下周期：逐键打印 stack 失败原因（不再静默 pass），定位具体形状差异。
