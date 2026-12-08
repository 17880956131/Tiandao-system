# P636 样本 schema 对齐专项

> 日期：2026-10-12 ｜ 状态：⚠️ schema 键名已修，sample() 首样本键限制未修

## schema 根因
1. **键名错配**（已修）：心跳 add 原用 `vision_det_vec/lang_text_len`，采样器期望 `image_flat/input_ids`。已改 add 用正确键。
2. **sample() 首样本键限制**（未修）：whole_brain_data_buffer.py L130 `keys = samples[0].keys()`——仅取首样本键，非全样本键并集。若首样本是 wifi_csi-only，批次只出 wifi_csi。

## 修复
- start.py 心跳 add：vision 样本加 `image_flat` 键；language 样本加 `input_ids` 键。

## 证据
```
[P627] 多模态批次采样: keys=['wifi_csi', 'source'] writes=23
[P627] 多模态批次采样: keys=['source'] writes=65
```
- schema 键名已对齐，但 sample() 首样本键限制导致 vision/language 仍未出现在批次。
- T+430s Flask 200、零 AppError。

## 下周期修复方向
- whole_brain_data_buffer.py L130 改为 `keys = set().union(*[s.keys() for s in samples])`（全样本键并集）。
