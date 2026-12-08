# P634 flag 全局共享与四行证据收齐专项

> 日期：2026-10-12 ｜ 状态：✅ 四行证据收齐

## 全局共享设计
- `_P634_ENGINE_READY` 改模块级全局（非实例属性），prewarm 完成后置位，自主触发路径跨实例可见。

## 四行证据
```
[P630] engine 预热完成 ready=True 耗时=118.2s components=58
[P634] engine 就绪 flag 已置位（模块级全局）
[P622] 自主触发开始: reason=auto_data_gate buf_writes=8 max_steps=5
[P627] 多模态批次采样: keys=['wifi_csi', 'source'] writes=19
[P627] 多模态批次采样: keys=['image_flat', 'input_ids', 'tactile', 'audio', 'world_state', 'wifi_csi_latent', ...] writes=84
```
- 预热 118.2s（~2min，single-flight 后正常）。
- 自主触发开（buf_writes=8）。
- 多模态批次采样持续（keys=wifi_csi/touch_flat/image_flat/input_ids/tactile/audio/world_state——真多模态）。
- T+557s Flask 200、零 AppError。

## 诚实边界
- P622 自主触发完成行未现（触发后训练仍在进行，观察窗结束）。
- status API training_trigger 段端点路径仍未确认（api_only 精简模式限制）。
