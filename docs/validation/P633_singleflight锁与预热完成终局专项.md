# P633 single-flight 锁与预热完成终局专项

> 日期：2026-10-12 ｜ 状态：⚠️ single-flight 生效，flag 未传播

## single-flight 设计
- 标准语言装配入口加幂等检查：`_STD_LANG_ASSEMBLED_INSTANCE` 非 None → 跳过。
- 消除重复触发（#2/#3 不再重复装配）。

## 证据
```
[P633] 标准语言已装配，跳过 #2
[P633] 标准语言已装配，跳过 #3
[P630] engine 预热完成 ready=True 耗时=130.8s components=58
```
- single-flight 生效：#2/#3 跳过，预热 130.8s（~2min，非 >7min）。
- 但 P631 仍 skip（`引擎未就绪` 连续）——flag 未传播到实际 engine 实例（prewarm 线程新建 TrainInferenceLoopEngine 实例置 flag，自主触发用另一实例）。
- T+633s Flask 200、零 AppError。

## 诚实边界
- 四行证据（P627/P628/P622 完成/loss）未取齐——flag 实例断裂，自主触发仍 skip。
- 下周期：flag 改为全局变量/单例共享，或从 get_whole_brain_trainer() 读就绪状态。
- status API training_trigger 段端点路径仍未确认。
