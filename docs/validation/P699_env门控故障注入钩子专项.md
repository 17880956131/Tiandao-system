# P699 env 门控故障注入钩子专项

> 作者：AI 代理 ｜ 生成日期：2026-10-14 ｜ 工具：本会话

## 一、实现
- 新 Mixin `src/common/L5_1_system/fault_inject_p699_mixin.py`（P168 模式）。
- TrainingStepMixin 多继承注入。
- 注入点：组件级在 P361 循环 train_component_step 前；数据级在 batch 合成回退后。

## 二、env 格式
`TIANDAO_FAULT_INJECT`（未设/空=关闭，零行为变化）：
- `component:<name>` 指定组件 train_step 抛 RuntimeError（被 P361 catch 隔离）
- `data:malformed` 批次 images=None

## 三、关闭语义
env 未设时两个方法首行 return，无分支差异。
py_compile EXIT=0；training_step_mixin.py 1003 行。

## 四、数据级 leg 修正
注入点在 training_step_mixin.py L234（batch 合成回退后，P361 循环前，可达）。
畸形改为温和 NaN（images=NaN 张量，不 None）+ 显式日志 `[P699] 数据级注入: batch 已畸形化(keys=..)`。
## 五、分片格式现状（2026-10-14）
- P690-2 单文件→WeightSharder 分片（training_step_p690_mixin.py 头注）。
- 路径：data/weights/shards/trainable_live/（manifest.json + chunk_*.bin）。
- S3/S4 捕获协议：复制整个 trainable_live/ 目录（非单文件 .npy）。
  robocopy data\weights\shards\trainable_live tmp\p699_s3 /MIR；触发后再复制为 p699_s4。
- Δ 管线：WeightSharder().load_module("trainable_live") 读回 dict。