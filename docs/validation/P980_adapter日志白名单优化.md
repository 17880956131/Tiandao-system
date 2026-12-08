# P980 auto_trainable_adapter 日志白名单优化

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；用户授权实施）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P978 遗留优化。

## 过滤链现状
- L618-662：候选循环→import module→getattr cls→P721 签名过滤→实例化→nn.Module/可训练参数检查→外层 except 日志化。

## 判定方式（实查）
- TrainingStep 定义：training_step_mixin.py:40 / training_step_p690_mixin.py:12。
- 选类名比对 `cls_name == "TrainingStep"`（最稳，不依赖继承关系，避免 issubclass 误判）。

## 改动 diff（最小化）
```python
cls = getattr(module, cls_name)
# [P980] TrainingStep(工作流步骤,step_id/config 必填非通用可训练组件)不进通用实例化路径
if cls_name == "TrainingStep":
    continue
```
- 只跳过 TrainingStep，不扩大范围；P721 过滤/except 兜底保持不变（其他真实错误仍记录）。

## 判据
- py_compile PASS；TrainingStep 不再进入实例化路径；其他组件不受影响（仅类名精确匹配跳过）。
- 运行时噪音消除待下次 boot（不冒充）。

## 回退
- revert 该 hunk。
