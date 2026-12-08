# P978 装配债务专项（TrainingStep 契约）

> 作者：天道系统 AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P977 新债务登记。

## 三处实查
1. **adapter 实例化逻辑**（auto_trainable_adapter.py L618-662）：
   - L632-643 P721 修复：按 `inspect.signature(cls.__init__)` 过滤 config 参数（有 **kwargs 传全量，否则只传签名匹配键）。
   - L644-649 二次回退过滤。
   - L659 外层 `except Exception`：实例化失败记 warning+traceback 截断+持久文件（不静默吞）。
2. **TrainingStep 缺参**：step_id/config 为 __init__ 必填位置参（无默认值）；default_config 未提供→过滤后仍缺必填→TypeError。
3. **组件性质**：TrainingStep 系工作流步骤（P148），非通用可训练组件——实例化需 step_id/config 上下文。

## 契约判定
- 非 adapter bug：P721 已做签名过滤；外层异常已捕获并日志化跳过（不破坏启动/不影响其他组件）。
- TrainingStep 本就不应被 auto_trainable 通用路径实例化（它是工作流步骤，需上下文参数）。

## 结论（零代码改动）
- 该"装配错误"=预期跳过（组件正确拒绝在缺参时实例化，adapter 正确日志化）。
- 若要消除日志：可在候选过滤阶段跳过 TrainingStep 类（装饰器/白名单），但属优化非债务；登记待后续。

## 判据
- py_compile 未动；静态确认外层 except 兜底；不影响其他组件。
