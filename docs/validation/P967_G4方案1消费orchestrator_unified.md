# P967 G4 方案① bootstrap_adapter 消费 orchestrator_unified

> 作者：天道系统 AI 助手（SubAgent，完全访问模式；用户授权实施）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P965 实锤 bootstrap_adapter.py L431 硬编码 model_key。

## 改动（最小，src/common/L2_0_tools/connectors/bootstrap_adapter.py `_load_generations_post_init`）
- 原：单 `model_key="self_assembling_model"`，disabled/空即 return。
- 新：`model_keys = ["self_assembling_model", "orchestrator_unified"]` 循环；disabled/空 `continue`（不跳第二键）；走同一 list_generations/load_model_weights/stack.push 路径，不新写加载逻辑；total_loaded 累计。
- 回归：原 self_assembling_model 路径行为不变（仍先消费，逻辑同构）。

## 验证
- py_compile PASS。
- 运行时 boot 级验证（推理启动打印"CognitiveWeightStack 加载 N 个历史世代权重"含 orchestrator_unified）待下次系统启动——与 P959 口径一致，不冒充。

## 判据表
| 判据 | 结果 |
|---|---|
| 推理可加载训练权重 | 代码路径已通（orchestrator_unified 进循环）；运行时待 boot |
| 形状校验通过 | 沿用 load_model_weights 既有逻辑，未新写 |
| 世代对齐 | 两键各自世代链独立消费 |
| 既有路径回归 | self_assembling_model 逻辑同构保留 |

## 回退锚点
- 改动块单一（L431 起循环化）；回退=git revert 该 hunk。
