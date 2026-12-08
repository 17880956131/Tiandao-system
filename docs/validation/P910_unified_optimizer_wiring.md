# P910 统一优化器参数组接线：全量可训练组件汇入 + bus tick 真实 backward

> 作者：天道系统治理线 / AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-29
> 生成模型：模型版本不可见（规则 U 诚实约束，禁止编造模型名）
> 关联：P910（全脑信息总线）、P361/P711/P866（统一优化器）、P145/P0-2（统一计算图）
> 探针：`tmp/opt_wiring_probe.py`（tmp/ 不提交）；结果：`tmp/opt_wiring_result.json`

## 一、根因定位（文件 + 行号）

| 断点 | 位置 | 事实 |
|---|---|---|
| bus tick 读错优化器属性 | `whole_brain_bus_mixin.py`（原 :317）`opt = getattr(self, "optimizer", None)` | bus tick 用 `self.optimizer` 做 zero_grad/backward/step |
| 该路径从不构建优化器 | 引擎 MRO（`training_engine.py:220`）含 `UnifiedOptimizerMixin`，但 bus tick 前无人调 `register_group_from_config`/`build_unified_optimizer` | 诊断实测 `eng.optimizer is None`、`eng._unified_optimizer` 属性不存在 |
| 既有构建入口未挂接 | `training_step_mixin.py:127-142 _p711_build_unified_optimizer`：遍历 `_trainable_components` → register_group_from_config → build_unified_optimizer → **`engine.optimizer = optimizer`** | 生产 P711 路径会构建，但 `get_whole_brain_trainer()` 直连 bus tick 路径不经过它 |
| main_stage 空 | `bus_topology.yaml` action stage = [motor_cortex, language_model, cerebellum_*]，当前 14 组件 whitelist 切片全未挂 | main_loss=None → 即使有优化器也无 total 可反传 |

诊断（`tmp/opt_rootcause_diag.py`）：14 组件全部是 nn.Module、requires_grad 参数齐备（合计 ~132M，language_four_head 118.9M 占大头），参数本身无缺失——纯粹是优化器组装断点。

## 二、修复（改动文件：whole_brain_bus_mixin.py）

1. **新增 `_ensure_bus_unified_optimizer()`**（复用 P361/P711 既有机制，不新建独立优化器）：
   - 幂等：`self.optimizer` 已存在（生产 P711 路径）直接返回，零回归；
   - 遍历 `self._trainable_components` → `register_group_from_config(cid, comp)`（配置化 lr/wd，P866 推断兜底）→ `build_unified_optimizer()` → 赋 `self.optimizer`；
   - L8：构建失败仅 warning 降级，不阻断 tick。
2. **loss 聚合回退**：main_stage 空（部分装配未挂 action 组件）时，sum 全部 active stage loss，避免切片空转；全量装配 main_loss 非空时该分支不触发，生产零行为变化。
3. backward 块前调用 `_ensure_bus_unified_optimizer()`；补 `optimizer 仍 None` 时的 debug 日志。

合规：P145（统一计算图内一次 zero_grad/backward/step，无独立 backward/独立优化器）、P363（lr/wd 走配置）、P0-2（只反传带 grad_fn 的 total）、kill switch 保留可回退。

## 三、反事实验证数值（修复前 vs 修复后）

| 指标 | 修复前 | 修复后 |
|---|---|---|
| `eng.optimizer` | None | **AdamW，15 参数组 / 132,118,300 参数** |
| bus tick backward 标志 | False | **True（tick1/tick2 复现）** |
| projector 梯度范数和 | 0（无反传） | **55.31（20 个张量有 grad）** |
| projector 权重范数（tick0→tick1） | 不变 | 42.53230 → 42.52701（**Δ=0.0053**） |
| projector 权重范数（tick1→tick2） | — | 42.52701 → 42.52613（**Δ=0.00088**） |

参数组覆盖（15）：language_four_head / multimodal_perception / multimodal_language_bridge / vision_region / audio_encoder / spiking_cnn / generative_vision_encoder / whole_brain_ae / temporal_sub_network / latent_prior / imagination_drawing / differentiable_brush_renderer / pet_avatar_brush / causal_reasoning_network / unified_latent_projector。

per-stage active loss：sensory_input=1 / encoding=1 / fusion=3 / reasoning=1（action=0，whitelist 切片所致）。

## 四、诚实保留

1. 当前 14 组件切片未含 action stage 主干（motor_cortex/language_model/cerebellum_*），main_loss 仍为 None；真实 main 监督 loss 路径待全量装配后生效。本修复证明"参数入组 + 梯度反传 + 权重更新"链路已通。
2. 梯度量纲：projector lr=1e-3（P866 推断 fusion/latent 类），单步 Δ 较小属正常；生产 lr 由 unified_training.yaml optimizer.groups 配置主导。
3. language_four_head 118.9M 参数入 AdamW（CPU），内存增量已在任务3 红线复测余量内；未触发规则 W 硬停。
4. 探针/日志全在 tmp/，未提交；零业务代码旁路改动。
