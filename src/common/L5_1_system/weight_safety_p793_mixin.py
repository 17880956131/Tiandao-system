# -*- coding: utf-8 -*-
"""[P1038 阶段化重构 第十片] P793 步级聚合 WeightSafety Mixin。

从 training_step_mixin.unified_train_step 抽离的 P793 步级安全检测子段（原 L1706-1719）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p793_step_weight_safety(engine, trained_count, total_loss) -> None
- 有训练组件且引擎具备 weight_safety_tick 时，按步级平均 loss 触发一次退化检测；
- 平均 loss 非有限（NaN/Inf）跳过 tick 并记 warning，防 NaN 污染 EMA 基线；
- 任何异常 L8 降级 debug，不中断训练步；不构造张量、不写持久 self 状态、无独立 optimizer/backward。

创建时间：2026-11-19
依赖：引擎 weight_safety_tick、self._logger；math 方法内局部导入；不读配置。
"""


class WeightSafetyP793Mixin:
    """P793 步级聚合 WeightSafety；纯委托引擎既有退化检测（P145 合规）。"""

    def _p793_step_weight_safety(self, engine, trained_count, total_loss):
        """步级平均 loss 触发 weight_safety_tick；异常静默降级（debug）。"""
        import math

        if trained_count > 0 and hasattr(engine, "weight_safety_tick"):
            try:
                _step_avg_loss = float(total_loss) / float(trained_count)
                # [P867] NaN 防护：非有限跳过 tick，避免 NaN 污染 EMA 基线。
                if math.isfinite(_step_avg_loss):
                    engine.weight_safety_tick(_step_avg_loss)
                else:
                    self._logger.warning(
                        "[P867] 步级平均 loss 非有限(%.4f)——跳过 weight_safety_tick (NaN 防护)",
                        _step_avg_loss)
            except Exception as _ws_e:  # noqa: BLE001 — L8 降级
                self._logger.debug(
                    "[P793] 步级 weight_safety_tick 失败(降级): %s", str(_ws_e)[:100])
