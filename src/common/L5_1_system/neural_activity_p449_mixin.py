"""[P1038 阶段化重构 第七片] P449 神经活动流采集 Mixin。

从 training_step_mixin.unified_train_step 抽离的 P449 采集子段（原 L2013-2021）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p449_collect_neural_activity(engine, batch, global_step, component_losses) -> None
- 先 coordinate_p430_step 取坐标（缺省空 dict），再 collect_neural_activity 回灌；
- 引擎方法缺失则跳过对应调用；任何异常 L8 降级 debug，不中断训练步；
- 不构造张量、不写持久状态、无独立 optimizer/backward。

创建时间：2026-11-19
依赖：引擎方法 coordinate_p430_step / collect_neural_activity、self._logger
"""


class NeuralActivityP449Mixin:
    """P449 全脑神经活动流采集；纯委托引擎既有方法（P145 合规）。"""

    def _p449_collect_neural_activity(self, engine, batch, global_step,
                                     component_losses):
        """坐标步 + 神经活动回灌；异常静默降级（debug），不阻断训练。"""
        try:
            _coord = {}
            if hasattr(engine, "coordinate_p430_step"):
                _coord = engine.coordinate_p430_step(batch, global_step)
            if hasattr(engine, "collect_neural_activity"):
                engine.collect_neural_activity(
                    component_losses, _coord, global_step)
        except Exception as _e:
            self._logger.debug("[P449] 神经活动采集降级: %s", str(_e)[:80])
