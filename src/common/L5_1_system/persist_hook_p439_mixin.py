# -*- coding: utf-8 -*-
"""[P1038 阶段化重构 第九片] P439 世代/checkpoint 落盘钩子 Mixin。

从 training_step_mixin.unified_train_step 抽离的 P439 落盘子段（原 L1984-2002）。
阶段化重构：共享状态显式传参，按"行为等价"门禁。

方法契约：_p439_persist_hook(engine, global_step, total_loss) -> None
- P833 闸门：按 epoch_steps 算快照步长（异常/非正回退 50），整步委托引擎落盘；
- _push 世代判定：epoch 末整步；仅推送时记 info；任何异常 L8 降级 debug，不中断训练步；
- 不直接拼路径/序列化，落盘路径与格式归属引擎 _persist_training_outputs；
- 不构造张量、不写持久 self 状态、无独立 optimizer/backward。

创建时间：2026-11-19
依赖：引擎 _get_epoch_steps / _persist_training_outputs、self._logger；不读配置。
"""


class PersistHookP439Mixin:
    """P439 训练产物落盘钩子；纯委托引擎既有方法（P145 合规）。"""

    def _p439_persist_hook(self, engine, global_step, total_loss):
        """世代/checkpoint 落盘闸门；异常静默降级（debug），不阻断训练。"""
        try:
            _step_1 = global_step + 1
            # [P833] 硬编码 %50 → %epoch_steps 配置驱动；kill switch：异常/非正回退 50。
            _epoch_steps_p833 = getattr(
                engine, "_get_epoch_steps", lambda: 100)()
            try:
                _gate_p833 = int(_epoch_steps_p833) if _epoch_steps_p833 and int(
                    _epoch_steps_p833) > 0 else 50
            except Exception:  # noqa: BLE001 — P833 kill switch
                _gate_p833 = 50
            if _step_1 % _gate_p833 == 0:
                _push = bool(
                    _epoch_steps_p833 and _step_1 % _epoch_steps_p833 == 0)
                if hasattr(engine, "_persist_training_outputs"):
                    engine._persist_training_outputs(
                        float(total_loss), push_generation=_push)
                    if _push:
                        self._logger.info(
                            "[P439] 世代落盘触发: step=%d (epoch_steps=%d)",
                            _step_1, _epoch_steps_p833)
        except Exception as _e:
            self._logger.debug(
                "[P439] 训练产物落盘降级: %s", str(_e)[:100])
