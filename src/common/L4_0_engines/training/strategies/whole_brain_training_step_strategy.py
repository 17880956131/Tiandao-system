# -*- coding: utf-8 -*-
"""[P585 S0 下沉转发壳] WholeBrainTrainingStepStrategyMixin

真实实现已按 C 类（跨域/脑区无关训练策略）下沉到 L3_0_base 共享层：
    common.L3_0_base.mixins.trainer.strategy_whole_brain_training_step
本 L4 路径仅做 re-export，保持历史 import 路径可用；
禁止在此添加业务逻辑（重复实现合并，非删除）。
"""

from common.L3_0_base.mixins.trainer.strategy_whole_brain_training_step import WholeBrainTrainingStepStrategyMixin  # noqa: F401

__all__ = ["WholeBrainTrainingStepStrategyMixin"]
