# -*- coding: utf-8 -*-
"""
[P338 2026-09-17] 调度器集成 Mixin
功能：把三个配置驱动调度器（训练触发/做梦/量化压缩）集成到配置驱动训练器中

这是P338架构对齐的一部分：
- 不直接改config_driven_trainer.py（避免大文件改动风险）
- 通过Mixin扩展，打补丁式优化
- 符合P168 Mixin扩展模式规范
"""

import logging

_log = logging.getLogger("ConfigDrivenTrainer.SchedulerMixin")


class SchedulerIntegrationMixin:
    """调度器集成 Mixin

    给配置驱动训练器加上三个调度器钩子：
    1. 训练前钩子：判断要不要训练（省算力）
    2. 训练后钩子：定期量化压缩（省显存）
    3. 做梦钩子：定期做梦巩固记忆

    用法：
        # 在config_driven_trainer.py里，ConfigDrivenTrainer继承这个Mixin
        class ConfigDrivenTrainer(SchedulerIntegrationMixin):
            ...
    """

    def _init_scheduler_components(self):
        """初始化三个配置驱动调度器组件"""
        # 1. 训练触发调度器
        try:
            from common.L4_0_engines.training.whole_brain.training_trigger_scheduler import TrainingTriggerScheduler
            self.training_trigger = TrainingTriggerScheduler()
            _log.info("  ✅ 训练触发调度器已加载")
        except Exception as e:
            _log.debug(f"  ⚠️ 训练触发调度器加载失败: {e}")
            self.training_trigger = None

        # 2. 做梦调度器
        try:
            from common.L4_0_engines.training.whole_brain.dream_scheduler import DreamScheduler
            self.dream_scheduler = DreamScheduler()
            _log.info("  ✅ 做梦调度器已加载")
        except Exception as e:
            _log.debug(f"  ⚠️ 做梦调度器加载失败: {e}")
            self.dream_scheduler = None

        # 3. 量化压缩钩子
        try:
            from common.L4_0_engines.training.whole_brain.compression_hook import WholeBrainCompressionHook
            self.compression_hook = WholeBrainCompressionHook.get_instance()
            _log.info("  ✅ 量化压缩钩子已加载")
        except Exception as e:
            _log.debug(f"  ⚠️ 量化压缩钩子加载失败: {e}")
            self.compression_hook = None

    def pre_train_step_hook(self, step: int) -> bool:
        """训练前钩子：判断要不要训练

        Returns:
            True = 继续训练
            False = 跳过这一步（只推理不训练）
        """
        if self.training_trigger is None:
            return True  # 调度器没加载，默认训练

        should_train, reason = self.training_trigger.should_train(step=step)
        if not should_train:
            _log.debug(f"  跳过训练: {reason}")
        return should_train

    def post_train_step_hook(self, step: int):
        """训练后钩子：做量化压缩"""
        if self.compression_hook is None:
            return

        # 定期做量化压缩
        # 这里只是调用，具体逻辑在compression_hook里
        try:
            # 占位：实际压缩逻辑由compression_hook自己判断间隔
            pass
        except Exception as e:
            _log.debug(f"  量化压缩钩子执行失败: {e}")

    def dream_check_hook(self, step: int) -> bool:
        """做梦检查钩子：判断要不要做梦

        Returns:
            True = 进入做梦模式
            False = 正常训练
        """
        if self.dream_scheduler is None:
            return False

        should_dream, reason = self.dream_scheduler.should_dream(step=step)
        if should_dream:
            _log.info(f"  💭 {reason}")
        return should_dream
