# -*- coding: utf-8 -*-
"""
ModelInitMixin — 模型初始化 Mixin
=================================

负责模型初始化的方法。

包含的方法：
- init_model(): 通过BootstrapWiringAdapter工厂方法初始化视觉生成模型

创建时间：2026-09-18
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class ModelInitMixin:
    """模型初始化 Mixin"""

    def init_model(self) -> Any:
        """通过BootstrapWiringAdapter工厂方法初始化视觉生成模型

        对齐项目原有机制：使用_factory_vision_generative_model创建模型，
        避免硬编码重复实现。

        Returns:
            model: VisionGenerativeModel实例
        """
        from common.L2_0_tools.connectors.bootstrap_adapter import (
            BootstrapWiringAdapter,
            BootstrapContext,
        )

        # 创建Bootstrap上下文
        self.bootstrap_context = BootstrapContext(config=self.config)

        # 使用BootstrapWiringAdapter工厂方法创建模型
        adapter = BootstrapWiringAdapter(
            bootstrap_orchestrator=self.bootstrap_context
        )
        adapter._factory_vision_generative_model(self.bootstrap_context)

        # 从上下文获取模型
        self.model = self.bootstrap_context.vision_generative_model
        self.device = self.bootstrap_context._vision_device

        if self.model is not None:
            total_params = sum(p.numel() for p in self.model.get_trainable_params())
            logger.info("模型初始化（Bootstrap工厂）: %d参数, 设备=%s",
                       total_params, self.device)
        else:
            logger.error("模型初始化失败")

        return self.model

