# -*- coding: utf-8 -*-
"""
ServiceInitMixin — 服务初始化 Mixin
===================================

负责系统服务初始化的方法。

包含的方法：
- init_services(): 初始化系统服务（ComponentRegistry等）

创建时间：2026-09-18
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class ServiceInitMixin:
    """服务初始化 Mixin"""

    def init_services(self):
        """初始化系统服务（ComponentRegistry等）"""
        from common.L4_0_engines.infra.component_set.component_registry import (
            ComponentRegistry,
        )
        from common.L3_0_base.base.trainer.trainable_component import (
            ComponentRegistry as TrainableComponentRegistry,
        )

        self.registry = ComponentRegistry.get_instance()
        self._trainable_registry = TrainableComponentRegistry.get_instance()

        # 注册视觉生成模型
        if self.model is not None:
            self.registry.register(type(self.model), name=self.model.get_component_name())
            self._trainable_registry.register(self.model)
            logger.info("视觉模型注册: %s", self.model.get_component_name())

        # 初始化语言模型（四头Transformer）
        # [DEPRECATED P174] self.language_model = None
        # [DEPRECATED P174] try:
        # [DEPRECATED P174] from common.L4_0_engines.language.four_head_model import (
        # [DEPRECATED P174]     FourHeadLanguageModel,
        # [DEPRECATED P174] )
        # [DEPRECATED P174] lang_config = self.config.get("language", {})
            # 使用小参数快速验证联合训练（生产环境可配置大参数）
        # [DEPRECATED P174] self.language_model = FourHeadLanguageModel(
        # [DEPRECATED P174]     vocab_size=lang_config.get("vocab_size", 5000),
        # [DEPRECATED P174]     d_model=lang_config.get("d_model", 256),
        # [DEPRECATED P174]     n_layers=lang_config.get("n_layers", 2),
        # [DEPRECATED P174]     n_heads=lang_config.get("n_heads", 4),
        # [DEPRECATED P174]     num_kv_heads=lang_config.get("num_kv_heads", 2),
        # [DEPRECATED P174]     d_ff=lang_config.get("d_ff", 1024),
        # [DEPRECATED P174]     max_seq_len=lang_config.get("max_seq_len", 256),
        # [DEPRECATED P174]     cognitive_dim=lang_config.get("cognitive_dim", 128),
        # [DEPRECATED P174]     d_intent=lang_config.get("d_intent", 128),
        # [DEPRECATED P174]     workspace_dim=lang_config.get("workspace_dim", 128),
        # [DEPRECATED P174] )
            # 移动到设备
        # [DEPRECATED P174] self.language_model = self.language_model.to(self.device)
        # [DEPRECATED P174] self.registry.register(FourHeadLanguageModel, name=self.language_model.get_component_name())
        # [DEPRECATED P174] self._trainable_registry.register(self.language_model)
        # [DEPRECATED P174] lang_params = sum(p.numel() for p in self.language_model.parameters())
        # [DEPRECATED P174] logger.info("语言模型注册: %s, %d参数",
        # [DEPRECATED P174]           self.language_model.get_component_name(), lang_params)
        # [DEPRECATED P174] except Exception as e:
        # [DEPRECATED P174]     logger.warning("语言模型初始化失败: %s", e)
        # [DEPRECATED P174]     self.language_model = None

        # 初始化记忆模型（海马体）
        # [DEPRECATED P174] self.memory_model = None
        # [DEPRECATED P174] try:
        # [DEPRECATED P174] from common.L4_1_models.memory.hippocampus_module import (
        # [DEPRECATED P174]     HippocampusModule,
        # [DEPRECATED P174] )
        # [DEPRECATED P174] mem_config = self.config.get("memory", {})
        # [DEPRECATED P174] self.memory_model = HippocampusModule(
        # [DEPRECATED P174]     input_dim=mem_config.get("input_dim", 256),
        # [DEPRECATED P174]     episodic_buffer_size=mem_config.get("episodic_buffer_size", 20),
        # [DEPRECATED P174]     consolidate_every=mem_config.get("consolidate_every", 5),
        # [DEPRECATED P174]     working_memory_size=mem_config.get("working_memory_size", 8),
        # [DEPRECATED P174] )
        # [DEPRECATED P174] self.memory_model = self.memory_model.to(self.device)
        # [DEPRECATED P174] self.registry.register(HippocampusModule, name=self.memory_model.get_component_name())
        # [DEPRECATED P174] self._trainable_registry.register(self.memory_model)
        # [DEPRECATED P174] mem_params = sum(p.numel() for p in self.memory_model.parameters())
        # [DEPRECATED P174] logger.info("记忆模型注册: %s, %d参数",
        # [DEPRECATED P174]           self.memory_model.get_component_name(), mem_params)
        # [DEPRECATED P174] except Exception as e:
        # [DEPRECATED P174]     logger.warning("记忆模型初始化失败: %s", e)
        # [DEPRECATED P174]     self.memory_model = None

        # 初始化听觉模型（听觉编码器）
        # [DEPRECATED P174] self.auditory_model = None
        # [DEPRECATED P174] try:
        # [DEPRECATED P174] from common.L4_1_models.audio.auditory_encoder import (
        # [DEPRECATED P174]     AuditoryEncoder,
        # [DEPRECATED P174] )
        # [DEPRECATED P174] audio_config = self.config.get("auditory", {})
        # [DEPRECATED P174] self.auditory_model = AuditoryEncoder(
        # [DEPRECATED P174]     input_dim=audio_config.get("input_dim", 80),
        # [DEPRECATED P174]     hidden_dim=audio_config.get("hidden_dim", 256),
        # [DEPRECATED P174]     output_dim=audio_config.get("output_dim", 256),
        # [DEPRECATED P174]     sample_rate=audio_config.get("sample_rate", 16000),
        # [DEPRECATED P174]     enable_ser=audio_config.get("enable_ser", False),
        # [DEPRECATED P174] )
            # 听觉模型在CPU上运行（XPU不支持_slow_conv2d_forward）
            # 不加入统一优化器，单独管理
        # [DEPRECATED P174] self._auditory_optimizer = torch.optim.AdamW(
        # [DEPRECATED P174]     self.auditory_model.parameters(), lr=1e-4
        # [DEPRECATED P174] )
        # [DEPRECATED P174] self.registry.register(AuditoryEncoder, name=self.auditory_model.get_component_name())
        # [DEPRECATED P174] self._trainable_registry.register(self.auditory_model)
        # [DEPRECATED P174] audio_params = sum(p.numel() for p in self.auditory_model.parameters())
        # [DEPRECATED P174] logger.info("听觉模型注册: %s, %d参数",
        # [DEPRECATED P174]           self.auditory_model.get_component_name(), audio_params)
        # [DEPRECATED P174] except Exception as e:
        # [DEPRECATED P174]     logger.warning("听觉模型初始化失败: %s", e)
        # [DEPRECATED P174]     self.auditory_model = None
