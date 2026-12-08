# -*- coding: utf-8 -*-
"""multimodal 子包

统一解码器出厂入口（配置驱动创建，避免散落硬编码 import）。
"""
from common.L5_2_services.multimodal.decoder_factory import (
    DecoderFactory,
    get_decoder_factory,
    create_decoder,
    get_decoder_class,
    list_decoder_variants,
)

__all__ = [
    "DecoderFactory",
    "get_decoder_factory",
    "create_decoder",
    "get_decoder_class",
    "list_decoder_variants",
]
