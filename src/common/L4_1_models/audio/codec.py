# -*- coding: utf-8 -*-
"""
音频编解码器 — 重导出真实实现

从 common.L4_1_models.sensory.audio_models 重新导出。
"""

# v2.0: 配置驱动工厂，消除硬编码变体接线
from common.L4_1_models.sensory import create_sensory_component

from types import SimpleNamespace


def get_audio_codec():
    """
    工厂函数 — _system_mount.yaml init_method 入口。

    sub: audio_encoder, audio_decoder, audio_lm — 直接实例化。
    """
    return SimpleNamespace(
        audio_encoder=create_sensory_component("audio_encoder"),
        audio_decoder=create_sensory_component("audio_decoder"),
        audio_lm=create_sensory_component("audio_lm_model"),
    )


__all__ = [
    "get_audio_codec",
]
