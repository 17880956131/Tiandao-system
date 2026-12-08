# -*- coding: utf-8 -*-
"""
听觉脑区 (Auditory Brain Region)

解剖学对应：听觉皮层 (A1) + 颞上回 (STG)
功能：音频编码、情感识别、语气识别、韵律分析、说话人嵌入
"""

from common.L4_1_models.audio.auditory_encoder import (
    AuditoryEncoder,
    register_auditory_encoder,
)

__all__ = [
    "AuditoryEncoder",
    "register_auditory_encoder",
]
