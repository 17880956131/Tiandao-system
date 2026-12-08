# -*- coding: utf-8 -*-
"""输入法插件包 — 音意双通引擎层插件

从 .method 重导出所有 AlgorithmPlugin 子类。
"""

from .method import (
    InputMethodPlugin,
    VoiceClonePlugin,
    SemanticEncryptionPlugin,
)

__all__ = [
    "InputMethodPlugin",
    "VoiceClonePlugin",
    "SemanticEncryptionPlugin",
]
