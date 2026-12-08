# -*- coding: utf-8 -*-
"""DEPRECATED: 本文件为薄壳重导出，实际逻辑已下沉到 L3 基类层。

EpisodicMemory → common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis

新代码请直接使用上述基类路径。保留此文件仅为向后兼容，禁止新增使用。
遵守规则 B（单向依赖）: L4 不应重复定义 L3 已有的类。
"""
from common.L3_0_base.models_cognitive.spatial.spatiotemporal_axis import (
    EpisodicMemory,
    EpisodicRecord,
)

__all__ = ['EpisodicMemory', 'EpisodicRecord']
