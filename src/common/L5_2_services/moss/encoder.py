# -*- coding: utf-8 -*-
"""L5_0_core/moss/encoder.py — re-export 壳

实现已下沉到 L4_0_engines/research/moss/encoder.py 以消除 L4→L5 反向依赖。
"""
from common.L4_0_engines.research.moss.encoder import MultiStreamDelayEncoder

__all__ = ["MultiStreamDelayEncoder"]
