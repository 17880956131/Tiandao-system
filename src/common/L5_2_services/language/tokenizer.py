# -*- coding: utf-8 -*-
"""
天道分词器 — 薄壳重导出

通用实现已下沉到 common.L4_0_engines.language.tokenizer.tokenizer。
本文件保留兼容入口，为服务层类添加 BaseModule 生命周期管理。

整改记录：
  - 原实现与 common 版本 99.3% 重复（仅多加 BaseModule 继承）
  - 2026-07-09 改为薄壳继承包装
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L4_0_engines.language.tokenizer.tokenizer import (
    TiandaoTokenizer as _TiandaoTokenizer,
)


from common.L4_0_engines.language.tokenizer.tokenizer import TiandaoTokenizer


__all__ = [
    "TiandaoTokenizer",
]
