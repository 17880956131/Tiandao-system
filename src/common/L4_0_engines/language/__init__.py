# -*- coding: utf-8 -*-
"""语言模块 — 拼音解析 + 语义编码 + 多语种翻译

子模块:
  pinyin.py   拼音转换/声调预测/缩写
  encoder.py  文本→向量编码/语义评分/翻译
"""

from .pinyin import (
    char_to_pinyin, pinyin_to_chars, split_pinyin,
    predict_tone, abbreviate_to_full)
from .encoder import (
    text_to_vector, expand_abbreviation, translate, semantic_score)

__all__ = [
    "char_to_pinyin", "pinyin_to_chars", "split_pinyin",
    "predict_tone", "abbreviate_to_full",
    "text_to_vector", "expand_abbreviation", "translate",
    "semantic_score",
]
