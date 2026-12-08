# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class BeamHypothesis:
    """Tesseract BeamSearch: 单个beam候选"""
    sequence: List[int]          # token序列
    log_prob: float = 0.0        # 对数概率
    dict_score: float = 0.0      # 字典打分
    blanks_skipped: int = 0      # 跳过的空字符数

    @property
    def score(self) -> float:
        return self.log_prob + self.dict_score


@dataclass
class ConnectedComponent:
    """Tesseract CC: 连通区域"""
    id: int
    pixels: int                             # 像素数
    bbox: Tuple[int, int, int, int]         # (x, y, w, h)
    centroid: Tuple[float, float]           # 质心
    contour_length: int = 0                 # 轮廓长度
    # Tesseract层级: block > paragraph > textline > word
    hierarchy_level: str = "textline"
