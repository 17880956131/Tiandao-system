# -*- coding: utf-8 -*-
"""语言→动作解码器 — 自然语言描述 → 画板可执行指令

将 Transformer 解码器生成的自然语言修正描述解析为具体的画板动作。

解析层级:
  1. 关键词匹配 → 识别动作类型 (添加/修改/删除/调整)
  2. 坐标提取 → 从文本中提取位置信息 "(120,80)"
  3. 颜色解析 → "红色"→(0.9,0.1,0.1), "深绿"→(0.1,0.6,0.2)
  4. 力度/粗细 → "力度0.7" → pressure=0.7, "细笔" → thickness=1.0
  5. 动作对象 → 如"添加叶子"→ 从物体知识库查叶子属性生成对应笔触

支持的动作类型:
  - stroke:   画笔移动 (from, to, color, thickness, pressure)
  - fill:     填充区域 (center, radius, color)
  - adjust:   调整参数 (target, property, delta)
  - erase:    擦除区域
  - layer:    分层操作

与 FlowToActionMapper 的关系:
  两者互补：FlowToActionMapper 产生像素级动作(数值引导),
  LanguageToActionDecoder 产生语义级动作(自然语言→结构化指令)。

用法:
  decoder = LanguageToActionDecoder(canvas_size=(256,256))
  actions = decoder.decode("在(120,80)处添加绿色曲线,力度0.7, 加粗红色圆形")
  # → [{"action":"stroke","from":[120,80],...}, {"action":"fill",...}]
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import re
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("Lang2Action")

COLOR_NAME_TO_RGB = {
    "红": (0.9, 0.1, 0.1), "深红": (0.7, 0.05, 0.05),
    "橙": (1.0, 0.5, 0.1), "黄": (0.9, 0.8, 0.1),
    "绿": (0.1, 0.8, 0.1), "深绿": (0.05, 0.5, 0.05),
    "蓝": (0.1, 0.3, 0.8), "深蓝": (0.05, 0.1, 0.5),
    "紫": (0.5, 0.2, 0.8), "粉": (0.9, 0.5, 0.7),
    "白": (0.95, 0.95, 0.95), "灰": (0.5, 0.5, 0.5),
    "黑": (0.1, 0.1, 0.1), "棕": (0.6, 0.4, 0.2),
}

SHAPE_TO_GENERATOR = {
    "圆": "circle", "圆形": "circle",
    "椭圆": "ellipse", "方形": "rect", "矩形": "rect",
    "曲线": "curve", "弧线": "arc",
    "直线": "line", "线段": "line",
}


@dataclass
class ParsedAction:
    action_type: str
    params: Dict[str, Any] = field(default_factory=dict)
    source_text: str = ""
    confidence: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action_type, **self.params}


class LanguageToActionDecoder(BaseModule):
    """自然语言 → 画板动作 解码器

    解析 Transformer 输出的自然语言修正描述，
    转换为画板可执行的离散动作序列。
    """

    def __init__(self, canvas_size: Tuple[int, int] = (256, 256)):
        self.canvas_size = canvas_size
        self.height, self.width = canvas_size

        self._coord_pattern = re.compile(
            r'\((\d+)\s*[,，]\s*(\d+)\)')
        self._move_pattern = re.compile(
            r'(向右|向左|向上|向下|移到|移动到|在)\s*.*?(\d+)')
        self._color_pattern = re.compile(
            r'(红色?|深红|橙色?|黄色?|绿色?|深绿|蓝色?|深蓝|紫色?|'
            r'粉色?|白色?|灰色?|黑色?|棕色?)')
        self._thickness_pattern = re.compile(
            r'(细|粗|中粗|极细)(?:笔|线|条)?')
        self._pressure_pattern = re.compile(
            r'力度\s*(\d+(?:\.\d+)?)')
        self._shape_pattern = re.compile(
            r'(圆形?|方形|矩形|椭圆|曲线|弧线|直线|线段|叶子|花瓣)')

        self._thickness_map = {
            "极细": 0.5, "细": 1.0, "中": 2.0, "中粗": 3.0,
            "粗": 4.0, "极粗": 5.0}

        self._step = 0

    def decode(self, text: str,
                context: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """解析自然语言 → 动作列表

        Args:
            text: 自然语言描述 (如 "在(120,80)处添加绿色曲线,力度0.7")
            context: 可选的上下文(如画布大小、当前颜色等)

        Returns:
            动作序列
        """
        self._step += 1
        if not text or len(text) < 3:
            return []

        actions = []
        context = context or {}

        # 按分号/句号/逗号分割子句
        clauses = re.split(r'[；;。，,、]', text)
        clauses = [c.strip() for c in clauses if len(c.strip()) > 2]

        for clause in clauses:
            parsed = self._parse_clause(clause, context)
            if parsed:
                actions.append(parsed.to_dict())

        return actions

    def _parse_clause(self, clause: str,
                       context: Dict[str, Any]) -> Optional[ParsedAction]:
        """解析单个子句 → 动作"""
        lowered = clause.lower()

        # 坐标提取
        coord_match = self._coord_pattern.search(clause)
        cx, cy = None, None
        if coord_match:
            cx = int(coord_match.group(1))
            cy = int(coord_match.group(2))
        else:
            move_match = self._move_pattern.search(clause)
            if move_match:
                try:
                    cx = int(move_match.group(2))
                    cy = int(move_match.group(2))
                except (ValueError, IndexError) as e:
                    logger.warning("_parse_clause 执行失败: %s", e)
                    cx, cy = self.width // 2, self.height // 2
            else:
                cx, cy = self.width // 2, self.height // 2

        cx = np.clip(cx, 0, self.width - 1)
        cy = np.clip(cy, 0, self.height - 1)

        # 颜色解析
        color_match = self._color_pattern.search(clause)
        color_rgb = (0.5, 0.5, 0.5)
        if color_match:
            color_name = color_match.group(1)
            for cn, rgb in COLOR_NAME_TO_RGB.items():
                if cn in color_name:
                    color_rgb = rgb
                    break

        # 粗细
        thickness = 2.0
        thick_match = self._thickness_pattern.search(clause)
        if thick_match:
            thick_word = thick_match.group(1)
            thickness = self._thickness_map.get(thick_word, 2.0)

        # 力度
        pressure = 0.6
        pressure_match = self._pressure_pattern.search(clause)
        if pressure_match:
            try:
                pressure = float(pressure_match.group(1))
                pressure = np.clip(pressure, 0.0, 1.0)
            except ValueError as e:
                logger.warning("_parse_clause 执行失败: %s", e)

        # 形状
        shape_match = self._shape_pattern.search(clause)
        shape_type = shape_match.group(1) if shape_match else ""

        # 动作类型判定
        if "添加" in lowered or "画" in lowered or "加" in lowered:
            return self._make_stroke(cx, cy, color_rgb, thickness, pressure,
                                      shape_type, clause)
        elif "修改" in lowered or "调整" in lowered or "改" in lowered:
            return self._make_adjust(cx, cy, color_rgb, pressure, clause)
        elif "填充" in lowered or "涂" in lowered or "色块" in lowered:
            return self._make_fill(cx, cy, color_rgb, thickness, clause)
        elif "删除" in lowered or "擦" in lowered or "抹" in lowered:
            return ParsedAction("erase", {
                "center": [cx, cy], "radius": 5,
                "source_text": clause}, clause)
        elif shape_type in ("圆", "圆形", "椭圆", "曲线", "弧线"):
            return self._make_stroke(
                cx, cy, color_rgb, thickness if shape_type in
                ("曲线", "弧线") else 3.0, pressure, shape_type, clause)
        else:
            return self._make_stroke(cx, cy, color_rgb, thickness, pressure,
                                      shape_type, clause)

    def _make_stroke(self, cx: int, cy: int,
                      color: Tuple[float, float, float],
                      thickness: float, pressure: float,
                      shape_type: str, source: str) -> ParsedAction:
        """生成笔触动作为动作字典"""
        # 根据形状决定终点偏移
        if shape_type in ("圆", "圆形"):
            end_x = cx + int(thickness * 5)
            end_y = cy
        elif shape_type in ("曲线", "弧线"):
            end_x = cx + int(thickness * 3)
            end_y = cy + int(thickness * 2)
        elif shape_type == "叶子":
            end_x = cx + int(thickness * 4)
            end_y = cy - int(thickness * 2)
        else:
            end_x = cx + max(1, int(thickness * 3))
            end_y = cy

        return ParsedAction("stroke", {
            "from": [cx, cy],
            "to": [end_x, end_y],
            "color": [round(c, 3) for c in color],
            "thickness": round(thickness, 2),
            "pressure": round(pressure, 2),
            "shape": shape_type if shape_type else "line",
        }, source, confidence=0.7)

    def _make_adjust(self, cx: int, cy: int,
                      color: Tuple[float, float, float],
                      pressure: float, source: str) -> ParsedAction:
        """生成调整动作为动作字典"""
        return ParsedAction("adjust", {
            "center": [cx, cy],
            "color": [round(c, 3) for c in color],
            "pressure_delta": round(pressure - 0.5, 2),
        }, source, confidence=0.6)

    def _make_fill(self, cx: int, cy: int,
                    color: Tuple[float, float, float],
                    thickness: float, source: str) -> ParsedAction:
        radius = max(5, int(thickness * 4))
        return ParsedAction("fill", {
            "center": [cx, cy],
            "radius": radius,
            "color": [round(c, 3) for c in color],
        }, source, confidence=0.65)

    def decode_multiple(self, texts: List[str],
                         context: Dict[str, Any] = None
                         ) -> List[Dict[str, Any]]:
        """批量解析多条自然语言描述"""
        all_actions = []
        for text in texts:
            actions = self.decode(text, context)
            all_actions.extend(actions)
        return all_actions

    def reset(self):
        self._step = 0
