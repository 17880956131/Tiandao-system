# -*- coding: utf-8 -*-
"""三线绘画评估器 — KG+TF+NN 联合评估当前画布与目标的差距

三条验证线从不同维度量化当前画布与目标描述的差距:

  知识图谱线(KG):  检测画布中的物体与目标描述是否匹配
                    — 缺了什么?多了什么?物体关系对不对?
  语义特征线(TF):  提取画布的整体语义描述，与用户指令对比
                    — 语义一致吗?风格对吗?
  视觉嵌入线(NN):  像素级特征嵌入的余弦距离
                    — 低层视觉差异，颜色/形状/纹理

  综合差距: s = w_KG · s_KG + w_TF · s_TF + w_NN · s_NN

  权重动态调节:
    初期(k < 5轮): w_NN=0.5, w_KG=0.3, w_TF=0.2  (重视构图)
    中期(5~15轮): w_KG=0.4, w_TF=0.35, w_NN=0.25 (重视完整度)
    后期(k>15轮):  w_TF=0.4, w_NN=0.35, w_KG=0.25 (重视细节)

与现有 triple_line_verification.py 的协同:
  现有: 验证感知输入的三线一致性 (用于输入校验)
  新增: 评估画图输出与目标的差距 (用于绘画闭环)

用法:
  evaluator = TripleLinePaintingEvaluator(target_description, target_image)
  result = evaluator.evaluate(current_canvas, round_idx=k)
  # → {"gap_total": 0.35, "gap_kg": {...}, "gap_tf": {...}, "gap_nn": {...}}
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("PaintingEvaluator")

# 常见物体知识 — 用于 KG 线的实体存在性检查
KNOWN_OBJECTS = {
    "苹果": {"parts": ["果皮", "果梗", "叶子", "果肉"],
              "colors": [(0.8, 0.1, 0.1), (0.2, 0.8, 0.2),
                         (0.1, 0.4, 0.1)], "shape": "圆"},
    "香蕉": {"parts": ["果皮", "果肉"],
              "colors": [(0.9, 0.8, 0.1), (0.2, 0.2, 0.1)],
              "shape": "弯条"},
    "橘子": {"parts": ["果皮", "果瓣", "橘络"],
              "colors": [(0.9, 0.5, 0.1), (1.0, 0.7, 0.3)],
              "shape": "圆"},
    "桌子": {"parts": ["桌面", "桌腿"],
              "colors": [(0.5, 0.3, 0.2), (0.8, 0.6, 0.4)],
              "shape": "方"},
    "盘子": {"parts": ["盘面", "盘边"],
              "colors": [(0.2, 0.3, 0.8), (1.0, 1.0, 1.0)],
              "shape": "圆"},
    "太阳": {"parts": ["日面", "光线"],
              "colors": [(1.0, 0.8, 0.1), (1.0, 1.0, 0.3)],
              "shape": "圆"},
    "花": {"parts": ["花瓣", "花蕊", "花茎", "叶子"],
            "colors": [(0.9, 0.1, 0.3), (0.2, 0.8, 0.2),
                       (1.0, 0.9, 0.1)], "shape": "放射"},
    "树": {"parts": ["树干", "树冠", "树枝", "叶子"],
            "colors": [(0.3, 0.2, 0.1), (0.1, 0.6, 0.1)],
            "shape": "三角形"},
    "房子": {"parts": ["屋顶", "墙壁", "门", "窗户"],
              "colors": [(0.8, 0.2, 0.1), (0.7, 0.6, 0.5)],
              "shape": "方形"},
    "猫": {"parts": ["头", "身体", "尾巴", "耳朵", "腿"],
            "colors": [(0.3, 0.3, 0.3), (0.7, 0.5, 0.3)],
            "shape": "椭圆"},
    "狗": {"parts": ["头", "身体", "尾巴", "耳朵", "腿"],
            "colors": [(0.5, 0.3, 0.2), (0.6, 0.4, 0.2)],
            "shape": "椭圆"},
    "鱼": {"parts": ["鱼身", "鱼尾", "鱼鳍", "眼睛"],
            "colors": [(0.2, 0.4, 0.7), (0.8, 0.6, 0.3)],
            "shape": "梭形"},
    "车": {"parts": ["车身", "车轮", "车窗", "车灯"],
            "colors": [(0.3, 0.3, 0.9), (0.9, 0.1, 0.1)],
            "shape": "长方"},
    "山": {"parts": ["山峰", "山坡", "雪顶"],
            "colors": [(0.2, 0.5, 0.2), (0.3, 0.3, 0.3),
                       (0.9, 0.9, 0.9)], "shape": "三角形"},
    "云": {"parts": ["云团"],
            "colors": [(0.9, 0.9, 0.9), (0.7, 0.7, 0.8)],
            "shape": "不规则"},
    "鸟": {"parts": ["头部", "身体", "翅膀", "尾巴", "喙"],
            "colors": [(0.1, 0.1, 0.3), (0.8, 0.7, 0.5)],
            "shape": "流线形"},
}


from common.L4_0_engines.vision.tracking.model_evaluator import EvaluationResult


class TripleLinePaintingEvaluator(BaseModule):
    """三线绘画评估器 — KG+TF+NN 联合差距评估

    输入: 当前画布 + 目标描述/目标图片
    输出: 综合差距分数 s ∈ [0, 1] (0=完美, 1=完全不对)
    """

    def __init__(self, target_description: str = "",
                 target_image: np.ndarray = None):
        self.target_description = target_description
        self.target_image = (
            target_image.astype(np.float32) if target_image is not None
            else None)
        if self.target_image is not None and self.target_image.max() > 1.0:
            self.target_image = self.target_image / 255.0

        self._detected_objects: Dict[str, Any] = {}
        self._detected_colors: List[Tuple[float, float, float]] = []

        self._gap_history: List[float] = []
        self._step = 0

    def evaluate(self, current_canvas: np.ndarray,
                  round_idx: int = 0) -> EvaluationResult:
        """主评估接口

        Args:
            current_canvas: [H, W, 3] 当前画布
            round_idx: 当前修正轮次 (影响权重分配)

        Returns:
            EvaluationResult
        """
        self._step += 1
        canvas = np.atleast_3d(current_canvas).astype(np.float32)
        if canvas.max() > 1.0:
            canvas = canvas / 255.0

        weights = self._compute_weights(round_idx)

        s_kg, details_kg = self._evaluate_kg_line(canvas)
        s_tf, details_tf = self._evaluate_tf_line(
            canvas, self.target_description)
        s_nn, details_nn = self._evaluate_nn_line(canvas)

        s_total = (weights["kg"] * s_kg + weights["tf"] * s_tf +
                    weights["nn"] * s_nn)
        s_total = np.clip(s_total, 0.0, 1.0)
        self._gap_history.append(s_total)

        details = details_kg + details_tf + details_nn

        if s_total < 0.1:
            details.append("画作接近完成")
        elif s_total > 0.8:
            details.append("画作与目标差距很大，需要大幅调整")

        return EvaluationResult(
            gap_total=round(float(s_total), 4),
            gap_kg={"score": round(s_kg, 4), "desc": details_kg[0]
                     if details_kg else "KG评估通过"},
            gap_tf={"score": round(s_tf, 4), "desc": details_tf[0]
                     if details_tf else "语义一致"},
            gap_nn={"score": round(s_nn, 4), "desc": "视觉嵌入距离=%.3f" % s_nn},
            weights=weights,
            round_idx=round_idx,
            details=details,
        )

    def _compute_weights(self, round_idx: int) -> Dict[str, float]:
        """动态权重分配 — 初期重视构图(NN)，后期重视完整度(KG)和细节(TF)"""
        if round_idx < 5:
            w = {"nn": 0.50, "kg": 0.30, "tf": 0.20}
        elif round_idx < 15:
            w = {"kg": 0.40, "tf": 0.35, "nn": 0.25}
        else:
            w = {"tf": 0.40, "nn": 0.35, "kg": 0.25}
        return w

    def _evaluate_kg_line(self, canvas: np.ndarray
                           ) -> Tuple[float, List[str]]:
        """KG线: 检测画布中的物体 → 与目标描述对比

        简化版: 基于颜色分布推断物体存在性
        完整版可接入 YOLO 检测 + KG查询
        """
        details = []
        desc = self.target_description.lower()

        found_objects = self._detect_objects_by_color(canvas)
        self._detected_objects = found_objects

        mentioned_objects = []
        for obj_name in KNOWN_OBJECTS:
            if obj_name in desc:
                mentioned_objects.append(obj_name)

        if not mentioned_objects:
            details.append(
                "目标描述中未检测到已知物体，KG线跳过")
            return 0.0, details

        total_check = 0.0
        matches = 0

        for obj_name in mentioned_objects:
            total_check += 1.0
            obj_info = KNOWN_OBJECTS[obj_name]
            expected_parts = len(obj_info["parts"])

            found_parts = 0
            for part in obj_info["parts"]:
                if part in str(found_objects):
                    found_parts += 1

            found_colors = 0
            for exp_color in obj_info["colors"]:
                for det_color in self._detected_colors:
                    dist = np.sqrt(
                        (exp_color[0] - det_color[0]) ** 2 +
                        (exp_color[1] - det_color[1]) ** 2 +
                        (exp_color[2] - det_color[2]) ** 2)
                    if dist < 0.35:
                        found_colors += 1
                        break

            color_match = found_colors / max(len(obj_info["colors"]), 1)
            part_match = found_parts / max(expected_parts, 1)

            obj_score = 0.5 * part_match + 0.5 * color_match
            obj_label = "'" + obj_name + "'"
            if obj_score > 0.5:
                matches += 1
            elif obj_score > 0.2:
                matches += 0.5
                details.append("物体" + obj_label + "部分匹配: parts=" + str(found_parts) + "/" + str(expected_parts))
            else:
                details.append("物体" + obj_label + "缺失或未识别: 未找到足够匹配的颜色/部分")

        s_kg = 1.0 - matches / max(total_check, 1.0)
        return round(s_kg, 4), details

    def _detect_objects_by_color(self, canvas: np.ndarray
                                  ) -> Dict[str, Any]:
        """基于颜色分布推断画布中存在的物体"""
        H, W = canvas.shape[:2]
        found = {"total_colors": 0}
        self._detected_colors = []

        n_samples = min(64, H * W)
        for _ in range(n_samples):
            y = np.random.randint(0, H)
            x = np.random.randint(0, W)
            self._detected_colors.append(
                tuple(float(c) for c in canvas[y, x, :3]))

        color_groups = {}
        for c in self._detected_colors:
            assigned = False
            for key in color_groups:
                if np.sqrt((key[0] - c[0]) ** 2 + (key[1] - c[1]) ** 2 +
                            (key[2] - c[2]) ** 2) < 0.2:
                    color_groups[key] += 1
                    assigned = True
                    break
            if not assigned:
                color_groups[c] = 1

        found["total_colors"] = len(color_groups)
        return found

    def _evaluate_tf_line(self, canvas: np.ndarray,
                           description: str) -> Tuple[float, List[str]]:
        """TF线: 提取画布整体语义 → 与目标描述对比

        简化版: 基于颜色分布推断场景语义
        完整版可接入 CLIP 嵌入 + 文本对比
        """
        details = []
        if not description:
            return 0.0, []

        canvas_mean = np.mean(canvas, axis=(0, 1))
        canvas_std = np.std(canvas, axis=(0, 1))

        desc_lower = description.lower()
        color_words = []

        if "红" in desc_lower or "red" in desc_lower:
            color_words.append(("红", np.array([0.7, 0.1, 0.1])))
        if "蓝" in desc_lower or "blue" in desc_lower:
            color_words.append(("蓝", np.array([0.1, 0.2, 0.7])))
        if "绿" in desc_lower or "green" in desc_lower:
            color_words.append(("绿", np.array([0.1, 0.6, 0.2])))
        if "黄" in desc_lower or "yellow" in desc_lower:
            color_words.append(("黄", np.array([0.8, 0.7, 0.1])))

        color_match = 0.0
        for _, expected in color_words:
            dist = np.sqrt(np.sum((canvas_mean - expected) ** 2))
            if dist < 0.5:
                color_match += 1.0 / max(len(color_words), 1)
            else:
                details.append(f"期望色{expected}未在画布中充分呈现")

        intensity = float(np.mean(canvas_mean))
        has_content = canvas_std.sum() > 0.05

        if not has_content:
            details.append("画布几乎空白")
            s_tf = 0.9
        else:
            s_tf = 0.5 * (1.0 - color_match) + 0.5 * max(0, 0.5 - intensity)
            s_tf = np.clip(s_tf, 0.0, 1.0)

        return round(s_tf, 4), details

    def _evaluate_nn_line(self, canvas: np.ndarray
                           ) -> Tuple[float, List[str]]:
        """NN线: 像素级视觉嵌入距离

        使用颜色直方图 + 结构相似度作为简化实现。
        完整版应接入预训练视觉编码器(如CLIP特征)。

        Returns:
            (s_nn, details) 其中 s_nn ∈ [0,1]
        """
        details = []
        canvas_flat = canvas.ravel().astype(np.float32)

        if self.target_image is not None:
            target_flat = np.atleast_3d(
                self.target_image).ravel().astype(np.float32)
            min_len = min(len(canvas_flat), len(target_flat))
            a = canvas_flat[:min_len]
            b = target_flat[:min_len]
            cosine_sim = float(
                np.dot(a, b) / (np.linalg.norm(a) *
                                np.linalg.norm(b) + 1e-8))
            pixel_diff = float(
                np.mean(np.abs(canvas_flat[:min_len] -
                               target_flat[:min_len])))

            s_nn = 0.5 * (1.0 - cosine_sim) + 0.5 * pixel_diff
            s_nn = np.clip(s_nn, 0.0, 1.0)
            return round(s_nn, 4), details

        H, W = canvas.shape[:2]

        hist_bins = 8
        hist_values = []
        for c in range(3):
            hist, _ = np.histogram(
                canvas[:, :, c].ravel(), bins=hist_bins, range=(0, 1))
            hist_values.append(hist.astype(np.float32))
        hist_values = np.concatenate(hist_values)
        hist_norm = hist_values / (hist_values.sum() + 1e-8)

        uniformity = float(hist_norm.max() / (hist_norm.mean() + 1e-8))
        s_nn = min(1.0, 1.0 / (uniformity + 0.5))
        return round(s_nn, 4), details

    def get_gap_trend(self, window: int = 5) -> Dict[str, Any]:
        """获取差距变化趋势"""
        if len(self._gap_history) < 2:
            return {"trend": "insufficient_data", "window": window}

        recent = self._gap_history[-window:]
        trend = "下降" if recent[-1] < recent[0] else "上升"

        return {
            "trend": trend,
            "last_gap": round(recent[-1], 4),
            "first_gap": round(recent[0], 4),
            "delta": round(recent[-1] - recent[0], 4),
            "window": window,
        }

    def reset(self):
        self._detected_objects = {}
        self._detected_colors = []
        self._gap_history = []
        self._step = 0
