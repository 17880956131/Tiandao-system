# -*- coding: utf-8 -*-
"""参数映射器 — 将 SelfAvatarIdentity.to_dict() 映射到 VRM morph 权重和 RGB 颜色。

映射规则全部来自 configs/services/avatar_shell.yaml，不硬编码。
"""
from __future__ import annotations

import colorsys
from typing import Any, Dict, Tuple

import numpy as np


class ParamMapper:
    """将自我形象参数映射为渲染参数（morph 权重 + 材质颜色）。"""

    def __init__(self, config: Dict[str, Any]):
        self._config = config
        self._morph_cfg = config.get("morph_mapping", {})
        self._color_cfg = config.get("color_mapping", {})

    def to_morph_weights(self, snap: Dict[str, Any]) -> Dict[str, float]:
        """将 to_dict() 快照映射为 VRM morph target 权重字典。

        返回: {morph_name: weight 0~1}
        """
        weights: Dict[str, float] = {}
        face = snap.get("face", {})
        expr_bias = float(snap.get("expression_bias", 0.6))
        energy = float(snap.get("energy_base", 0.5))
        enabled = float(snap.get("enabled", 0.0))

        if enabled < 0.5:
            # 中性兜底：所有 morph 权重为 0
            return weights

        # ── face 参数 → morph 映射（直接 [0,1] → [0,1]）──
        # face 参数是角色绝对脸型（LCG 生成），不是偏离中性的偏差
        # 直接用 value * max_weight 作为 morph 权重
        for key, rule in self._morph_cfg.items():
            if key in ("expression_bias_to_morph", "auto_blink"):
                continue
            if not isinstance(rule, dict):
                continue
            morph_name = rule.get("morph")
            max_w = float(rule.get("max_weight", 1.0))
            value = float(face.get(key, 0.5))
            # 直接映射: value ∈ [0,1] → weight ∈ [0, max_w]
            w = value * max_w
            w = max(0.0, min(1.0, w))
            if morph_name:
                weights[morph_name] = weights.get(morph_name, 0.0) + w

        # ── expression_bias / energy → 表情组映射 ──
        expr_map = self._morph_cfg.get("expression_bias_to_morph", {})
        # joy: expression_bias 高 → 喜悦
        if "joy" in expr_map:
            rule = expr_map["joy"]
            morph = rule.get("morph", "Fcl_ALL_Joy")
            max_w = float(rule.get("max_weight", 1.0))
            w = (expr_bias - 0.3) / 0.7 * max_w
            weights[morph] = weights.get(morph, 0.0) + max(0.0, min(1.0, w))

        # sorrow: energy 低 → 悲伤
        if "sorrow" in expr_map:
            rule = expr_map["sorrow"]
            morph = rule.get("morph", "Fcl_ALL_Sorrow")
            max_w = float(rule.get("max_weight", 0.8))
            w = (0.5 - energy) / 0.5 * max_w
            w = max(0.0, min(1.0, w))
            weights[morph] = weights.get(morph, 0.0) + w
            # 额外 morph（如嘴角下压）
            for extra in rule.get("extra_morphs", []):
                ex_morph = extra.get("morph")
                ex_scale = float(extra.get("weight_scale", 1.0))
                if ex_morph:
                    weights[ex_morph] = weights.get(ex_morph, 0.0) + w * ex_scale

        # angry: coherence 低 → 愤怒（从认知态传入，这里用 energy 反向近似）
        # 注意: coherence 不在 to_dict() 里，derive_params 后通过 energy 间接体现
        # 这里留给扩展点，当前不做 angry 映射

        return weights

    def to_material_color(self, snap: Dict[str, Any]) -> Tuple[float, float, float]:
        """将 hue/sat/light/energy 映射为 RGB 材质颜色 (0~1)。

        返回: (r, g, b) float 0~1
        """
        enabled = float(snap.get("enabled", 0.0))
        if enabled < 0.5:
            # 中性灰
            return (0.7, 0.7, 0.7)

        hue = float(snap.get("hue", 268.0))
        sat = float(snap.get("sat", 0.55))
        light = float(snap.get("light", 0.5))

        # 应用配置偏移
        skin_offset = float(self._color_cfg.get("skin_hue_offset", 0.0))
        sat_mult = float(self._color_cfg.get("sat_multiplier", 0.6))
        light_mult = float(self._color_cfg.get("light_multiplier", 0.5))

        h = (hue + skin_offset) / 360.0
        s = min(1.0, sat * sat_mult)
        l = 0.4 + light * light_mult * 0.3  # 基础明度 0.4 + 偏移

        r, g, b = colorsys.hls_to_rgb(h, l, s)
        return (float(r), float(g), float(b))

    def to_blink_weight(self, time_ms: float, blink_cfg: Dict[str, Any]) -> float:
        """计算自动眨眼权重（基于时间）。

        blink_cfg: {enabled, interval_ms, duration_ms, morph, max_weight}
        """
        if not blink_cfg.get("enabled", True):
            return 0.0
        interval = float(blink_cfg.get("interval_ms", 3000))
        duration = float(blink_cfg.get("duration_ms", 150))
        max_w = float(blink_cfg.get("max_weight", 1.0))

        cycle_pos = time_ms % interval
        if cycle_pos > duration:
            return 0.0
        # 眨眼曲线: 前半段闭合，后半段睁开（余弦）
        phase = cycle_pos / duration
        w = (1.0 - np.cos(phase * np.pi * 2)) / 2.0
        return float(w * max_w)
