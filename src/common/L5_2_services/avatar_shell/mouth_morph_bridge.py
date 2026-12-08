# -*- coding: utf-8 -*-
"""四通道口型 → VRM 真实 morph 权重桥（纯函数，不改既有 ParamMapper）。

只输出 ``AvatarSample_A.vrm`` 真实存在的嘴部 morph；配置中出现的非法 morph 名
一律丢弃。映射规则全部来自 ``realtime_lip_sync`` 配置，不硬编码阈值之外的业务规则。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# AvatarSample_A.vrm 全部真实存在的嘴部 morph（仅这些可用）
LEGAL_MOUTH_MORPHS: frozenset = frozenset(
    {
        "Fcl_MTH_Close",
        "Fcl_MTH_Up",
        "Fcl_MTH_Down",
        "Fcl_MTH_Small",
        "Fcl_MTH_Large",
        "Fcl_MTH_Neutral",
        "Fcl_MTH_A",
        "Fcl_MTH_I",
        "Fcl_MTH_U",
        "Fcl_MTH_E",
        "Fcl_MTH_O",
    }
)

# 元音类 → 默认元音 morph（配置缺省时兜底）
_DEFAULT_VOWEL_MORPH: Dict[str, str] = {
    "A": "Fcl_MTH_A",
    "I": "Fcl_MTH_I",
    "U": "Fcl_MTH_U",
    "E": "Fcl_MTH_E",
    "O": "Fcl_MTH_O",
}


class MouthMorphAssembler:
    """把 jaw/round/width/tongue + 元音类组装成 VRM morph 权重 dict。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._cfg: Dict[str, Any] = dict(config or {})
        self._channel_rules: Dict[str, Dict[str, Any]] = self._cfg.get("channel_morphs", {})
        self._vowel_map: Dict[str, str] = self._cfg.get("vowel_morphs", {})
        self._thresholds: Dict[str, float] = self._cfg.get("thresholds", {})
        self._silence_morph: str = self._cfg.get("silence_morph", "Fcl_MTH_Neutral")

    @property
    def legal_morphs(self) -> frozenset:
        """合法嘴部 morph 白名单（只读暴露给集成方校验）。"""
        return LEGAL_MOUTH_MORPHS

    def assemble(
        self,
        channels: Dict[str, float],
        vowel: Optional[str] = None,
    ) -> Dict[str, float]:
        """四通道 + 元音类 → morph 权重 dict（权重均 clamp 到 [0,1]）。"""
        jaw = self._clamp(float(channels.get("jaw_open", 0.0)))
        round_ = self._clamp(float(channels.get("lip_round", 0.0)))
        width = float(channels.get("lip_width", 0.0))
        vowel = vowel or channels.get("vowel")

        large_th = float(self._thresholds.get("jaw_large", 0.5))
        close_th = float(self._thresholds.get("jaw_close", 0.08))

        active = jaw > close_th or round_ > 0.3 or abs(width) > 0.05
        if not active:
            neutral = self._allowed(self._silence_morph)
            return {neutral: 1.0} if neutral else {}

        weights: Dict[str, float] = {}

        # 张口度：大张口 / 收敛 / 闭合
        if jaw >= large_th:
            self._add(weights, "large", jaw)
        elif jaw <= close_th:
            close_w = self._clamp(1.0 - jaw / max(close_th, 1e-3))
            self._add(weights, "close", close_w)
        else:
            self._add(weights, "small", self._clamp(1.0 - jaw))

        # 圆唇 → U 倾向
        if round_ >= 0.5:
            self._add(weights, "round", round_)

        # 嘴角：width 正上扬，负下压
        if width > 0.05:
            self._add(weights, "up", self._clamp(width))
        elif width < -0.05:
            self._add(weights, "down", self._clamp(-width))

        # 元音 morph（配置优先，缺省走默认表）
        morph = self._allowed(self._vowel_map.get(vowel)) if vowel else None
        if morph is None:
            morph = self._allowed(_DEFAULT_VOWEL_MORPH.get(vowel))
        if morph is not None:
            self._add(weights, morph, jaw, max_weight=1.0)

        return weights

    def _rule(self, key: str) -> Dict[str, Any]:
        rule = self._channel_rules.get(key)
        return rule if isinstance(rule, dict) else {}

    def _add(
        self,
        weights: Dict[str, float],
        key_or_morph: str,
        value: float,
        max_weight: Optional[float] = None,
    ) -> None:
        if key_or_morph in LEGAL_MOUTH_MORPHS:
            morph = key_or_morph
            mw = max_weight if max_weight is not None else 1.0
        else:
            rule = self._rule(key_or_morph)
            morph = self._allowed(rule.get("morph"))
            mw = float(rule.get("max_weight", 1.0))
        if morph is None:
            return
        weights[morph] = self._clamp(weights.get(morph, 0.0) + self._clamp(value) * mw)

    def _allowed(self, name: Optional[str]) -> Optional[str]:
        return name if name in LEGAL_MOUTH_MORPHS else None

    @staticmethod
    def _clamp(x: float) -> float:
        return max(0.0, min(1.0, float(x)))


__all__ = ["MouthMorphAssembler", "LEGAL_MOUTH_MORPHS"]
