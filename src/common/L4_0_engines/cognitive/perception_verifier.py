# -*- coding: utf-8 -*-
"""感知可信度门控 — 三线验证适配器（2026-08-21）

把系统已有 TripleLineVerification（L4_1_models/cognitive/triple/line/verification.py）
接入感知延伸双画面通道（scene_hint 场景 / control_hint 操作界面）——模型对
"转译是否与真实世界一致"获得可信度信号：低一致性 = 感知不可信，决策层不执行。

三条线从不同模态编码同一感知（对齐"同一输入三通道"原义）：
  线1 COGNITIVE_FREQUENCY — 场景帧视觉特征（亮度/能量/梯度/熵 → 8 维强度向量）
  线2 KNOWLEDGE_GRAPH     — scene_hint 文本指纹（长度/词数/中文率/熵 → 8 维）
  线3 NEURAL_CIRCUIT      — control_hint 文本指纹（操作界面/遥测回路，同构 8 维）

一致案例：帧有内容 + 双文本有内容 → 三线活跃度方向一致 → 相似度高 → passed
分歧案例：帧接近全黑 + 文本却声称"起飞成功" → 帧线低活跃 vs 文本线高活跃
          → 相似度低 + 矛盾检测 → 不 passed（感知不可信）

L8：三线任一不可用/异常 → verify 返回 None（感知链零回归，调用方按放行处理）。
不重造：直接实例化 TripleLineVerification（零新验证框架）。
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("PerceptionVerifier")

# 帧特征常量（与 perception_hud 亮度拦截口径一致，P102 纪律）
_LOW_LIGHT = 35.0        # 灰度均值 <35 偏暗
_TEXT_DIM = 8            # 文本指纹维度（与帧特征对齐，保证余弦可比）


# ── 帧视觉特征（8 维强度向量） ──

def _frame_features(frame: Any) -> Optional[np.ndarray]:
    """帧 → 8 维归一化视觉强度向量；无效帧返回 None

    维度语义（对齐文本指纹同构方向）：
      [亮度, 能量, 梯度幅度, 对比度, 熵, 边缘密度, 饱和度, 方差]
    """
    try:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.ndim != 3:
            return None
        gray = arr.mean(axis=2)                     # (H, W)
        bright = float(gray.mean()) / 255.0
        if arr.shape[2] >= 3:
            sat = float(arr.std(axis=2).mean()) / 255.0
        else:
            sat = 0.0
        gy, gx = np.gradient(gray)
        gmag = np.sqrt(gx ** 2 + gy ** 2)
        grad = float(gmag.mean()) / 255.0
        contrast = float(gray.std()) / 255.0
        hist, _ = np.histogram(gray, bins=16, range=(0, 255),
                               density=True)
        hist = hist + 1e-9
        entropy = float(-(hist * np.log(hist)).sum()) / np.log(16)
        edge = float((gmag > 25.5).mean())  # 梯度幅度 > 25.5（0.1×255）像素占比
        energy = float(np.sqrt((gray ** 2).mean())) / 255.0
        var = float(gray.var()) / (255.0 ** 2)
        vec = np.clip(np.array([bright, energy, grad, contrast,
                                entropy, edge, sat, var],
                               dtype=np.float64), 0.0, 1.0)
        return vec
    except Exception as e:  # noqa: BLE001 — L8 帧特征不可用
        logger.debug("帧特征计算失败(降级): %s", str(e)[:80])
        return None


# ── 文本指纹（8 维强度向量） ──

def _text_features(text: Any) -> Optional[np.ndarray]:
    """文本 → 8 维归一化指纹向量；空/非文本返回 None

    维度语义（对齐帧特征同构方向）：
      [长度强度, 词数强度, 结构度, 复杂度, 变化度, 中文密度, 信息密度, 唯一率]
    """
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None
    n = len(t)
    words = re.findall(r"[\u4e00-\u9fff]+|[A-Za-z]+", t)
    digits = sum(1 for c in t if c.isdigit())
    symbols = sum(1 for c in t if not c.isalnum() and not c.isspace())
    zh = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
    unique = len(set(t))
    # 信息熵（字符分布）
    from collections import Counter
    cnt = Counter(t)
    tot = float(n)
    h = -sum((v / tot) * np.log(v / tot + 1e-9) for v in cnt.values())
    h_norm = h / np.log(n + 1e-9) if n > 1 else 0.0
    vec = np.clip(np.array([
        min(1.0, n / 300.0),                 # 长度强度
        min(1.0, len(words) / 20.0),         # 词数强度
        min(1.0, (len(words) + (1 if digits else 0)) / 20.0),  # 结构度
        min(1.0, len(words) / (n + 1e-9) * 4),  # 复杂度（词占比）
        h_norm,                              # 变化度（字符熵）
        zh / (n + 1e-9),                     # 中文密度
        min(1.0, (len(words) + digits) / 25.0),  # 信息密度
        unique / (n + 1e-9),                 # 唯一率
    ], dtype=np.float64), 0.0, 1.0)
    return vec


class PerceptionVerifier:
    """感知可信度门控适配器 — 复用 TripleLineVerification"""

    def __init__(self, threshold: float = 0.5,
                 scenario: str = "default") -> None:
        try:
            from common.L4_1_models.cognitive.triple.line.verification import (
                TripleLineVerification,
            )
            from common.L1_0_definitions.types.verification_types import (
                VerificationLineType, VerificationResult, VerificationScenario,
            )
        except Exception as e:  # noqa: BLE001 — L8 验证框架不可用
            logger.warning("三线验证框架不可用(降级): %s", e)
            self._tv = None
            self._types = None
            return
        self._tv = TripleLineVerification(threshold=threshold)
        self._types = (VerificationLineType, VerificationResult,
                       VerificationScenario)
        self._scenario = scenario
        self._stats = {"verify": 0, "passed": 0, "failed": 0, "degraded": 0}
        self.ok = True
        logger.info("感知可信度门控激活: threshold=%s scenario=%s",
                    threshold, scenario)

    def verify(self, scene_frame: Any = None,
               scene_hint: Any = None,
               control_hint: Any = None) -> Optional[Dict[str, Any]]:
        """三线验证：场景帧/场景文本/操作界面文本 一致 → 可信

        Returns:
            {"ok": True, "passed": bool, "overall_similarity": float,
             "contradictions": [..], "line_similarities": {..},
             "reason": str} 或 None（L8 降级）
        """
        if not getattr(self, "ok", False) or self._tv is None:
            self._stats["degraded"] += 1
            return None
        VerificationLineType, VerificationResult, _S = self._types
        # 三线向量（任一缺失 → L8 降级 None，感知链零回归）
        f_vec = _frame_features(scene_frame)
        s_vec = _text_features(scene_hint)
        c_vec = _text_features(control_hint)
        if f_vec is None or s_vec is None or c_vec is None:
            self._stats["degraded"] += 1
            return None
        try:
            self._stats["verify"] += 1
            check = self._tv.verify(
                VerificationResult(line_type=VerificationLineType.COGNITIVE_FREQUENCY,
                                   result_vector=f_vec, confidence=float(f_vec.mean()) + 0.3),
                VerificationResult(line_type=VerificationLineType.KNOWLEDGE_GRAPH,
                                   result_vector=s_vec, confidence=float(s_vec.mean()) + 0.3),
                VerificationResult(line_type=VerificationLineType.NEURAL_CIRCUIT,
                                   result_vector=c_vec, confidence=float(c_vec.mean()) + 0.3),
                scenario=self._scenario,
            )
            if check.passed:
                self._stats["passed"] += 1
            else:
                self._stats["failed"] += 1
            return {
                "ok": True,
                "passed": bool(check.passed),
                "overall_similarity": round(float(check.overall_similarity), 4),
                "contradictions": list(check.contradictions),
                "line_similarities": {str(k): round(float(v), 4)
                                      for k, v in check.line_similarities.items()},
                "reason": str(check.reason or ""),
            }
        except Exception as e:  # noqa: BLE001 — L8 验证异常 → 感知链零回归
            self._stats["degraded"] += 1
            logger.debug("三线验证降级(跳过): %s", str(e)[:80])
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "PerceptionVerifier (感知可信度门控)",
            "ok": bool(getattr(self, "ok", False)),
            "threshold": getattr(self, "_tv", None) and self._tv.threshold,
            "scenario": self._scenario,
            "stats": dict(self._stats),
        }


__all__ = ["PerceptionVerifier", "_frame_features", "_text_features"]
