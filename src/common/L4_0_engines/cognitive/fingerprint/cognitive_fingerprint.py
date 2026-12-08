# -*- coding: utf-8 -*-
"""
认知指纹（Cognitive Fingerprint）— 跨设备算力池 V2 · L8 个体认知建模

用户关切（§3.9 设计）："每个终端/全脑模型感知到的用户思维方式、认知窗口如何建模？
1000 人对同一文学的理解不同，共性可归一化，但差异体现在思维连接方式、语言对世界的
理解、通过语言的表述上。"

双成分模型：群体基底（共享语义空间，归一化共性）+ 个体偏置（本模块，三通道）：
  ① cognitive_window  认知窗口：注意力跨度/上下文带宽
     （观测：上下文长度 EMA、话题切换率——相邻观测概念交集小 → 切换率高）
  ② connection_bias  思维连接偏好：用户局部概念连接 vs 群体基线的偏移
     （观测：用户概念两两共现频率 − 群体共现基线 → 稀疏连接偏移）
  ③ linguistic_shift 语言-世界映射偏移：用户表述向量相对群体基线向量的偏移
     （观测：语义向量 − 群体基线向量，EMA 更新，差分隐私加噪）

编码纪律（设计文档）：
  - 个体差异全部表示为【相对群体基线的偏移】——去标识化、不可逆推到具体内容
  - 只存统计表征，不存原始文本/身份；报告仅回传去标识化风格统计 + user_hash
  - 本地不训练，指纹从交互观测计算（启发式），先启发式后训练期可演进

边界（诚实）：认知指纹 = 可解释的个体语义偏置（启发式+统计观测演进），
非训练的黑盒 user embedding。L8：任何异常 → 保持当前指纹不 crash。
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("CognitiveFingerprint")


def _laplace_noise(scale: float, size: int = 1, rng: Optional[np.random.RandomState] = None):
    """差分隐私 Laplace 噪声（L8：scale 非法 → 0 噪声）"""
    if scale is None or scale <= 0:
        return np.zeros(size, dtype=np.float64)
    r = rng if rng is not None else np.random
    return r.laplace(0.0, scale, size)


class CognitiveFingerprint:
    """个体认知指纹（三通道偏移表征，单例按用户存取）"""

    _instance: Optional["CognitiveFingerprint"] = None

    @classmethod
    def get_instance(cls) -> "CognitiveFingerprint":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, dim: int = 16, dp_epsilon: float = 1.0,
                 group_window: float = 0.3, user_id: str = "default"):
        self.dim = max(4, int(dim))
        self.dp_epsilon = max(0.1, float(dp_epsilon))
        self.group_window = float(group_window)  # 群体基线 EMA 权重（群体侧统计，本地代理）
        self.user_id = user_id
        # 三通道（相对群体基线的偏移表征）
        self._window = {"avg_context_len": 0.0, "topic_shift_rate": 0.0, "n_obs": 0}
        self._connection: Dict[str, float] = {}   # concept_pair → 共现偏移
        self._connection_total = 0.0
        self._shift = np.zeros(self.dim, dtype=np.float64)  # 语义偏移向量（EMA）
        self._shift_n = 0.0
        self._activation = {"ok": True, "loaded": True, "path": "memory",
                            "modules": {"cognitive_window": "stat", "connection_bias": "sparse",
                                        "linguistic_shift": "vector"}}
        self._created_at = time.time()

    # ── 用户哈希（去标识化，稳定） ──

    def user_hash(self) -> str:
        return hashlib.sha256((self.user_id or "").encode("utf-8")).hexdigest()[:16]

    # ── 观测 ──

    def observe(self, concepts: Optional[List[str]] = None,
                context_len: Optional[float] = None,
                semantic_vec: Optional[np.ndarray] = None,
                group_baseline_vec: Optional[np.ndarray] = None,
                group_connection: Optional[Dict[str, float]] = None,
                prev_concepts: Optional[List[str]] = None) -> None:
        """交互观测 → 三通道更新（相对群体基线的偏移）。

        Args:
            concepts: 本次交互涉及的概念列表
            context_len: 本次上下文长度
            semantic_vec: 本次表述语义向量（用户侧）
            group_baseline_vec: 群体基线语义向量（共享语义空间）
            group_connection: 群体共现基线 {concept_pair: freq}
            prev_concepts: 上一轮概念列表（用于话题切换判定）
        """
        try:
            # ① 认知窗口
            w = self._window
            if context_len is not None and context_len > 0:
                n = w["n_obs"]
                w["avg_context_len"] = (w["avg_context_len"] * n + float(context_len)) / (n + 1)
                w["n_obs"] = n + 1
            # 话题切换率：与上轮概念交集小 → 切换
            if concepts and prev_concepts:
                inter = len(set(concepts) & set(prev_concepts))
                union = len(set(concepts) | set(prev_concepts))
                if union > 0:
                    shift = 1.0 - inter / union
                    k = 0.1  # EMA
                    w["topic_shift_rate"] = (1 - k) * w["topic_shift_rate"] + k * shift
            # ② 思维连接偏好（相对群体共现基线）
            if concepts and len(concepts) >= 2:
                self._update_connection(concepts, group_connection)
            # ③ 语言-世界映射偏移（相对群体基线向量）
            if semantic_vec is not None and group_baseline_vec is not None:
                self._update_shift(semantic_vec, group_baseline_vec)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("认知指纹观测失败(保持当前指纹): %s", str(e)[:100])

    def _update_connection(self, concepts: List[str],
                           group_connection: Optional[Dict[str, float]]) -> None:
        cs = [str(c).strip() for c in concepts if str(c).strip()]
        n = len(cs)
        if n < 2:
            return
        total_pairs = n * (n - 1) / 2.0
        for i in range(n):
            for j in range(i + 1, n):
                a, b = sorted((cs[i], cs[j]))
                key = f"{a}|{b}"
                group_f = 0.0
                if group_connection:
                    group_f = float(group_connection.get(key, 0.0)
                                    or group_connection.get(f"{b}|{a}", 0.0))
                # 用户共现 1 次 → 频率 ≈ 1/total_pairs；偏移 = 用户 − 群体基线
                offset = (1.0 / total_pairs) - group_f
                self._connection[key] = self._connection.get(key, 0.0) + offset
                self._connection_total += 1.0

    def _update_shift(self, semantic_vec: np.ndarray,
                      group_baseline_vec: np.ndarray) -> None:
        sv = np.asarray(semantic_vec, dtype=np.float64).reshape(-1)
        gv = np.asarray(group_baseline_vec, dtype=np.float64).reshape(-1)
        if sv.size == 0 or gv.size == 0:
            return
        if sv.size != self.dim:
            sv = self._adapt_dim(sv)
        if gv.size != self.dim:
            gv = self._adapt_dim(gv)
        delta = sv - gv  # 相对群体基线偏移
        k = 0.1  # EMA
        self._shift = (1 - k) * self._shift + k * delta
        self._shift_n += 1.0

    @staticmethod
    def _adapt_dim(v: np.ndarray) -> np.ndarray:
        d = v.shape[0]
        if d == 16:
            return v
        if d > 16:
            return v[:16]
        return np.pad(v, (0, 16 - d))

    # ── 读取 ──

    def window(self) -> Dict[str, Any]:
        return dict(self._window)

    def connection_offsets(self, top_k: int = 20) -> Dict[str, float]:
        """本地思维连接偏置（相对群体基线偏移，top_k 稀疏）。"""
        if not self._connection:
            return {}
        return dict(sorted(self._connection.items(),
                           key=lambda kv: abs(kv[1]), reverse=True)[:max(1, int(top_k))])

    def bias_vector(self) -> np.ndarray:
        """可注入的个体偏置表征（去标识化偏移向量，仅本地推理生成偏置用）。"""
        if self._shift_n == 0:
            return np.zeros(self.dim, dtype=np.float64)
        # 有界化：相对群体偏移限制在单位范数内（不破坏群体语义一致性）
        n = np.linalg.norm(self._shift)
        return self._shift / n if n > 0 else self._shift

    def anonymized_report(self) -> Dict[str, Any]:
        """去标识化风格统计（回传主线用）：偏移模式 + 风格聚类，无原始文本/概念。

        差分隐私：linguistic_shift 范数加 Laplace 噪声（scale=1/epsilon）。
        """
        try:
            noise = _laplace_noise(1.0 / self.dp_epsilon)[0]
            shift_norm = float(np.linalg.norm(self._shift)) + float(noise)
            shift_norm = max(0.0, shift_norm)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("anonymized_report 执行失败: %s", e)
            shift_norm = 0.0
        return {
            "user_hash": self.user_hash(),
            "style": {
                "avg_context_len": round(self._window["avg_context_len"], 3),
                "topic_shift_rate": round(self._window["topic_shift_rate"], 3),
                "linguistic_shift_norm": round(shift_norm, 4),  # 已加噪
                "connection_edges": len(self._connection),
            },
            "dp": {"epsilon": self.dp_epsilon, "laplace_scale": 1.0 / self.dp_epsilon},
            "ts": round(time.time(), 3),
            "note": "去标识化风格统计；不含原始文本/身份/概念内容",
        }

    def get_activation_report(self) -> Dict[str, Any]:
        return dict(self._activation)


__all__ = ["CognitiveFingerprint"]
