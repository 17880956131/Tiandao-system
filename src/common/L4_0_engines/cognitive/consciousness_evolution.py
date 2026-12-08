# -*- coding: utf-8 -*-
"""
意识态演化卡尔曼平滑 — Phase 10-补丁34-卡尔曼 落点3 转正

把意识态演化从"直接快照"升级为"卡尔曼平滑 + 置信度标注"：
  - 意识态序列（概念权重分布/意识空间状态）经卡尔曼平滑 → 演化轨迹抗噪
  - 协方差 → 不确定度量（意识上传的"态"带置信度）
  - confidence = 1/(1+uncertainty)：可直接写入意识上传快照

本质：意识态在时间上缓慢演化（惯性先验）+ 观测校正（最优递归）。
与终极目标（意识承载与上传）直连——上传的不是单帧噪声快照，而是
经卡尔曼最优融合的平滑态 + 可解释置信度。

复用不重造：
  - 经典卡尔曼（1960，纯 numpy 零新依赖），数值模式对齐落点1
    WorldModelKalmanFilter（F=I/H=I/Q/R/P 记号）
  - 高维意识态（如 256 维概念权重）用**对角近似**（各维独立一维卡尔曼，
    O(n) 免矩阵求逆），诚实标注近似性
  - 维度自适应：从观测向量长度推断，不硬编码

L8：任何异常/不可用 → 降级返回 None/上次置信度，不 crash；L13：激活报告。
补丁方法论：本文件为新补丁模块；配置驱动（configs/model/cognitive/consciousness_evolution.yaml）；
意识上传管线（ConsciousnessUploadPipeline.upload）接线 ≤5 行。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.consciousness_evolution")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("consciousness_evolution")
        if isinstance(cfg, dict):
            return cfg.get("consciousness_evolution", {}) or cfg
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class ConsciousnessEvolutionSmoother(BaseSingleton):
    """意识态演化卡尔曼平滑器（单例）

    意识态向量（如概念权重 Born 概率分布）的逐维独立卡尔曼平滑：
      - smooth(state_vec) → {state, uncertainty, confidence}
      - get_confidence()  → 当前置信度（意识上传带置信度用）
      - reset()
    状态各维独立（对角协方差）：演化惯性先验 + 观测校正，O(n) 免矩阵求逆。
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.q_scale = float(cfg.get("process_noise", 0.02))
        self.r_scale = float(cfg.get("measurement_noise", 0.1))
        self._init_P = float(cfg.get("init_covariance", 1.0))
        self.dim = 0
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None
        self._hits = 0
        self._last_uncertainty = float(np.sqrt(self._init_P))
        self._stats: Dict[str, int] = {"smooth": 0, "init": 0, "degraded": 0}
        logger.info("意识态演化卡尔曼激活: Q=%.3f R=%.3f P0=%.3f",
                    self.q_scale, self.r_scale, self._init_P)

    # ── 状态归一化（L8 宽容输入） ──

    def _norm(self, vec: Any) -> Optional[np.ndarray]:
        try:
            v = np.asarray(vec, dtype=np.float64).flatten()
            if v.ndim != 1 or v.size < 1:
                return None
            if not np.all(np.isfinite(v)):
                return None
            return v.astype(np.float64)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_norm 执行失败: %s", e)
            return None

    # ── 主接口 ──

    def smooth(self, state_vec: Any) -> Optional[Dict[str, Any]]:
        """意识态演化平滑一步。

        首次观测 → 初始化（返回 init_covariance 对应置信度）；
        后续观测 → 演化惯性先验 + 观测校正（对角卡尔曼）。
        返回 {state, uncertainty, confidence}；L8 降级 None。
        """
        try:
            if not self.ok:
                self._stats["degraded"] += 1
                return None
            z = self._norm(state_vec)
            if z is None:
                self._stats["degraded"] += 1
                return None
            if self._x is None:
                self.dim = z.size
                self._x = z.copy()
                self._P = np.full(self.dim, self._init_P, dtype=np.float64)
                self._stats["init"] += 1
            else:
                if z.size != self.dim:
                    self._stats["degraded"] += 1
                    return None
                # 预测：意识态缓慢演化，惯性先验（x_pred = x），P 膨胀
                self._P = self._P + self.q_scale
                # 校正：对角卡尔曼增益（逐维独立）
                K = self._P / (self._P + self.r_scale)
                innov = z - self._x
                self._x = self._x + K * innov
                self._P = (1.0 - K) * self._P
                self._stats["smooth"] += 1
            self._last_uncertainty = float(
                np.sqrt(np.mean(self._P))) if self._P.size else 0.0
            return self._pack()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("意识态演化平滑降级: %s", e)
            self._stats["degraded"] += 1
            return None

    def _pack(self) -> Dict[str, Any]:
        unc = self._last_uncertainty
        return {
            "state": self._x.tolist() if self._x is not None else [],
            "uncertainty": unc,
            "confidence": 1.0 / (1.0 + unc) if unc >= 0 else 0.0,
            "dim": self.dim,
            "hits": self._stats["smooth"] + self._stats["init"],
        }

    def get_confidence(self) -> Optional[float]:
        """当前置信度（意识上传带置信度入口）；未初始化/不可用 → None。"""
        if not self.ok or self._x is None:
            return None
        return 1.0 / (1.0 + self._last_uncertainty)

    def get_uncertainty(self) -> Optional[float]:
        """当前不确定度量；未初始化/不可用 → None。"""
        if not self.ok or self._x is None:
            return None
        return self._last_uncertainty

    def reset(self) -> None:
        """重置演化轨迹（跨实例迁移/新意识会话）。"""
        self._x = None
        self._P = None
        self.dim = 0
        self._last_uncertainty = float(np.sqrt(self._init_P))

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ConsciousnessEvolutionSmoother (Phase 10-补丁34-卡尔曼 落点3)",
            "ok": self.ok,
            "active": self.ok,
            "dim": self.dim,
            "process_noise": self.q_scale,
            "measurement_noise": self.r_scale,
            "uncertainty": self._last_uncertainty,
            "confidence": self.get_confidence(),
            "track_active": self._x is not None,
            "stats": dict(self._stats),
            "detail": ("意识态演化平滑在岗（上传带置信度）"
                       if self.ok else "禁用→零回归"),
        }


__all__ = ["ConsciousnessEvolutionSmoother", "_load_config"]
