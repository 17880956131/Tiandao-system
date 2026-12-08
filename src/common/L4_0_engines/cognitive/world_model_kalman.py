# -*- coding: utf-8 -*-
"""
世界模型卡尔曼预测-校正闭环 — Phase 10-补丁34-卡尔曼 落点1 转正

把世界模型从"纯预测"升级为"预测-校正动态估计"：
  - 预测步（predict）：世界模型（矩阵→KAN→规则）给出下一状态先验
    —— 统计预测能力（数据驱动、非线性），但缺系统动力学先验、对观测噪声敏感
  - 校正步（correct）：经典卡尔曼最优递归融合真实观测
    —— 模型驱动、最小均方误差意义下最优、可解释（状态/协方差显式）

本质：预测-校正闭环（predictor-corrector），抗预测漂移 + 抗观测噪声。
与"想象→预测→验证"闭环（补丁24-落点3）天然衔接——想象产物经卡尔曼平滑抗噪，
协方差 = 不确定度量（意识上传"态"带置信度的落点3 前置基础）。

复用不重造：
  - 经典卡尔曼算法（1960，零新依赖，纯 numpy）
  - 数值模式对齐 KalmanBoxTracker（bytetrack_wrapper）的 F/H/Q/R/P 记号
  - 状态向量口径对齐 WorldModelGateway / _RuleWorldModel 8 维
    [x, y, vx, vy, energy, attention, coherence, intent]

L8：任何异常/不可用 → 降级返回 None，不 crash；L13：激活报告。
补丁方法论：本文件为新补丁模块；WorldModelGateway 接线 ≤5 行（配置驱动 kalman_backend）。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.world_model_kalman")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("world_model_gateway")
        if isinstance(cfg, dict):
            section = cfg.get("world_model_gateway", {}) or cfg
            return section.get("kalman_backend", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class WorldModelKalmanFilter(BaseSingleton):
    """世界模型卡尔曼滤波器（单例）

    经典线性卡尔曼：状态 x（state_dim,）+ 协方差 P（不确定度量）。
    转移矩阵 F=I（状态自身演化无显式动力学；世界模型预测作为外部先验注入），
    观测矩阵 H=I（观测直接对状态各维）。核心价值在"预测先验 + 观测校正"融合。
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.state_dim = max(2, int(cfg.get("state_dim", 8)))
        # 过程噪声 Q：世界模型预测的不确定性（预测漂移的"价格"）
        self.q_scale = float(cfg.get("process_noise", 0.02))
        # 观测噪声 R：真实观测的不确定性
        self.r_scale = float(cfg.get("measurement_noise", 0.1))
        # 预测不确定度增益：多步纯预测时协方差膨胀速率
        self.extra_uncertainty = float(cfg.get("extra_uncertainty", 0.05))
        self._init_state = None
        self._P = np.eye(self.state_dim, dtype=np.float64) * 1.0
        self._x: Optional[np.ndarray] = None
        self._stats: Dict[str, int] = {"predict": 0, "correct": 0,
                                       "no_observation": 0, "degraded": 0}
        logger.info("世界模型卡尔曼激活: state_dim=%d Q=%.3f R=%.3f",
                    self.state_dim, self.q_scale, self.r_scale)

    # ── 状态/观测归一化（L8 宽容输入） ──

    def _norm(self, vec: Any) -> Optional[np.ndarray]:
        try:
            # dict 快照支持（对齐 _RuleWorldModel._normalize_state：命名键 → 向量）
            if isinstance(vec, dict):
                keys = ["x", "y", "vx", "vy", "energy",
                        "attention", "coherence", "intent"]
                arr = np.zeros(self.state_dim, dtype=np.float64)
                for i, k in enumerate(keys[: self.state_dim]):
                    arr[i] = float(vec.get(k, 0.0))
                v = arr
            else:
                v = np.asarray(vec, dtype=np.float64).flatten()
            if v.ndim != 1 or v.size < 1:
                return None
            if not np.issubdtype(v.dtype, np.floating) \
                    and not np.issubdtype(v.dtype, np.integer):
                return None
            if not np.all(np.isfinite(v)):
                return None
            if v.size < self.state_dim:
                v = np.pad(v, (0, self.state_dim - v.size))
            return v[: self.state_dim].astype(np.float64)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_norm 执行失败: %s", e)
            return None

    # ── 预测步：世界模型预测先验 + 协方差膨胀 ──

    def predict(self, predicted_next_state: Any) -> Optional[np.ndarray]:
        """注入世界模型预测作为先验，协方差按过程噪声膨胀。"""
        try:
            prior = self._norm(predicted_next_state)
            if prior is None:
                self._stats["degraded"] += 1
                return None
            self._x = prior
            # F=I：预测先验本身即"状态转移后"估计，P 膨胀 = 纯预测的确定性衰减
            self._P = self._P + np.eye(self.state_dim) * (
                self.q_scale + self.extra_uncertainty
            )
            self._stats["predict"] += 1
            return prior.copy()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型卡尔曼 predict 降级: %s", e)
            self._stats["degraded"] += 1
            return None

    # ── 校正步：真实观测最优融合 ──

    def correct(self, observation: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """用真实观测校正当前状态估计。

        无观测 → 返回 (先验, P, K=0)（纯预测）；有观测 → 卡尔曼增益融合。
        K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹，H=I → K = P·(P+R)⁻¹。
        返回 (x_corrected, P_after, gain)。
        """
        if self._x is None:
            self._stats["degraded"] += 1
            return None
        try:
            H = np.eye(self.state_dim, dtype=np.float64)
            R = np.eye(self.state_dim, dtype=np.float64) * self.r_scale
            if observation is None:
                self._stats["no_observation"] += 1
                return self._x.copy(), self._P.copy(), np.zeros_like(self._P)
            z = self._norm(observation)
            if z is None:
                self._stats["degraded"] += 1
                return None
            S = H @ self._P @ H.T + R
            K = self._P @ H.T @ np.linalg.inv(S)
            innov = z - H @ self._x
            self._x = self._x + K @ innov
            self._P = (np.eye(self.state_dim) - K @ H) @ self._P
            self._stats["correct"] += 1
            return self._x.copy(), self._P.copy(), K.copy()
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型卡尔曼 correct 降级: %s", e)
            self._stats["degraded"] += 1
            return None

    # ── 一步闭环：预测 + 校正 ──

    def step(self, predicted_next_state: Any,
             observation: Any = None) -> Optional[Dict[str, Any]]:
        """预测-校正闭环单步。

        返回 {next_state, covariance, uncertainty, gain_used}；L8 降级 None。
        uncertainty = 平均标准差（对角协方差的均值平方根）= 可解释不确定度量。
        """
        prior = self.predict(predicted_next_state)
        if prior is None:
            return None
        res = self.correct(observation)
        if res is None:
            return None
        x_corr, P_after, K = res
        diag = np.clip(np.diag(P_after), 0.0, None)
        unc = float(np.sqrt(np.mean(diag))) if diag.size else 0.0
        return {
            "next_state": x_corr.tolist(),
            "covariance": P_after.tolist(),
            "uncertainty": unc,
            "prior_state": prior.tolist(),
            "gain_used": bool(K.any()),
        }

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "WorldModelKalmanFilter (Phase 10-补丁34-卡尔曼 落点1)",
            "ok": self.ok,
            "active": self.ok,
            "state_dim": self.state_dim,
            "process_noise": self.q_scale,
            "measurement_noise": self.r_scale,
            "stats": dict(self._stats),
            "detail": ("预测-校正闭环在岗（世界模型预测 + 卡尔曼最优递归）"
                       if self.ok else "禁用→零回归"),
        }


__all__ = ["WorldModelKalmanFilter", "_load_config"]
