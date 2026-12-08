# -*- coding: utf-8 -*-
"""
感知时序列跟踪增强 — Phase 10-补丁34-卡尔曼 落点2 转正

把感知时序列从"纯检测/纯跟踪"升级为"特征增强的卡尔曼预测-校正"：
  - 检测框（每帧目标位置）经卡尔曼最优递归平滑——**抖动消除**
  - 目标短暂消失（漏检帧）用卡尔曼预测**补全轨迹**——**漏检补全**
  - 感知特征向量（视觉编码器输出）作**关联门控**——特征相似度过低
    视为目标切换/误检，不污染轨迹（对标 YOLO+DeepSORT 外观特征匹配）

复用不重造：
  - 经典卡尔曼（1960，纯 numpy 零新依赖），数值模式对齐 KalmanBoxTracker
    （bytetrack_wrapper：F/Q/H/R/P 记号，状态=位置+速度）
  - 状态口径：8 维 [x, y, w, h, vx, vy, vw, vh]（与 ByteTrack 一致）
  - 特征门控用余弦相似度（无训练量，机制级验证）

L8：任何异常/不可用 → 降级返回 None，不 crash；L13：激活报告。
补丁方法论：本文件为新补丁模块；配置驱动（configs/model/cognitive/sensory_temporal_tracker.yaml）。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.sensory_temporal_tracker")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("sensory_temporal_tracker")
        if isinstance(cfg, dict):
            return cfg.get("sensory_temporal_tracker", {}) or cfg
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class SensoryTemporalTracker(BaseSingleton):
    """感知时序列跟踪增强（单例）

    单个目标轨迹的卡尔曼平滑 + 特征门控：
      - update(bbox, feature=None) → 校正后 bbox + 协方差/不确定度
      - predict() → 漏检帧的轨迹补全（无观测时预测步）
      - feature 门控：提供特征时用余弦相似度决定是否接受观测（防漂移）
    状态 8 维：位置(x,y,w,h) + 速度(vx,vy,vw,vh)。
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        # enabled: true=直接启用 / false=关闭 / "auto"=自动获取（有真实 bbox 数据到达自动启用，零回归）
        _en = cfg.get("enabled", "auto")
        self._auto = isinstance(_en, str) and str(_en).lower() == "auto"
        self.ok = not self._auto and bool(_en)
        self.q_scale = float(cfg.get("process_noise", 0.01))
        self.r_scale = float(cfg.get("measurement_noise", 0.1))
        # 特征门控阈值：相似度低于此值 → 拒绝观测（视为目标切换/误检）
        self.feature_gate = float(cfg.get("feature_gate", 0.5))
        self._init_P = float(cfg.get("init_covariance", 10.0))
        self._x: Optional[np.ndarray] = None
        self._P = np.eye(8, dtype=np.float64) * self._init_P
        self._F = np.eye(8, dtype=np.float64)
        self._F[0, 4] = self._F[1, 5] = self._F[2, 6] = self._F[3, 7] = 1.0
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[0, 0] = self._H[1, 1] = self._H[2, 2] = self._H[3, 3] = 1.0
        self._Q = np.eye(8, dtype=np.float64) * self.q_scale
        self._R = np.eye(4, dtype=np.float64) * self.r_scale
        self._feature_template: Optional[np.ndarray] = None
        self._stats: Dict[str, int] = {"update": 0, "predict": 0,
                                       "gate_reject": 0, "degraded": 0}
        logger.info("感知时序列跟踪增强激活: Q=%.3f R=%.3f feature_gate=%.2f",
                    self.q_scale, self.r_scale, self.feature_gate)

    # ── bbox 归一化（L8 宽容输入） ──

    def _norm_bbox(self, bbox: Any) -> Optional[np.ndarray]:
        try:
            b = np.asarray(bbox, dtype=np.float64).flatten()
            if b.ndim != 1 or b.size < 4:
                return None
            if not np.all(np.isfinite(b[:4])):
                return None
            return b[:4].astype(np.float64)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_norm_bbox 执行失败: %s", e)
            return None

    # ── 特征门控：余弦相似度 ──

    def _feature_similarity(self, feature: Any) -> Optional[float]:
        if feature is None:
            return None  # 无特征 → 不做门控（无外观信息）
        try:
            f = np.asarray(feature, dtype=np.float64).flatten()
            if f.size == 0 or self._feature_template is None:
                return None
            a = f / (np.linalg.norm(f) + 1e-12)
            b = self._feature_template / (
                np.linalg.norm(self._feature_template) + 1e-12)
            return float(np.dot(a, b))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("_feature_similarity 执行失败: %s", e)
            return None

    # ── 主接口 ──

    def update(self, bbox: Any, feature: Any = None) -> Optional[Dict[str, Any]]:
        """校正步：检测框观测 + 可选特征门控。

        返回 {bbox, center, velocity, covariance, uncertainty, gate}；
        特征相似度 < feature_gate → 拒绝观测（gate='rejected'）并返回纯预测；
        L8：禁用/输入异常 → None 不 crash（零回归路径）。
        """
        try:
            if not self.ok:
                # auto 模式：有真实观测数据(bbox)到达 → 自动启用平滑；无数据保持关闭（零回归）
                if self._auto:
                    _z0 = self._norm_bbox(bbox)
                    if _z0 is None:
                        self._stats["degraded"] += 1
                        return None
                    self.ok = True
                    logger.info("感知时序列跟踪 auto 自动启用（首个有效 bbox 到达）")
                else:
                    self._stats["degraded"] += 1
                    return None
            z = self._norm_bbox(bbox)
            if z is None:
                self._stats["degraded"] += 1
                return None
            # 特征门控：有特征时做外观一致性检查（防目标切换/误检漂移）
            gate = "none"
            if feature is not None:
                sim = self._feature_similarity(feature)
                if sim is not None and sim < self.feature_gate:
                    self._stats["gate_reject"] += 1
                    gate = "rejected"
                    # 拒绝观测 → 保持预测态（先做一次预测步再返回）
                    self.predict()
                    return self._pack("rejected", sim)
            if self._x is None:
                # 首次观测：初始化状态（位置 + 零速度）
                self._x = np.concatenate([z, np.zeros(4)])
            else:
                # 预测步 + 校正步
                self._x = self._F @ self._x
                self._P = self._F @ self._P @ self._F.T + self._Q
                S = self._H @ self._P @ self._H.T + self._R
                K = self._P @ self._H.T @ np.linalg.inv(S)
                innov = z - self._H @ self._x
                self._x = self._x + K @ innov
                self._P = (np.eye(8) - K @ self._H) @ self._P
            if feature is not None:
                self._feature_template = np.asarray(feature,
                                                    dtype=np.float64).flatten()
            self._stats["update"] += 1
            sim = self._feature_similarity(feature) if feature is not None else None
            return self._pack("accepted", sim)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("感知时序列跟踪 update 降级: %s", e)
            self._stats["degraded"] += 1
            return None

    def predict(self) -> Optional[Dict[str, Any]]:
        """预测步：无观测帧的轨迹补全（漏检补全）。"""
        try:
            if not self.ok or self._x is None:
                if not self.ok:
                    self._stats["degraded"] += 1
                return None
            self._x = self._F @ self._x
            self._P = self._F @ self._P @ self._F.T + self._Q
            self._stats["predict"] += 1
            return self._pack("predicted", None)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("感知时序列跟踪 predict 降级: %s", e)
            self._stats["degraded"] += 1
            return None

    def _pack(self, gate: str,
              similarity: Optional[float]) -> Dict[str, Any]:
        diag = np.clip(np.diag(self._P)[:4], 0.0, None)
        unc = float(np.sqrt(np.mean(diag))) if diag.size else 0.0
        xy = self._x[:4] if self._x is not None else np.zeros(4)
        return {
            "bbox": [float(v) for v in xy[:4]],
            "center": [float(xy[0]), float(xy[1])],
            "velocity": [float(v) for v in self._x[4:8]] if self._x is not None else [0.0] * 4,
            "covariance": self._P.tolist(),
            "uncertainty": unc,
            "gate": gate,
            "similarity": similarity,
        }

    def reset(self) -> None:
        """重置轨迹（目标切换/重新初始化）。"""
        self._x = None
        self._P = np.eye(8, dtype=np.float64) * self._init_P
        self._feature_template = None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "SensoryTemporalTracker (Phase 10-补丁34-卡尔曼 落点2)",
            "ok": self.ok,
            "active": self.ok,
            "process_noise": self.q_scale,
            "measurement_noise": self.r_scale,
            "feature_gate": self.feature_gate,
            "track_active": self._x is not None,
            "stats": dict(self._stats),
            "detail": ("感知时序列卡尔曼平滑在岗（抖动消除+漏检补全+特征门控）"
                       if self.ok else "禁用→零回归"),
        }


__all__ = ["SensoryTemporalTracker", "_load_config"]
