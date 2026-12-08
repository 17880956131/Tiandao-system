# -*- coding: utf-8 -*-
"""
感知数据质量管理 — 质量门禁（[P437B-优化点6]）

三位一体：
1. 置信度标记：每个感知数据点附加 confidence（0-100），
   来源=传感器自检状态（metadata.self_check）+ 历史误差统计；
2. 异常检测：3σ + 突变检测在采集侧完成，异常帧标记（flag）而非静默丢弃；
3. 缺失处理：短期线性插值（fill），长期缺失触发组件降级（None 安全路径）。

设计约束：
- 配置驱动：阈值/策略全在 data_quality.yaml（P363/P372 配置化铁律）
- 复用不重造：挂到 WholeBrainDataBuffer.add 作为公共环节（P362 数据管线）
- L8 降级：质量检测失败不阻断写入
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from typing import Any, Dict, List, Optional

logger = logging.getLogger("DataQualityGate")


class DataQualityGate:
    """感知数据质量门禁（单例，懒加载）

    用法：data_buffer.add(quality_gate.check(data)) —— 公共环节。
    """

    _instance: Optional["DataQualityGate"] = None

    @classmethod
    def get_instance(cls) -> "DataQualityGate":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg = config or {}
        self._enabled = bool(self._cfg.get("enabled", True))
        # 3σ 历史窗口（按模态维护均值和标准差）
        self._stats: Dict[str, Dict[str, float]] = {}
        self._history: Dict[str, deque] = {}
        # 缺失插值缓存（前值）
        self._last_value: Dict[str, float] = {}
        self._stats_meta = {
            "checked": 0, "flagged": 0, "filled": 0, "rejected": 0,
            "by_modality": {},
        }

    # ── 配置加载 ──

    def load_config(self, config_name: str = "common_runtime_data_quality") -> bool:
        """从配置路由加载质量规则（P327）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(config_name, required=False)
            if not cfg:
                cfg = load_yaml_config("data_quality", required=False)
            if not cfg:
                return False
            self._cfg = cfg
            self._enabled = bool(cfg.get("enabled", True))
            logger.info("[质量门禁] 规则已加载: %s", config_name)
            return True
        except Exception as e:
            logger.warning("[质量门禁] 规则加载失败(L8): %s", str(e)[:100])
            return False

    # ── 单条数据检查 ──

    def check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """对一条感知数据执行质量检查（置信度+异常+缺失），返回增强后的数据

        不拒绝坏数据（P437B: 异常帧标记而非静默丢弃），只附加质量字段；
        长期缺失的模态由下游组件按 P0-2 规范安全降级。
        """
        if not self._enabled:
            data.setdefault("_quality", {"enabled": False})
            return data

        data = dict(data)  # 浅拷贝，不污染原数据
        q: Dict[str, Any] = {
            "ts": time.time(),
            "checked": True,
            "confidence": 100.0,
            "flags": [],
            "filled": False,
        }

        # 1. 置信度：metadata.self_check 自带置信度 → 直接采用；
        #    无自检 → 历史误差统计（最近窗口 3σ 偏离度反推）
        meta = data.get("metadata", {}) or {}
        self_check = meta.get("self_check")
        if isinstance(self_check, dict) and "confidence" in self_check:
            q["confidence"] = max(0.0, min(100.0, float(self_check["confidence"])))
        else:
            q["confidence"] = self._estimate_confidence(data)

        # 2. 异常检测：3σ + 突变（z-score）
        flags = self._detect_anomaly(data)
        if flags:
            q["flags"] = flags
            q["anomaly"] = True

        # 3. 缺失处理：数值键为 None → 前值线性插值
        filled = self._fill_missing(data)
        if filled:
            q["filled"] = True
            q["flags"].append("filled_missing")

        # 统计
        self._stats_meta["checked"] += 1
        if q.get("anomaly"):
            self._stats_meta["flagged"] += 1
        if q.get("filled"):
            self._stats_meta["filled"] += 1
        modality = data.get("_modality", "generic")
        by = self._stats_meta["by_modality"].setdefault(modality, {})
        by["checked"] = by.get("checked", 0) + 1
        if q.get("anomaly"):
            by["flagged"] = by.get("flagged", 0) + 1

        data["_quality"] = q
        return data

    # ── 置信度估计（历史误差统计） ──

    def _estimate_confidence(self, data: Dict[str, Any]) -> float:
        """无自检时的置信度估计：最近窗口 z-score 偏离度反推（100 - 偏离×系数）"""
        try:
            key = self._pick_numeric_key(data)
            if key is None:
                return 100.0
            val = float(data[key])
            hist = self._history.setdefault(key, deque(maxlen=30))
            if len(hist) < 5:
                hist.append(val)
                return 100.0
            mean = sum(hist) / len(hist)
            std = (sum((v - mean) ** 2 for v in hist) / len(hist)) ** 0.5
            if std < 1e-6:
                return 100.0
            z = abs(val - mean) / std
            conf = max(0.0, 100.0 - z * 15.0)
            hist.append(val)
            return round(conf, 1)
        except Exception:
            return 100.0

    # ── 异常检测（3σ + 突变） ──

    def _detect_anomaly(self, data: Dict[str, Any]) -> List[str]:
        flags: List[str] = []
        try:
            key = self._pick_numeric_key(data)
            if key is None:
                return flags
            val = float(data[key])
            sigma = self._cfg.get("anomaly", {})
            z_thresh = float(sigma.get("z_score_threshold", 3.0))
            change_thresh = float(sigma.get("spike_ratio", 3.0))

            hist = self._history.setdefault(key, deque(maxlen=30))
            if len(hist) >= 8:
                mean = sum(hist) / len(hist)
                std = (sum((v - mean) ** 2 for v in hist) / len(hist)) ** 0.5
                if std > 1e-6:
                    z = abs(val - mean) / std
                    if z > z_thresh:
                        flags.append(f"z_score_{z:.1f}")
                # 突变：与最近值比值
                if hist:
                    last = hist[-1]
                    if abs(last) > 1e-6:
                        ratio = abs(val) / abs(last)
                        if ratio > change_thresh or ratio < 1.0 / change_thresh:
                            flags.append(f"spike_x{ratio:.1f}")
            hist.append(val)
        except Exception as e:
            logger.debug("_detect_anomaly 操作失败: %s", e)
        return flags

    # ── 缺失处理（前值插值） ──

    def _fill_missing(self, data: Dict[str, Any]) -> bool:
        """数值键为 None → 前值插值（短期缺失）"""
        filled = False
        for k, v in list(data.items()):
            # None 不是 int/float 实例，须单独判断
            if v is None and self._last_value.get(k) is not None:
                data[k] = self._last_value[k]
                filled = True
        # 记录数值键前值
        for k, v in data.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self._last_value[k] = v
        return filled

    # ── 工具 ──

    @staticmethod
    def _pick_numeric_key(data: Dict[str, Any]) -> Optional[str]:
        """选一个可用的数值键（优先图像/音频能量类）"""
        for k in ("energy", "rms", "brightness", "motion_level", "value"):
            if k in data and isinstance(data[k], (int, float)):
                return k
        for k, v in data.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return k
        return None

    # ── 统计 ──

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats_meta)


def get_quality_gate() -> DataQualityGate:
    """获取质量门禁单例"""
    return DataQualityGate.get_instance()


__all__ = ["DataQualityGate", "get_quality_gate"]
