# -*- coding: utf-8 -*-
"""
质量检查器 — 丢帧检测、异常值检测、噪声过滤、置信度评分
========================================================

对传感器数据进行全面质量评估，支持：
- 丢帧/超时检测
- 异常值检测（Z-score、IQR）
- 噪声检测与过滤
- 数据置信度评分
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from collections import deque
from typing import Optional, Dict, Any, List, Tuple
from .standardized_frame import StandardizedFrame
import logging
_logger = logging.getLogger(__name__)


class QualityChecker:
    """
    质量检查器。
    
    对传感器数据进行全面质量评估：
      1. 丢帧检测：检查帧间隔是否超过预期
      2. 异常值检测：Z-score 和 IQR 方法
      3. 噪声检测：频谱分析、方差分析
      4. 内容级去重：内容哈希指纹去重（避免重复帧过度入训）
      5. 置信度评分：综合以上因素给出质量分数

    门禁能力：
      - should_discard(results): 质检分低于 min_quality_score → 建议丢弃
      - 去重/问题帧通过质量分降权（down-weight），而非硬删（保透传 L8）
    """

    def __init__(
        self,
        expected_fps: float = 30.0,
        max_frame_interval_ms: float = 100.0,
        z_score_threshold: float = 3.0,
        iqr_factor: float = 1.5,
        noise_std_threshold: float = 0.1,
        history_size: int = 30,
        enable_dedup: bool = True,
        dedup_window: int = 30,
        min_quality_score: float = 0.3,
    ):
        self.expected_fps = expected_fps
        self.max_frame_interval_ms = max_frame_interval_ms
        self.z_score_threshold = z_score_threshold
        self.iqr_factor = iqr_factor
        self.noise_std_threshold = noise_std_threshold
        self.history_size = history_size
        self.enable_dedup = enable_dedup
        self.dedup_window = max(1, int(dedup_window))
        self.min_quality_score = min_quality_score

        self._timestamps: Dict[str, deque] = {}
        self._frame_stats: Dict[str, deque] = {}
        self._frame_hashes: Dict[str, deque] = {}

    def check_frame(self, frame: StandardizedFrame) -> Dict[str, Any]:
        """检查单帧质量。"""
        sensor_type = frame.sensor_type

        if sensor_type not in self._timestamps:
            self._timestamps[sensor_type] = deque(maxlen=self.history_size)
            self._frame_stats[sensor_type] = deque(maxlen=self.history_size)

        results = {
            "sensor_type": sensor_type,
            "timestamp_ns": frame.timestamp_ns,
            "overall_quality": 1.0,
            "issues": [],
            "metrics": {},
            "is_duplicate": False,
            "content_hash": None,
        }

        content_hash = self._frame_content_hash(frame)
        results["content_hash"] = content_hash

        dup_issue = self._check_duplicate(sensor_type, content_hash, frame.timestamp_ns)
        if dup_issue:
            results["issues"].append(dup_issue)
            results["is_duplicate"] = True
            results["metrics"]["content_hash"] = content_hash

        gap_issue = self._check_frame_gap(sensor_type, frame.timestamp_ns)
        if gap_issue:
            results["issues"].append(gap_issue)
            results["metrics"]["frame_gap_ms"] = gap_issue.get("gap_ms", 0)

        anomaly_issue, anomaly_metrics = self._check_anomalies(frame)
        if anomaly_issue:
            results["issues"].append(anomaly_issue)
        results["metrics"].update(anomaly_metrics)

        noise_issue, noise_metrics = self._check_noise(frame)
        if noise_issue:
            results["issues"].append(noise_issue)
        results["metrics"].update(noise_metrics)

        results["overall_quality"] = self._compute_quality_score(results)
        frame.quality_score = results["overall_quality"]

        self._timestamps[sensor_type].append(frame.timestamp_ns)
        self._frame_stats[sensor_type].append(results)

        return results

    @staticmethod
    def _frame_content_hash(frame: StandardizedFrame) -> Optional[str]:
        """计算帧内容指纹（内容级去重）。

        对数据降采样到固定长度 + 量化取整，再作 SHA256，保证：
          - 相同内容 → 相同哈希（可去重）
          - 微小浮点噪声被量化抹平（指纹稳定）
        L8：计算异常 → None（不做去重，不阻塞）。
        """
        try:
            data = frame.data.cpu().numpy() if isinstance(frame.data, torch.Tensor) else frame.data
            data = np.asarray(data, dtype=np.float32)
            flat = data.flatten()
            if flat.size == 0:
                return None
            n = min(256, flat.size)
            if flat.size > n:
                idx = np.linspace(0, flat.size - 1, n).astype(np.int64)
                sample = flat[idx]
            else:
                sample = flat
            sample = np.round(sample * 100).astype(np.int32)
            return hashlib.sha256(sample.tobytes()).hexdigest()
        except Exception as e:
            _logger.warning("_frame_content_hash 执行失败: %s", e)
            return None

    def _check_duplicate(
        self,
        sensor_type: str,
        content_hash: Optional[str],
        timestamp_ns: int,
    ) -> Optional[Dict[str, Any]]:
        """内容级去重：窗口内存在相同内容指纹 → 标记重复帧（降权）。

        基于"最近 N 帧"的指纹窗口（非时间窗口），命中即重复。
        L8：enable_dedup 关闭/指纹缺失 → 不判重。
        """
        if not self.enable_dedup or content_hash is None:
            return None
        if sensor_type not in self._frame_hashes:
            self._frame_hashes[sensor_type] = deque(maxlen=self.dedup_window)
        recent = self._frame_hashes[sensor_type]
        is_dup = any(h == content_hash for h, _ in recent)
        recent.append((content_hash, timestamp_ns))
        if is_dup:
            return {
                "type": "duplicate",
                "severity": "warning",
                "message": "内容重复帧（内容级去重）",
            }
        return None

    def should_discard(self, results: Dict[str, Any]) -> bool:
        """门禁判定：质检分低于 min_quality_score → 建议丢弃该帧数据。

        供上游（PreprocessingPipeline / UnifiedSensorPool / SensorDataBridge）
        决定是否弃用或降权。低于阈值代表多项错误叠加，信号可信度极低。
        """
        return (results.get("overall_quality", 1.0) or 1.0) < self.min_quality_score

    def _check_frame_gap(
        self, sensor_type: str, timestamp_ns: int
    ) -> Optional[Dict[str, Any]]:
        """检测帧间隔是否正常。"""
        timestamps = self._timestamps[sensor_type]
        if not timestamps:
            return None

        last_ts = timestamps[-1]
        gap_ms = (timestamp_ns - last_ts) / 1_000_000

        if gap_ms > self.max_frame_interval_ms:
            return {
                "type": "frame_gap",
                "severity": "warning" if gap_ms < 2 * self.max_frame_interval_ms else "error",
                "message": f"帧间隔异常: {gap_ms:.2f}ms",
                "gap_ms": gap_ms,
            }
        return None

    def _check_anomalies(
        self, frame: StandardizedFrame
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, float]]:
        """检测异常值。"""
        metrics = {}
        data = frame.data.cpu().numpy() if isinstance(frame.data, torch.Tensor) else frame.data

        flat_data = data.flatten()
        if len(flat_data) < 10:
            return None, metrics

        mean = np.mean(flat_data)
        std = np.std(flat_data)
        metrics["mean"] = float(mean)
        metrics["std"] = float(std)

        if std < 1e-8:
            return None, metrics

        z_scores = np.abs((flat_data - mean) / std)
        metrics["max_z_score"] = float(np.max(z_scores))

        if np.max(z_scores) > self.z_score_threshold:
            outlier_ratio = np.mean(z_scores > self.z_score_threshold)
            metrics["outlier_ratio"] = float(outlier_ratio)
            return {
                "type": "anomaly",
                "severity": "error" if outlier_ratio > 0.1 else "warning",
                "message": f"检测到异常值: max_z_score={metrics['max_z_score']:.2f}, outlier_ratio={outlier_ratio:.2%}",
                "max_z_score": metrics["max_z_score"],
                "outlier_ratio": outlier_ratio,
            }, metrics

        q1 = np.percentile(flat_data, 25)
        q3 = np.percentile(flat_data, 75)
        iqr = q3 - q1
        metrics["iqr"] = float(iqr)

        if iqr > 0:
            lower_bound = q1 - self.iqr_factor * iqr
            upper_bound = q3 + self.iqr_factor * iqr
            iqr_outliers = np.sum((flat_data < lower_bound) | (flat_data > upper_bound))
            metrics["iqr_outlier_count"] = int(iqr_outliers)

            if iqr_outliers > len(flat_data) * 0.05:
                return {
                    "type": "anomaly_iqr",
                    "severity": "warning",
                    "message": f"IQR 异常值: {iqr_outliers}个",
                    "iqr_outlier_count": iqr_outliers,
                }, metrics

        return None, metrics

    def _check_noise(
        self, frame: StandardizedFrame
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, float]]:
        """检测噪声。"""
        metrics = {}
        data = frame.data.cpu().numpy() if isinstance(frame.data, torch.Tensor) else frame.data

        flat_data = data.flatten()
        if len(flat_data) < 100:
            return None, metrics

        std = np.std(flat_data)
        metrics["noise_std"] = float(std)

        if std > self.noise_std_threshold:
            return {
                "type": "high_noise",
                "severity": "warning",
                "message": f"噪声水平较高: std={std:.4f}",
                "noise_std": std,
            }, metrics

        if frame.sensor_type == "camera":
            if data.ndim >= 3:
                gradient_magnitude = np.mean(np.abs(np.diff(data, axis=1)))
                metrics["gradient_magnitude"] = float(gradient_magnitude)

                if gradient_magnitude < 0.01:
                    return {
                        "type": "low_detail",
                        "severity": "warning",
                        "message": f"图像细节过低: gradient={gradient_magnitude:.4f}",
                        "gradient_magnitude": gradient_magnitude,
                    }, metrics

        return None, metrics

    def _compute_quality_score(self, results: Dict[str, Any]) -> float:
        """综合计算质量分数。"""
        base_score = 1.0

        for issue in results["issues"]:
            severity = issue.get("severity", "warning")
            if severity == "error":
                base_score *= 0.5
            elif severity == "warning":
                base_score *= 0.85

        metrics = results.get("metrics", {})

        # 内容级去重：重复帧额外降权（叠加在 warning 惩罚之上），避免重复内容过度入训
        if results.get("is_duplicate"):
            base_score *= 0.8

        if "noise_std" in metrics and metrics["noise_std"] > self.noise_std_threshold:
            noise_penalty = min(0.3, (metrics["noise_std"] - self.noise_std_threshold) * 2)
            base_score = max(0.0, base_score - noise_penalty)

        if "outlier_ratio" in metrics and metrics["outlier_ratio"] > 0.05:
            outlier_penalty = min(0.2, metrics["outlier_ratio"])
            base_score = max(0.0, base_score - outlier_penalty)

        return round(max(0.0, min(1.0, base_score)), 2)

    def get_sensor_health(self, sensor_type: str) -> Dict[str, Any]:
        """获取传感器健康状态。"""
        if sensor_type not in self._frame_stats:
            return {"status": "unknown", "recent_issues": 0}

        recent_stats = list(self._frame_stats[sensor_type])
        if not recent_stats:
            return {"status": "healthy", "recent_issues": 0}

        avg_quality = np.mean([s["overall_quality"] for s in recent_stats])
        issue_count = sum(1 for s in recent_stats if s["issues"])

        if avg_quality > 0.8:
            status = "healthy"
        elif avg_quality > 0.5:
            status = "degraded"
        else:
            status = "critical"

        return {
            "status": status,
            "avg_quality": round(float(avg_quality), 2),
            "recent_issues": issue_count,
            "history_size": len(recent_stats),
        }

    def get_all_health(self) -> Dict[str, Any]:
        """获取所有传感器健康状态。"""
        health = {}
        for sensor_type in self._timestamps:
            health[sensor_type] = self.get_sensor_health(sensor_type)
        return health


__all__ = ["QualityChecker"]
