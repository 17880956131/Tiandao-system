# -*- coding: utf-8 -*-
"""
预处理管道主类 — 统一调度所有预处理组件
======================================

将标准化、质量检查、时间对齐、特征提取串联成完整管道。

架构:
  raw_data → StandardizedFrame → QualityChecker → TimeAligner → FeatureExtractor → Result

用法:
    pipeline = PreprocessingPipeline()
    result = pipeline.process(raw_image, sensor_type="camera")
"""
from __future__ import annotations

import time
import hashlib
import numpy as np
import torch
from typing import Optional, Dict, Any, List, Union
from .standardized_frame import StandardizedFrame
from .time_aligner import MultiSensorTimeAligner
from .quality_checker import QualityChecker
from .feature_extractor import FeatureExtractor

from common.L3_0_base.hardware.lru_cache import PlainLRUCache
import logging
_logger = logging.getLogger(__name__)

# P1038 收敛④：复用共享裸值 LRU，保留私有别名兼容本文件旧引用（规则 V）
_LRUCache = PlainLRUCache


class PreprocessingPipeline:
    """
    预处理管道主类。
    
    统一调度所有预处理组件，提供一站式传感器数据处理接口。
    """

    def __init__(
        self,
        window_size_ms: int = 33,
        max_cache_size: int = 100,
        primary_sensor: str = "camera",
        expected_fps: float = 30.0,
        enable_quality_check: bool = True,
        enable_time_align: bool = True,
        enable_feature_extraction: bool = True,
        image_feature_dim: int = 128,
        audio_feature_dim: int = 128,
        touch_feature_dim: int = 64,
        enable_feature_cache: bool = True,
        feature_cache_size: int = 256,
        enable_dedup: bool = True,
        min_quality_score: float = 0.3,
        discard_low_quality: bool = True,
    ):
        self.enable_quality_check = enable_quality_check
        self.enable_time_align = enable_time_align
        self.enable_feature_extraction = enable_feature_extraction
        self.enable_feature_cache = enable_feature_cache
        self.enable_dedup = enable_dedup
        self.min_quality_score = min_quality_score
        self.discard_low_quality = discard_low_quality

        self._time_aligner = MultiSensorTimeAligner(
            window_size_ms=window_size_ms,
            max_cache_size=max_cache_size,
            primary_sensor=primary_sensor,
        )

        self._quality_checker = QualityChecker(
            expected_fps=expected_fps,
            max_frame_interval_ms=100.0,
            enable_dedup=enable_dedup,
            min_quality_score=min_quality_score,
        )

        self._feature_extractor = FeatureExtractor(
            image_feature_dim=image_feature_dim,
            audio_feature_dim=audio_feature_dim,
            touch_feature_dim=touch_feature_dim,
        )

        self._feature_cache = _LRUCache(max_size=feature_cache_size) if enable_feature_cache else None

        self._latest_frames: Dict[str, StandardizedFrame] = {}
        self._latest_features: Dict[str, Any] = {}
        self._stats: Dict[str, Any] = {
            "total_frames_processed": 0,
            "frames_by_type": {},
            "avg_latency_ms": 0.0,
            "quality_issues": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "is_duplicate": 0,
            "discarded": 0,
        }

    def process(
        self,
        raw_data: Union[np.ndarray, torch.Tensor],
        sensor_type: str,
        timestamp_ns: Optional[int] = None,
        source: str = "unknown",
    ) -> Dict[str, Any]:
        """处理单帧传感器数据。"""
        t0 = time.perf_counter()

        if timestamp_ns is None:
            timestamp_ns = int(time.time_ns())

        frame = self._standardize(raw_data, sensor_type, timestamp_ns, source)

        quality_results = {}
        if self.enable_quality_check:
            quality_results = self._quality_checker.check_frame(frame)

        is_duplicate = bool(quality_results.get("is_duplicate", False))
        discarded = False
        if self.enable_quality_check and self.discard_low_quality:
            discarded = self._quality_checker.should_discard(quality_results)
        self._stats["is_duplicate"] = self._stats.get("is_duplicate", 0) + (1 if is_duplicate else 0)
        if discarded:
            self._stats["discarded"] = self._stats.get("discarded", 0) + 1
        # 数据权重：质检分 × 重复降权系数（供下游采样降权，保留透传）
        weight = round(float(quality_results.get("overall_quality", 1.0) or 1.0), 2)
        if is_duplicate:
            weight = round(weight * 0.8, 2)
        frame.quality_score = weight

        if self.enable_time_align:
            self._time_aligner.add_frame(frame)

        features = {}
        if self.enable_feature_extraction:
            cache_key = None
            if self._feature_cache is not None:
                cache_key = self._make_cache_key(raw_data, sensor_type)
                cached = self._feature_cache.get(cache_key)
                if cached is not None:
                    features = cached
                    self._stats["cache_hits"] += 1
                else:
                    self._stats["cache_misses"] += 1

            if not features:
                features = self._feature_extractor.extract(frame)
                if self._feature_cache is not None and cache_key:
                    self._feature_cache.put(cache_key, features)

        self._latest_frames[sensor_type] = frame
        if features:
            self._latest_features[sensor_type] = features

        latency_ms = (time.perf_counter() - t0) * 1000
        self._update_stats(sensor_type, latency_ms, quality_results)

        return {
            "frame": frame,
            "quality": quality_results,
            "features": features,
            "latency_ms": round(latency_ms, 2),
            "timestamp_ns": timestamp_ns,
            "is_duplicate": is_duplicate,
            "discarded": discarded,
            "weight": weight,
        }

    @staticmethod
    def _make_cache_key(raw_data: Union[np.ndarray, torch.Tensor], sensor_type: str) -> str:
        """生成数据的缓存键（快速哈希）"""
        try:
            if isinstance(raw_data, torch.Tensor):
                data = raw_data.detach().cpu().numpy()
            else:
                data = np.asarray(raw_data)
            data_bytes = data.tobytes()
            sample = data_bytes[:256] + data_bytes[-256:] if len(data_bytes) > 512 else data_bytes
            h = hashlib.md5(sample).hexdigest()
            return f"{sensor_type}_{h}_{data.size}_{data.dtype}"
        except Exception as e:
            _logger.warning("_make_cache_key 执行失败: %s", e)
            return f"{sensor_type}_{id(raw_data)}_{time.time_ns()}"

    def _standardize(
        self,
        raw_data: Union[np.ndarray, torch.Tensor],
        sensor_type: str,
        timestamp_ns: int,
        source: str,
    ) -> StandardizedFrame:
        """标准化原始数据。"""
        if sensor_type == "camera":
            return StandardizedFrame.from_camera(raw_data, timestamp_ns, source)
        elif sensor_type == "audio":
            return StandardizedFrame.from_audio(raw_data, timestamp_ns, source)
        elif sensor_type == "touch":
            return StandardizedFrame.from_touch(raw_data, timestamp_ns, source)
        else:
            return StandardizedFrame.from_generic(sensor_type, raw_data, timestamp_ns, source)

    def get_aligned_frames(
        self, target_timestamp_ns: Optional[int] = None
    ) -> Dict[str, StandardizedFrame]:
        """获取时间对齐后的帧。"""
        if not self.enable_time_align:
            return self._latest_frames.copy()
        return self._time_aligner.get_aligned_frames(target_timestamp_ns)

    def get_sync_quality(
        self, target_timestamp_ns: Optional[int] = None
    ) -> Dict[str, float]:
        """获取同步质量评估。"""
        if not self.enable_time_align:
            return {k: 1.0 for k in self._latest_frames}
        return self._time_aligner.get_sync_quality(target_timestamp_ns)

    def get_sensor_health(self, sensor_type: str) -> Dict[str, Any]:
        """获取传感器健康状态。"""
        if not self.enable_quality_check:
            return {"status": "unknown"}
        return self._quality_checker.get_sensor_health(sensor_type)

    def get_all_health(self) -> Dict[str, Any]:
        """获取所有传感器健康状态。"""
        if not self.enable_quality_check:
            return {}
        return self._quality_checker.get_all_health()

    def get_latest_feature_vector(
        self, sensor_type: str
    ) -> Optional[torch.Tensor]:
        """获取最新特征向量。"""
        features = self._latest_features.get(sensor_type)
        if features and "feature_vector" in features:
            return features["feature_vector"]
        return None

    def get_latest_frame(self, sensor_type: str) -> Optional[StandardizedFrame]:
        """获取最新帧。"""
        return self._latest_frames.get(sensor_type)

    def _update_stats(
        self, sensor_type: str, latency_ms: float, quality_results: Dict[str, Any]
    ) -> None:
        """更新统计信息。"""
        self._stats["total_frames_processed"] += 1
        self._stats["frames_by_type"][sensor_type] = (
            self._stats["frames_by_type"].get(sensor_type, 0) + 1
        )

        current_avg = self._stats["avg_latency_ms"]
        n = self._stats["total_frames_processed"]
        self._stats["avg_latency_ms"] = (current_avg * (n - 1) + latency_ms) / n

        if quality_results.get("issues"):
            self._stats["quality_issues"] += len(quality_results["issues"])

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        stats = {
            **self._stats,
            "time_aligner_stats": self._time_aligner.get_stats(),
            "health_status": self.get_all_health(),
        }
        if self._feature_cache is not None:
            stats["feature_cache"] = {
                "size": len(self._feature_cache),
                "max_size": self._feature_cache._max_size,
                "hit_rate": round(self._feature_cache.hit_rate, 4),
                "hits": self._feature_cache.hits,
                "misses": self._feature_cache.misses,
            }
        return stats

    def clear(self) -> None:
        """清空所有状态。"""
        self._time_aligner.clear()
        self._latest_frames.clear()
        self._latest_features.clear()
        if self._feature_cache is not None:
            self._feature_cache.clear()
        self._stats = {
            "total_frames_processed": 0,
            "frames_by_type": {},
            "avg_latency_ms": 0.0,
            "quality_issues": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def batch_process(
        self,
        batch_data: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """批量处理多帧数据。"""
        results = []
        for item in batch_data:
            result = self.process(
                raw_data=item["data"],
                sensor_type=item["sensor_type"],
                timestamp_ns=item.get("timestamp_ns"),
                source=item.get("source", "unknown"),
            )
            results.append(result)
        return results


__all__ = ["PreprocessingPipeline"]
