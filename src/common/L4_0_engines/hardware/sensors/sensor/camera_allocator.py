# -*- coding: utf-8 -*-
"""
摄像头用途动态分配器（Phase 6.7 P0-3）

对多路摄像头自动识别用途并分配语义 topic：
  camera/screen  → 屏幕学习路（对准屏幕, 高文本密度/静态内容占比高）
  camera/space   → 物理空间探测路（深度梯度/运动物体/景深散度大）
  camera/builtin → 笔记本自带路（保底角色, 持续采集备选）

设计原则（用户硬约束）:
  - 不硬编码 idx 与用途: 启动时对每路采集样本帧做特征打分 → 分配
  - 运行中周期重评估: 特征打分更新, 支持角色切换
  - L8 优雅降级: 单路帧不可用时跳过该路打分, 不 crash
  - L13 激活报告: get_activation_report() 逐路输出状态/用途/得分/原因

用法:

  from common.L4_0_engines.hardware.sensors.sensor.camera_allocator import CameraPurposeAllocator

  alloc = CameraPurposeAllocator()
  alloc.assign()               # 打分 → 分配 topic（调用 pool.set_camera_topic）
  alloc.re_evaluate()          # 周期重评估, 支持角色切换
  report = alloc.get_activation_report()
"""
from __future__ import annotations

import logging
import time
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
_logger = logging.getLogger(__name__)

_l = logging.getLogger("CameraPurposeAllocator")

# 语义用途 → 特征权重（screen: 文本密度优先; space: 运动+景深优先; builtin: 兜底）
PURPOSE_SCORES = {
    "screen": {"text_density": 1.0, "motion": 0.3, "depth_dispersion": 0.3},
    "space": {"text_density": 0.2, "motion": 1.0, "depth_dispersion": 1.0},
    "builtin": {"text_density": 0.1, "motion": 0.5, "depth_dispersion": 0.5},
}

SEMANTIC_TOPICS = {
    "screen": "camera/screen",
    "space": "camera/space",
    "builtin": "camera/builtin",
}


class CameraPurposeAllocator:
    """多路摄像头用途动态分配器"""

    def __init__(self, pool: Optional[UnifiedSensorPool] = None,
                 min_frames_for_decision: int = 2):
        self.pool = pool if pool is not None else UnifiedSensorPool.get_instance()
        self.min_frames = min_frames_for_decision
        self._prev_frames: Dict[str, np.ndarray] = {}   # topic → 上一帧(灰度)
        self._assignments: Dict[int, str] = {}           # camera_idx → purpose
        self._scores: Dict[int, Dict[str, float]] = {}   # camera_idx → {feature: score}
        self._history: Dict[int, List[Dict[str, Any]]] = {}
        self._last_assign_time: float = 0.0
        self._allocated_once = False
        self._errors: Dict[str, str] = {}

    # ── 特征提取（纯 numpy, 无重依赖） ──

    def _extract_features(self, frame: np.ndarray) -> Dict[str, float]:
        """从单帧提取用途判别特征

        Returns:
            {"text_density": 0..1, "motion": 0..1, "depth_dispersion": 0..1}
        """
        if frame is None:
            return {"text_density": 0.0, "motion": 0.0, "depth_dispersion": 0.0}
        try:
            if frame.ndim == 3:
                gray = np.mean(frame.astype(np.float32), axis=-1)
            else:
                gray = frame.astype(np.float32)

            # 文本密度: 高对比度小区域占比（近似 OCR 文本特征）
            edges = np.abs(np.diff(gray, axis=1))
            high_contrast = np.mean(edges > np.percentile(edges, 85)) if edges.size else 0.0
            text_density = float(min(1.0, high_contrast * 4.0))

            # 景深散度: 帧梯度方差（空间复杂度高 → 物理场景）
            grad = np.abs(np.gradient(gray))
            depth_dispersion = float(min(1.0, np.std(grad) / 30.0))

            # 运动量: 与上一帧差分（用调用方传入的 prev 帧对比）
            motion = 0.0  # 由 _score_frame 计算
            return {"text_density": text_density, "motion": motion, "depth_dispersion": depth_dispersion}
        except Exception as e:
            self._errors[f"feat_{len(self._errors)}"] = f"{type(e).__name__}: {e}"
            return {"text_density": 0.0, "motion": 0.0, "depth_dispersion": 0.0}

    def _motion_between(self, cur: np.ndarray, prev: Optional[np.ndarray]) -> float:
        """计算当前帧与上一帧的运动量 0..1"""
        if prev is None:
            return 0.0
        try:
            if cur.ndim == 3:
                cur_g = np.mean(cur.astype(np.float32), axis=-1)
            else:
                cur_g = cur.astype(np.float32)
            if prev.ndim == 3:
                prev_g = np.mean(prev.astype(np.float32), axis=-1)
            else:
                prev_g = prev.astype(np.float32)
            if cur_g.shape != prev_g.shape:
                return 0.0
            diff = np.abs(cur_g - prev_g)
            return float(min(1.0, np.mean(diff) / 30.0))
        except Exception as e:
            _logger.warning("_motion_between 执行失败: %s", e)
            return 0.0

    # ── 打分与分配 ──

    def _score_frame(self, camera_idx: int, topic: str, frame: np.ndarray) -> Dict[str, float]:
        feats = self._extract_features(frame)
        feats["motion"] = self._motion_between(frame, self._prev_frames.get(topic))
        self._prev_frames[topic] = frame
        return feats

    def _purpose_ranking(self) -> Dict[str, List[Tuple[int, float]]]:
        """对每路摄像头按用途打分排序

        Returns:
            {purpose: [(camera_idx, score), ...]} 降序
        """
        # 先收集每路的特征分
        per_cam: Dict[int, Dict[str, float]] = {}
        for camera_idx, topic in self._get_active_topics():
            frame = self._get_latest_frame(topic)
            if frame is None:
                per_cam[camera_idx] = {"text_density": 0.0, "motion": 0.0, "depth_dispersion": 0.0}
                continue
            per_cam[camera_idx] = self._score_frame(camera_idx, topic, frame)

        # 按用途加权打分 → 排序
        ranking: Dict[str, List[Tuple[int, float]]] = {}
        for purpose, weights in PURPOSE_SCORES.items():
            scored = []
            for camera_idx, feats in per_cam.items():
                s = sum(feats.get(k, 0.0) * w for k, w in weights.items())
                scored.append((camera_idx, s))
            scored.sort(key=lambda x: -x[1])
            ranking[purpose] = scored
        self._scores = per_cam
        return ranking

    def _assign_greedy(self, ranking: Dict[str, List[Tuple[int, float]]]) -> Dict[int, str]:
        """贪心分配: 依次为 screen → space → builtin 挑选最高分且未占用的路"""
        assigned: Dict[int, str] = {}
        used: set = set()
        for purpose in ("screen", "space", "builtin"):
            for camera_idx, _score in ranking.get(purpose, []):
                if camera_idx in used:
                    continue
                assigned[camera_idx] = purpose
                used.add(camera_idx)
                break
        # 兜底: 未分配的路 → builtin
        for camera_idx, topic in self._get_active_topics():
            if camera_idx not in assigned:
                assigned[camera_idx] = "builtin"
        return assigned

    def assign(self) -> Dict[int, str]:
        """执行一次分配（打分 → 贪心 → 写 pool topic 映射）

        Returns:
            {camera_idx: purpose}
        """
        ranking = self._purpose_ranking()
        assignments = self._assign_greedy(ranking)
        self._assignments = assignments

        # 写回硬件池 topic 映射（L8: 失败降级不 crash）
        applied: Dict[int, str] = {}
        try:
            from common.L4_0_engines.hardware.unified.hardware.pool import UnifiedHardwarePool
            pool_hw = UnifiedHardwarePool.get_instance()
            for camera_idx, purpose in assignments.items():
                topic = SEMANTIC_TOPICS.get(purpose, f"camera/rgb/{camera_idx}")
                if pool_hw.set_camera_topic(camera_idx, topic):
                    applied[camera_idx] = purpose
        except Exception as e:
            self._errors["apply"] = f"{type(e).__name__}: {e}"
            _l.warning("用途 topic 写入失败: %s", e)

        self._last_assign_time = time.time()
        self._allocated_once = True
        self._history.setdefault(len(self._history), {
            "time": self._last_assign_time, "assignments": dict(assignments),
        })
        _l.info("摄像头用途分配: %s", assignments)
        return assignments

    def re_evaluate(self) -> Optional[Dict[int, str]]:
        """周期重评估: 重新打分并分配（支持角色切换）

        仅当已有一次分配后才重评估; 无帧数据时返回 None。
        """
        if not self._allocated_once:
            return self.assign()
        active = self._get_active_topics()
        if not active:
            return None
        return self.assign()

    # ── 辅助 ──

    def _get_active_topics(self) -> List[Tuple[int, str]]:
        """获取当前活跃摄像头 idx → topic 映射（从硬件池/池子推导）"""
        try:
            from common.L4_0_engines.hardware.unified.hardware.pool import UnifiedHardwarePool
            pool_hw = UnifiedHardwarePool.get_instance()
            topics = pool_hw.get_camera_topic_map()
            if topics:
                return sorted((int(idx), topic) for idx, topic in topics.items())
        except Exception as e:
            _logger.warning("_get_active_topics 执行失败: %s", e)
        # 回退: 从传感器池已推入的 topic 推导
        pool_topics = self.pool.get_topics()
        result = []
        for t in pool_topics:
            if t.startswith("camera/rgb"):
                suffix = t.split("/")[-1]
                try:
                    idx = int(suffix)
                except ValueError as e:
                    _logger.warning("_get_active_topics 执行失败: %s", e)
                    idx = 0
                result.append((idx, t))
        return sorted(result)

    def _get_latest_frame(self, topic: str) -> Optional[np.ndarray]:
        frame = self.pool.get_latest(topic)
        if frame is None:
            return None
        data = frame.data
        if hasattr(data, "detach") and hasattr(data, "cpu"):
            try:
                data = data.detach().cpu().numpy()
            except Exception as e:
                _logger.warning("_get_latest_frame 执行失败: %s", e)
        return data if isinstance(data, np.ndarray) else None

    # ── 报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """逐路输出用途/特征分/状态（L13）"""
        active = self._get_active_topics()
        cameras = []
        for camera_idx, topic in active:
            purpose = self._assignments.get(camera_idx, "unassigned")
            feats = self._scores.get(camera_idx, {})
            cameras.append({
                "camera_idx": camera_idx,
                "topic": topic,
                "purpose": purpose,
                "semantic_topic": SEMANTIC_TOPICS.get(purpose, topic),
                "features": {k: round(v, 4) for k, v in feats.items()},
            })
        return {
            "module": "CameraPurposeAllocator (Phase 6.7 P0-3)",
            "allocated": self._allocated_once,
            "active_cameras": len(cameras),
            "cameras": cameras,
            "assignments": dict(self._assignments),
            "last_assign_time": self._last_assign_time,
            "errors": dict(self._errors),
        }


__all__ = [
    "CameraPurposeAllocator",
    "PURPOSE_SCORES",
    "SEMANTIC_TOPICS",
]
