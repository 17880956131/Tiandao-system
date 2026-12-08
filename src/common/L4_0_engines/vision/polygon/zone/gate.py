# -*- coding: utf-8 -*-
"""
多边形区域注意力门控 — 对标 Supervision sv.PolygonZone
==========================================================

对标 Supervision (Roboflow) 的核心功能:

  sv.PolygonZone 能力:
    - 定义任意多边形区域
    - 检测进入/离开/停留
    - 触发计数 + 事件过滤
    - 与 ByteTrack 联动 (基于 tracker_id)

  Tiandao 增强:
    - 区域触发 → attention_gate 联动
    - 进入/离开/停留 → 三种注意力模式
    - 计数统计 → 认知矩阵注入
    - 与 MultiSourceGate 协同: 区域有人 → 视觉权重↑

  对标 Claude HUD 的 tool activity:
    "◐ Zone: entry_area ◐ 3 inside | +5 entered | -2 left"

用法:
  gate = PolygonZoneGate("entry_zone", polygon_points,
                          triggers=["enter", "dwell"])
  dets = tracker.update(dets)  # ByteTrack 后
  events = gate.update(dets)
  # events = [{type:"enter", track_id:3, position:(120,340)}, ...]
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.vision.zone_types import (
    ZoneEventType, AttentionMode,
)
from common.L1_0_definitions.types.vision.polygon_zone_types import ZoneState

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ZoneEvent:
    """区域事件"""
    event_type: ZoneEventType
    track_id: int = -1
    class_id: int = -1
    class_name: str = ""
    position: Tuple[float, float] = (0.0, 0.0)
    confidence: float = 0.0
    timestamp: float = 0.0
    frame: int = 0
    zone_name: str = ""

    def to_dict(self) -> Dict:
        return {
            "type": self.event_type.value,
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "position": list(self.position),
            "confidence": round(self.confidence, 3),
            "zone": self.zone_name,
        }


class PolygonZoneGate(BaseModule):
    """多边形区域注意力门控 — 对标 sv.PolygonZone

    将 Supervision 的区域触发与 Tiandao 的 attention_gate 联动。

    用法:
      zone = PolygonZoneGate("entrance", np.array([
          [100, 100], [300, 100], [300, 300], [100, 300]
      ]), triggers=["enter", "dwell"])
      events = zone.update(detections_with_tracker_id)
      print(zone.render_hud_line())
    """

    def __init__(self,
                  name: str,
                  polygon: np.ndarray,
                  triggers: List[str] = None,
                  attention_mode_on_enter: str = "focused",
                  attention_mode_on_alert: str = "alert",
                  dwell_seconds: float = 3.0):
        """
        Args:
            name: 区域名称
            polygon: (K, 2) 多边形顶点
            triggers: 触发的检测事件 ["enter", "leave", "dwell", "cross"]
            attention_mode_on_enter: 有人进入时的注意力模式
            attention_mode_on_alert: 异常时的注意力模式
            dwell_seconds: 停留触发阈值 (秒)
        """
        self.name = name
        self.polygon = np.asarray(polygon, dtype=np.float32)
        self.triggers = triggers or ["enter", "leave"]
        self.attention_mode_on_enter = attention_mode_on_enter
        self.attention_mode_on_alert = attention_mode_on_alert
        self.dwell_seconds = dwell_seconds

        self._state = ZoneState(
            name=name, polygon=self.polygon,
            dwell_threshold_s=dwell_seconds,
        )
        self._current_attention_mode = "scanning"
        self._frame_count = 0
        self._dwell_start: Dict[int, float] = {}

    def update(self, detections) -> List[ZoneEvent]:
        """更新区域状态 — 对标 sv.PolygonZone.trigger()

        Args:
            detections: Detections 对象 (需含 tracker_id)

        Returns:
            events: 触发的事件列表
        """
        self._frame_count += 1
        events = []

        if len(detections) == 0 or detections.tracker_id is None:
            return events

        # 1. 检测区域内目标
        inside_mask = self._points_in_polygon(detections.center)
        inside_tids = set(detections.tracker_id[inside_mask].tolist())
        prev_tids = set(self._state.inside_track_ids)

        # 2. 进入事件
        new_tids = inside_tids - prev_tids
        for tid in new_tids:
            idx = np.where(detections.tracker_id == tid)[0][0]
            event = ZoneEvent(
                event_type=ZoneEventType.ENTER,
                track_id=int(tid),
                class_id=int(detections.class_id[idx]),
                position=tuple(detections.center[idx].tolist()),
                confidence=float(detections.confidence[idx]),
                frame=self._frame_count,
                zone_name=self.name,
            )
            events.append(event)
            self._state.entered_history.append(event)
            self._state.total_entered += 1
            self._dwell_start[tid] = self._frame_count

            if "enter" in self.triggers:
                self._current_attention_mode = self.attention_mode_on_enter

        # 3. 离开事件
        left_tids = prev_tids - inside_tids
        for tid in left_tids:
            event = ZoneEvent(
                event_type=ZoneEventType.LEAVE,
                track_id=int(tid),
                frame=self._frame_count,
                zone_name=self.name,
            )
            events.append(event)
            self._state.left_history.append(event)
            self._state.total_left += 1
            self._dwell_start.pop(tid, None)

            if "leave" in self.triggers:
                self._current_attention_mode = "scanning"

        # 4. 停留检测
        if "dwell" in self.triggers:
            dwell_threshold_frames = max(1, int(self.dwell_seconds * 30))
            for tid in inside_tids:
                if tid in self._dwell_start:
                    elapsed = self._frame_count - self._dwell_start[tid]
                    if elapsed >= dwell_threshold_frames and elapsed < dwell_threshold_frames + 5:
                        idx = np.where(detections.tracker_id == tid)[0][0]
                        event = ZoneEvent(
                            event_type=ZoneEventType.DWELL,
                            track_id=int(tid),
                            class_id=int(detections.class_id[idx]),
                            position=tuple(detections.center[idx].tolist()),
                            frame=self._frame_count,
                            zone_name=self.name,
                        )
                        events.append(event)

        # 5. 更新状态
        self._state.inside_track_ids = list(inside_tids)
        self._state.dwell_count = sum(
            1 for tid in inside_tids
            if tid in self._dwell_start
            and (self._frame_count - self._dwell_start[tid])
            >= int(self.dwell_seconds * 30)
        )

        # 6. 告警: 无 tracker 的高置信度目标进入
        for e in events:
            if e.event_type == ZoneEventType.ENTER and e.track_id == -1 and e.confidence > 0.85:
                self._current_attention_mode = "alert"

        return events

    def get_attention_weight(self) -> Dict[str, float]:
        """获取注意力门控权重 — 供 MultiSourceGate 集成

        对标 Supervision → Tiandao attention_gate 联动的核心接口。
        """
        mode = self._current_attention_mode
        inside = len(self._state.inside_track_ids)

        if mode == "alert":
            return {"visual": 0.6, "knowledge": 0.3, "physics": 0.1}
        elif mode == "focused":
            weight = min(0.7, 0.35 + inside * 0.1)
            return {"visual": weight, "knowledge": 0.3, "physics": 0.3}
        else:
            return {"visual": 0.2, "knowledge": 0.4, "physics": 0.4}

    def get_summary(self) -> Dict[str, Any]:
        """区域状态摘要"""
        return {
            "name": self.name,
            "inside_count": len(self._state.inside_track_ids),
            "total_entered": self._state.total_entered,
            "total_left": self._state.total_left,
            "dwell_count": self._state.dwell_count,
            "attention_mode": self._current_attention_mode,
            "attention_weights": self.get_attention_weight(),
            "frame_count": self._frame_count,
        }

    def render_hud_line(self) -> str:
        """渲染为 HUD 行 — 对标 Claude HUD tool activity"""
        s = self._state
        inside = len(s.inside_track_ids)
        icons = {"focused": "◎", "scanning": "○", "alert": "⚠", "idle": "·"}
        icon = icons.get(self._current_attention_mode, "○")
        return (
            f"{icon} 区域:{self.name} "
            f"内:{inside} "
            f"进:{s.total_entered} "
            f"出:{s.total_left}"
        )

    def reset(self):
        self._state = ZoneState(name=self.name, polygon=self.polygon)
        self._current_attention_mode = "scanning"
        self._frame_count = 0
        self._dwell_start.clear()

    def _points_in_polygon(self, points: np.ndarray) -> np.ndarray:
        """射线法判断点是否在多边形内"""
        x, y = points[:, 0], points[:, 1]
        poly = self.polygon
        n = len(poly)

        inside = np.zeros(len(points), dtype=bool)
        for i in range(n):
            j = (i + 1) % n
            xi, yi = poly[i]
            xj, yj = poly[j]

            intersect = ((yi > y) != (yj > y)) & (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-10) + xi
            )
            inside ^= intersect

        return inside

    @classmethod
    def from_rect(cls, name: str, x1: int, y1: int, x2: int, y2: int,
                   **kwargs) -> "PolygonZoneGate":
        """从矩形快速创建区域"""
        polygon = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ], dtype=np.float32)
        return cls(name, polygon, **kwargs)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "frame_count": self._frame_count,
            "inside_count": len(self._state.inside_track_ids),
            "total_entered": self._state.total_entered,
            "total_left": self._state.total_left,
            "dwell_count": self._state.dwell_count,
            "attention_mode": self._current_attention_mode,
        }


class ZoneManager(BaseModule):
    """多区域管理器 — 对标 Supervision 多区域联动

    管理多个 PolygonZoneGate, 提供统一查询接口。
    """

    def __init__(self):
        self._zones: Dict[str, PolygonZoneGate] = {}
        self._update_count = 0

    def add_zone(self, zone: PolygonZoneGate):
        self._zones[zone.name] = zone

    def remove_zone(self, name: str):
        self._zones.pop(name, None)

    def update_all(self, detections) -> Dict[str, List[ZoneEvent]]:
        """更新所有区域"""
        self._update_count += 1
        all_events = {}
        for name, zone in self._zones.items():
            events = zone.update(detections)
            if events:
                all_events[name] = events
        return all_events

    def get_combined_attention(self) -> Dict[str, float]:
        """合并所有区域的注意力权重 — 取最活跃区域"""
        best_mode = "scanning"
        best_inside = 0
        best_weights = {"visual": 0.35, "knowledge": 0.30, "physics": 0.35}

        for zone in self._zones.values():
            w = zone.get_attention_weight()
            mode = zone.get_summary()["attention_mode"]
            inside = zone.get_summary()["inside_count"]

            if mode == "alert" or (mode == "focused" and inside > best_inside):
                best_mode = mode
                best_inside = inside
                best_weights = w

        best_weights["_mode"] = best_mode
        return best_weights

    def render_hud_lines(self) -> List[str]:
        return [z.render_hud_line() for z in self._zones.values()]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_zones": len(self._zones),
            "update_count": self._update_count,
            "zones": {
                name: z.get_summary() for name, z in self._zones.items()
            },
        }


__all__ = [
    "PolygonZoneGate", "ZoneManager", "ZoneEvent",
    "ZoneEventType", "AttentionMode", "ZoneState",
]
