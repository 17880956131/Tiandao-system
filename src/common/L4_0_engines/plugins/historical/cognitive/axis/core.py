# -*- coding: utf-8 -*-
"""
历史认知轴核心

# 提升归位记录（2026-07-07，P6）：
#   原位置: common.L2_0_tools.plugins.packages.historical.cognitive.axis.core
#   新位置: common.L4_0_engines.plugins.historical.cognitive.axis.core  (本文件)
#   原因:   BaseModule 子类是行为类（历史认知轴管理器），应在 L4 引擎层
#   依赖:   types/calendar/event 保留在 L2，通过绝对路径导入
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。
"""
from common.L3_0_base import BaseModule

import logging
from typing import Dict, Any, List, Optional

# 依赖保持在 L2，改用绝对导入
from common.L2_0_tools.plugins.packages.types import (
    HistoricalPeriod, HistoricalEvent, CognitiveStateSnapshot,
    AxisConfig, CalendarSystem
)
from common.L2_0_tools.plugins.packages.historical.cognitive.calendar.system import TimeCalibrationSystem
from common.L2_0_tools.plugins.packages.historical.cognitive.event.system import (
    EventManager, EventRelationshipTracker, SpatialTemporalIndexer
)


class HistoricalCognitiveAxisL428(BaseModule):
    """
    历史认知轴核心

    管理历史时期、事件和认知状态的时空轴
    """

    def __init__(self, config: Optional[AxisConfig] = None):
        self.logger = logging.getLogger('HistoricalCognitiveAxis')
        self.config = config or AxisConfig()

        # 核心组件
        self.time_calibration = TimeCalibrationSystem()
        self.event_manager = EventManager()
        self.relationship_tracker = EventRelationshipTracker()
        self.spatial_temporal_indexer = SpatialTemporalIndexer()

        # 历史时期
        self.periods: List[HistoricalPeriod] = []

        # 认知状态快照
        self.cognitive_snapshots: List[CognitiveStateSnapshot] = []

        # 当前状态
        self.current_period: Optional[str] = None
        self.current_year: int = 2000

    def initialize(self) -> Dict[str, Any]:
        """初始化"""
        self.logger.info("初始化历史认知轴...")
        self._setup_default_periods()
        return {"status": "success", "message": "初始化完成"}

    def _setup_default_periods(self):
        """设置默认时期"""
        self.periods = [
            HistoricalPeriod(
                name="现代",
                start_year=1900,
                end_year=2100,
                description="现代社会"
            ),
            HistoricalPeriod(
                name="近代",
                start_year=1500,
                end_year=1900,
                description="近代社会"
            ),
            HistoricalPeriod(
                name="古代",
                start_year=-3000,
                end_year=1500,
                description="古代社会"
            )
        ]

    def add_period(self, period: HistoricalPeriod) -> bool:
        """添加时期"""
        try:
            self.periods.append(period)
            self.logger.info("添加时期: %s", period.name)
            return True
        except Exception as e:
            self.logger.error("添加时期失败: %s", e)
            return False

    def get_period_by_year(self, year: int) -> Optional[HistoricalPeriod]:
        """根据年份获取时期"""
        for period in self.periods:
            if period.start_year <= year <= period.end_year:
                return period
        return None

    def add_event(self, event: HistoricalEvent) -> bool:
        """添加事件"""
        success = self.event_manager.add_event(event)
        if success:
            self.spatial_temporal_indexer.index_event(event)
        return success

    def get_event(self, event_id: str) -> Optional[HistoricalEvent]:
        """获取事件"""
        return self.event_manager.get_event(event_id)

    def query_events(
        self,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        keyword: Optional[str] = None
    ) -> List[HistoricalEvent]:
        """查询事件"""
        if start_year is not None and end_year is not None:
            return self.event_manager.get_events_by_period(start_year, end_year)
        elif keyword is not None:
            return self.event_manager.get_events_by_keyword(keyword)
        return list(self.event_manager.events.values())

    def create_cognitive_snapshot(self) -> CognitiveStateSnapshot:
        """创建认知快照"""
        snapshot = CognitiveStateSnapshot(
            timestamp=0,
            period=self.current_period or "unknown",
            active_events=[],
            cognitive_load=0.0,
            attention_focus=""
        )
        self.cognitive_snapshots.append(snapshot)
        return snapshot

    def calibrate_time(
        self, year: int, month: int = 1, day: int = 1,
        target_system: CalendarSystem = CalendarSystem.WESTERN
    ) -> Dict[str, Any]:
        """校准时间"""
        return self.time_calibration.calibrate_time(
            year, month, day,
            CalendarSystem.WESTERN,
            target_system
        )

    def convert_calendar(
        self, year: int,
        source_system: CalendarSystem,
        target_system: CalendarSystem
    ) -> Dict[str, Any]:
        """转换日历"""
        # CalendarConverter 需要单独导入，这里简化实现
        return {"year": year, "source": str(source_system), "target": str(target_system)}

    def get_timeline(self, start_year: int, end_year: int) -> List[Dict[str, Any]]:
        """获取时间线"""
        events = self.event_manager.get_events_by_period(start_year, end_year)
        timeline = []

        for event in sorted(events, key=lambda e: e.year):
            timeline.append({
                'year': event.year,
                'event_id': event.event_id,
                'name': event.name,
                'description': event.description
            })

        return timeline

    def analyze_period_transitions(self) -> List[Dict[str, Any]]:
        """分析时期转换"""
        transitions = []

        sorted_periods = sorted(self.periods, key=lambda p: p.start_year)

        for i in range(len(sorted_periods) - 1):
            current = sorted_periods[i]
            next_period = sorted_periods[i + 1]

            events_in_transition = self.event_manager.get_events_by_period(
                current.end_year - 10,
                next_period.start_year + 10
            )

            transitions.append({
                'from_period': current.name,
                'to_period': next_period.name,
                'transition_year': next_period.start_year,
                'events_count': len(events_in_transition),
                'events': [e.name for e in events_in_transition[:5]]
            })

        return transitions

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'total_periods': len(self.periods),
            'total_events': len(self.event_manager.events),
            'total_relationships': len(self.event_manager.relationships),
            'total_snapshots': len(self.cognitive_snapshots),
            'current_period': self.current_period,
            'current_year': self.current_year
        }