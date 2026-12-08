# -*- coding: utf-8 -*-
"""
事件系统模块

提供历史事件管理和关系追踪功能
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from typing import Dict, List, Optional, Set
from collections import defaultdict
from common.L1_0_definitions.types.training.core_types import (
    HistoricalEvent, EventRelationship, SpatialTemporalFactIndex
)
from common.L2_0_tools.plugins.packages.types import EventRelationshipType


class EventManager(ToolBase):
    """事件管理器"""

    def __init__(self):
        self.logger = logging.getLogger('EventManager')
        self.events: Dict[str, HistoricalEvent] = {}
        self.relationships: List[EventRelationship] = []
        self.event_index: Dict[str, List[str]] = defaultdict(list)

    def add_event(self, event: HistoricalEvent) -> bool:
        """添加事件"""
        try:
            self.events[event.event_id] = event
            self.event_index[event.name].append(event.event_id)
            self.logger.info("添加事件: %s", event.name)
            return True
        except Exception as e:
            self.logger.error("添加事件失败: %s", e)
            return False

    def get_event(self, event_id: str) -> Optional[HistoricalEvent]:
        """获取事件"""
        return self.events.get(event_id)

    def get_events_by_period(self, start_year: int, end_year: int) -> List[HistoricalEvent]:
        """获取指定时期的事件"""
        return [
            event for event in self.events.values()
            if start_year <= event.year <= end_year
        ]

    def get_events_by_keyword(self, keyword: str) -> List[HistoricalEvent]:
        """通过关键词获取事件"""
        event_ids = self.event_index.get(keyword, [])
        return [self.events[eid] for eid in event_ids if eid in self.events]

    def add_relationship(self, relationship: EventRelationship) -> bool:
        """添加事件关系"""
        try:
            self.relationships.append(relationship)
            return True
        except Exception as e:
            self.logger.error("添加关系失败: %s", e)
            return False

    def get_related_events(self, event_id: str) -> List[str]:
        """获取相关事件"""
        related = []
        for rel in self.relationships:
            if rel.source_event_id == event_id:
                related.append(rel.target_event_id)
            elif rel.target_event_id == event_id:
                related.append(rel.source_event_id)
        return related

    def get_events_by_type(self, relationship_type: EventRelationshipType) -> List[EventRelationship]:
        """获取指定类型的关系"""
        return [
            rel for rel in self.relationships
            if rel.relationship_type == relationship_type
        ]

    def remove_event(self, event_id: str) -> bool:
        """移除事件"""
        if event_id in self.events:
            del self.events[event_id]
            self.relationships = [
                rel for rel in self.relationships
                if rel.source_event_id != event_id and rel.target_event_id != event_id
            ]
            return True
        return False


class EventRelationshipTracker(ToolBase):
    """事件关系追踪器"""

    def __init__(self):
        self.logger = logging.getLogger('EventRelationshipTracker')
        self.relationships: List[EventRelationship] = []
        self.relationship_strengths: Dict[Tuple[str, str], float] = {}

    def track_relationship(self, relationship: EventRelationship) -> None:
        """追踪关系"""
        self.relationships.append(relationship)
        key = (relationship.source_event_id, relationship.target_event_id)
        self.relationship_strengths[key] = relationship.strength

    def get_relationship_strength(
        self, event_id1: str, event_id2: str
    ) -> float:
        """获取关系强度"""
        key = (event_id1, event_id2)
        reverse_key = (event_id2, event_id1)
        return self.relationship_strengths.get(key, self.relationship_strengths.get(reverse_key, 0.0))

    def find_connected_events(self, event_id: str, max_depth: int = 2) -> Set[str]:
        """查找连接的事件"""
        connected = set()
        to_visit = [(event_id, 0)]

        while to_visit:
            current_id, depth = to_visit.pop(0)
            if depth >= max_depth:
                continue

            for rel in self.relationships:
                if rel.source_event_id == current_id and rel.target_event_id not in connected:
                    connected.add(rel.target_event_id)
                    to_visit.append((rel.target_event_id, depth + 1))
                elif rel.target_event_id == current_id and rel.source_event_id not in connected:
                    connected.add(rel.source_event_id)
                    to_visit.append((rel.source_event_id, depth + 1))

        return connected

    def get_causal_chain(self, event_id: str) -> List[str]:
        """获取因果链"""
        chain = []
        current_id = event_id

        while True:
            found = False
            for rel in self.relationships:
                if (rel.source_event_id == current_id and
                        rel.relationship_type == EventRelationshipType.CAUSAL):
                    chain.append(rel.target_event_id)
                    current_id = rel.target_event_id
                    found = True
                    break
            if not found:
                break

        return chain


class SpatialTemporalIndexer(ToolBase):
    """时空索引器"""

    def __init__(self):
        self.logger = logging.getLogger('SpatialTemporalIndexer')
        self.index = SpatialTemporalFactIndex()

    def index_event(self, event: HistoricalEvent) -> None:
        """索引事件"""
        if event.year:
            if event.year not in self.index.temporal_index:
                self.index.temporal_index[event.year] = []
            self.index.temporal_index[event.year].append(event.event_id)

        if event.coordinate and event.coordinate.space_region:
            region = event.coordinate.space_region
            if region not in self.index.spatial_index:
                self.index.spatial_index[region] = []
            self.index.spatial_index[region].append(event.event_id)

    def search_by_location(self, region: str) -> List[str]:
        """按位置搜索"""
        return self.index.spatial_index.get(region, [])

    def search_by_time(self, year: int) -> List[str]:
        """按时间搜索"""
        return self.index.temporal_index.get(year, [])

    def search_by_period(self, start_year: int, end_year: int) -> List[str]:
        """按时期搜索"""
        result = []
        for year in range(start_year, end_year + 1):
            result.extend(self.index.temporal_index.get(year, []))
        return result

    def build_keyword_index(self, events: List[HistoricalEvent]) -> None:
        """构建关键词索引"""
        for event in events:
            keywords = event.name.split() + event.description.split()
            for keyword in keywords:
                if len(keyword) > 2:
                    if keyword not in self.index.keyword_index:
                        self.index.keyword_index[keyword] = []
                    self.index.keyword_index[keyword].append(event.event_id)

    def search_by_keyword(self, keyword: str) -> List[str]:
        """按关键词搜索"""
        return self.index.keyword_index.get(keyword, [])
