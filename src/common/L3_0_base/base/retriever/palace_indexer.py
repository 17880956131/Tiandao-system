# -*- coding: utf-8 -*-
"""
宫殿索引器 — Wing/Room/Drawer 三层层级索引
=============================================

对标 MemPalace (55K⭐, MIT, v3.4.0) 的宫殿隐喻:

  MemPalace 结构:
    Palace  → Wings  → Rooms  → Drawers (逐字对话)
    宫殿     翼(项目)   房间(话题)  抽屉(原文)

  Tiandao 映射:
    SliceManager  → FeatureSlice  → 概念切片
    PalaceIndexer  → Wing/Room/Drawer → 三层语义导航

  Wing  (翼):   概念族 / Agent / 项目   → 顶层分组
  Room  (房间): 子概念 / 模式 / 话题    → 中层分类
  Drawer (抽屉): 认知快照 / 对话原文     → 底层存储 (FeatureSlice)

  对标 MemPalace 的 scope 搜索:
    "只在 project_X 的 topic_A 中搜索" → PalaceIndexer.scoped_search()

用法:
  idx = PalaceIndexer(slice_manager)
  idx.register_wing("D2NN", description="衍射神经网络")
  idx.add_room("D2NN", "propagation", "光传播模式")
  idx.checkin("D2NN", "propagation", slice_id="snap_001", content="...")
  results = idx.scoped_search("传播距离", wing="D2NN")
"""


from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule
from common.L1_0_definitions.types.infra.palace_indexer_types import ScopedSearchResult

import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════

@dataclass
class Wing:
    """翼 — 对标 MemPalace Wing"""
    wing_id: str
    name: str
    description: str = ""
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    room_count: int = 0
    drawer_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "wing_id": self.wing_id, "name": self.name,
            "description": self.description,
            "room_count": self.room_count,
            "drawer_count": self.drawer_count,
        }


@dataclass
class Room:
    """房间 — 对标 MemPalace Room"""
    room_id: str
    wing_id: str
    name: str
    description: str = ""
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    drawer_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "room_id": self.room_id, "wing_id": self.wing_id,
            "name": self.name, "description": self.description,
            "drawer_count": self.drawer_count,
        }


@dataclass
class Drawer:
    """抽屉 — 对标 MemPalace Drawer (逐字存储)"""
    drawer_id: str
    wing_id: str
    room_id: str
    content: str                      # 原文 (对标 MemPalace 的 verbatim text)
    slice_id: str = ""               # 关联的 FeatureSlice ID
    timestamp: float = field(default_factory=time.time)
    token_count: int = 0             # 原文长度
    metadata: Dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_access: float = 0.0

    def touch(self):
        self.access_count += 1
        self.last_access = time.time()


# ═══════════════════════════════════════════════
#  PalaceIndexer
# ═══════════════════════════════════════════════

class PalaceIndexer(BaseModule):
    """宫殿索引器 — 对标 MemPalace 的 Palace 架构

    三层: Wing → Room → Drawer
    搜索支持限定域 (只搜某个 Wing 的某个 Room)
    """

    def __init__(self, slice_manager=None, max_drawers_per_room: int = 500):
        self._wings: Dict[str, Wing] = {}
        self._rooms: Dict[str, Room] = {}
        self._drawers: Dict[str, Drawer] = {}
        self._wing_rooms: Dict[str, List[str]] = defaultdict(list)
        self._room_drawers: Dict[str, List[str]] = defaultdict(list)
        self._slice_manager = slice_manager
        self._max_drawers = max_drawers_per_room
        self._index_count = 0

        # 关键词倒排索引
        self._keyword_index: Dict[str, Set[str]] = defaultdict(set)

    def register_wing(self, name: str, description: str = "",
                       metadata: Dict = None) -> str:
        """注册翼 — 对标 MemPalace 的 wing 创建"""
        wing_id = f"wing_{name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:4]}"
        self._wings[wing_id] = Wing(
            wing_id=wing_id, name=name,
            description=description,
            metadata=metadata or {},
        )
        return wing_id

    def add_room(self, wing_id: str, name: str,
                  description: str = "",
                  metadata: Dict = None) -> str:
        """在翼下添加房间 — 对标 MemPalace Room"""
        if wing_id not in self._wings:
            raise KeyError(f"翼不存在: {wing_id}")

        room_id = f"{wing_id}_room_{name.lower().replace(' ','_')}"
        self._rooms[room_id] = Room(
            room_id=room_id, wing_id=wing_id,
            name=name, description=description,
            metadata=metadata or {},
        )
        self._wing_rooms[wing_id].append(room_id)
        self._wings[wing_id].room_count += 1
        return room_id

    def checkin(self, wing_id: str, room_id: str,
                 content: str, slice_id: str = "",
                 metadata: Dict = None) -> str:
        """存入抽屉 — 对标 MemPalace Drawer 逐字存储

        Args:
            wing_id: 翼 ID
            room_id: 房间 ID
            content: 原文内容 (对标 MemPalace 绝不摘要)
            slice_id: 关联的 FeatureSlice ID
            metadata: 附加元数据

        Returns:
            drawer_id
        """
        if room_id not in self._rooms:
            raise KeyError(f"房间不存在: {room_id}")

        did = f"drawer_{uuid.uuid4().hex[:8]}"
        drawer = Drawer(
            drawer_id=did, wing_id=wing_id, room_id=room_id,
            content=content, slice_id=slice_id,
            token_count=len(content),
            metadata=metadata or {},
        )
        self._drawers[did] = drawer
        self._room_drawers[room_id].append(did)
        self._rooms[room_id].drawer_count += 1
        self._wings[wing_id].drawer_count += 1

        # 关键词索引
        for token in self._tokenize(content):
            self._keyword_index[token].add(did)

        # 驱逐最旧
        if len(self._room_drawers[room_id]) > self._max_drawers:
            oldest = self._room_drawers[room_id].pop(0)
            if oldest in self._drawers:
                self._drawers.pop(oldest, None)

        self._index_count += 1
        return did

    def scoped_search(self, query: str,
                       wing_id: str = None,
                       room_id: str = None,
                       max_results: int = 10,
                       prefer_recent: bool = True
                       ) -> List[ScopedSearchResult]:
        """限定域搜索 — 对标 MemPalace 的 scoped search

        Args:
            query: 搜索查询
            wing_id: 限定翼 (None = 全宫殿)
            room_id: 限定房间 (None = 全翼)
            max_results: 最大结果数
            prefer_recent: 是否偏好最近结果 (时序加权)

        Returns:
            排序后的搜索结果列表
        """
        # 1. 确定搜索域
        if room_id:
            candidate_dids = self._room_drawers.get(room_id, [])
        elif wing_id:
            candidate_dids = []
            for rid in self._wing_rooms.get(wing_id, []):
                candidate_dids.extend(self._room_drawers.get(rid, []))
        else:
            candidate_dids = list(self._drawers.keys())

        if not candidate_dids:
            return []

        # 2. 关键词评分
        query_tokens = self._tokenize(query)
        scores: Dict[str, float] = {}

        for token in query_tokens:
            matching = self._keyword_index.get(token, set())
            for did in matching:
                if did in candidate_dids:
                    scores[did] = scores.get(did, 0.0) + 1.0 / max(len(query_tokens), 1)

        # 3. 语义评分 (基于内容重合)
        for did in candidate_dids:
            if did not in scores:
                scores[did] = 0.0
            drawer = self._drawers.get(did)
            if drawer:
                content_lower = drawer.content.lower()
                query_lower = query.lower()
                jaccard = self._jaccard_similarity(query_lower, content_lower)
                scores[did] = 0.3 * scores[did] + 0.7 * jaccard

        # 4. 时序加权 (对标 MemPalace temporal-proximity boosting)
        if prefer_recent and self._drawers:
            now = time.time()
            for did in list(scores.keys()):
                drawer = self._drawers.get(did)
                if drawer:
                    age_hours = max(0.1, (now - drawer.timestamp) / 3600)
                    temporal_boost = 1.0 / (1.0 + 0.1 * np.log1p(age_hours))
                    scores[did] *= temporal_boost

        # 5. 偏好加权 (高频访问的 drawer 加分)
        for did in list(scores.keys()):
            drawer = self._drawers.get(did)
            if drawer and drawer.access_count > 0:
                preference_boost = min(2.0, 1.0 + 0.1 * np.log1p(drawer.access_count))
                scores[did] *= preference_boost

        # 6. 排序
        sorted_dids = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for did, score in sorted_dids[:max_results]:
            drawer = self._drawers.get(did)
            if drawer:
                drawer.touch()
                match_type = (
                    "keyword" if any(t in drawer.content.lower() for t in query_tokens)
                    else "semantic"
                )
                results.append(ScopedSearchResult(
                    drawer=drawer, score=round(score, 4),
                    match_type=match_type,
                    context_preview=drawer.content[:200],
                ))

        return results

    def search_by_wing(self, query: str, wing_name: str,
                        max_results: int = 10) -> List[ScopedSearchResult]:
        """按翼名称搜索"""
        for wid, w in self._wings.items():
            if w.name.lower() == wing_name.lower():
                return self.scoped_search(query, wing_id=wid, max_results=max_results)
        return []

    def get_wing_summary(self, wing_id: str) -> Dict[str, Any]:
        """翼摘要"""
        w = self._wings.get(wing_id)
        if not w:
            return {}
        rooms = [self._rooms[rid].to_dict() for rid in self._wing_rooms.get(wing_id, [])]
        return {**w.to_dict(), "rooms": rooms}

    def get_all_wings(self) -> List[Dict]:
        return [w.to_dict() for w in self._wings.values()]

    def get_recent_drawers(self, n: int = 20,
                            wing_id: str = None) -> List[Drawer]:
        """获取最近 N 个抽屉"""
        drawers = list(self._drawers.values())
        if wing_id:
            drawers = [d for d in drawers if d.wing_id == wing_id]
        drawers.sort(key=lambda d: d.timestamp, reverse=True)
        return drawers[:n]

    def get_drawer_content(self, drawer_id: str) -> Optional[str]:
        d = self._drawers.get(drawer_id)
        if d:
            d.touch()
            return d.content
        return None

    def link_slice(self, drawer_id: str, slice_id: str) -> bool:
        """关联 FeatureSlice"""
        d = self._drawers.get(drawer_id)
        if d:
            d.slice_id = slice_id
            return True
        return False

    def _tokenize(self, text: str) -> List[str]:
        """中英文混合分词

        CJK 字符 (U+4E00-U+9FFF) 和 Hangul 各自独立为 token,
        英文/数字合并为 token。
        """
        import unicodedata
        tokens = []
        current = ""

        def _is_cjk(ch: str) -> bool:
            cp = ord(ch)
            return (0x4E00 <= cp <= 0x9FFF
                    or 0x3400 <= cp <= 0x4DBF
                    or 0xAC00 <= cp <= 0xD7AF)

        for ch in text.lower():
            if _is_cjk(ch):
                if len(current) > 1:
                    tokens.append(current)
                    current = ""
                tokens.append(ch)
            elif ch.isalnum() or ch in "_#@.":
                current += ch
            else:
                if len(current) > 1:
                    tokens.append(current)
                elif len(current) == 1:
                    tokens.append(current)
                current = ""

        if len(current) > 1:
            tokens.append(current)
        elif len(current) == 1:
            tokens.append(current)

        return tokens

    def _jaccard_similarity(self, q: str, doc: str) -> float:
        q_grams = set(q[i:i + 3] for i in range(max(0, len(q) - 2)))
        d_grams = set(doc[i:i + 3] for i in range(max(0, len(doc) - 2)))
        if not q_grams or not d_grams:
            return 0.0
        return len(q_grams & d_grams) / len(q_grams | d_grams)

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_wings": len(self._wings),
            "n_rooms": len(self._rooms),
            "n_drawers": len(self._drawers),
            "n_keywords": len(self._keyword_index),
            "index_count": self._index_count,
            "wings": {w.name: w.drawer_count for w in self._wings.values()},
        }


__all__ = ["PalaceIndexer", "Wing", "Room", "Drawer", "ScopedSearchResult"]
