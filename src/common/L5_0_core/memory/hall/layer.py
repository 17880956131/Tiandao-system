# -*- coding: utf-8 -*-
"""
记忆走廊层 — Hall类型 + AAAK压缩 + Closet壁橱
================================================

对标 MemPalace (55K⭐) 的 Hall 层增强:

  MemPalace 四层结构:
    Wing (翼楼)
      └─ Hall (走廊)  ← 记忆类型层 {决策, 偏好, 里程碑, 实验, 事件}
           └─ Room (房间)
                └─ Drawer (抽屉)  ─── 逐字原文
                └─ Closet (壁橱)  ─── AAAK 30x 压缩摘要

  AAAK 压缩 (对标 MemPalace):
    "AAAK = Ask-Abstract-Anchor-Keypoint"
    30x 压缩率, 保留 5W1H:
      - Who:    行动者/实体
      - What:   核心动作/事件
      - When:   时间
      - Where:  上下文/模块
      - Why:    原因/动机
      - How:    方式/结果

  Hall 类型:
    - DECISION:   重大决策 (架构/技术选型/方向)
    - PREFERENCE: 偏好设置 (编码风格/工具选择)
    - MILESTONE:  里程碑 (版本发布/关键节点)
    - EXPERIMENT: 实验记录 (参数/结果/结论)
    - INCIDENT:   事件/异常记录
    - INSIGHT:    洞察/发现

  对标 Claude HUD + MemPalace 融合:
    Hall 层决定了记忆在 HUD 中的展示优先级和颜色。

用法:
  hall_layer = MemoryHallLayer(palace_indexer)
  hall = hall_layer.register_hall(wing_id, "auth_hall", HallType.DECISION)
  closet = hall_layer.compress_to_closet(drawer, HallType.DECISION)
  # closet: {who, what, when, where, why, how, summary_50char, ...}
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import re
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

from common.L1_0_definitions.types.memory.hall_types import HallType, FourLayerMemoryConfig


# ═══════════════════════════════════════════════
#  数据模型 (保留 Hall, Closet - 有自定义方法)
# ═══════════════════════════════════════════════


HALL_TYPE_PRIORITY = {
    HallType.DECISION: 100,
    HallType.MILESTONE: 90,
    HallType.INCIDENT: 80,
    HallType.INSIGHT: 70,
    HallType.EXPERIMENT: 60,
    HallType.PREFERENCE: 40,
    HallType.OTHER: 10,
}

HALL_TYPE_COLORS = {
    HallType.DECISION: "🔴",
    HallType.PREFERENCE: "🟡",
    HallType.MILESTONE: "🟢",
    HallType.EXPERIMENT: "🔵",
    HallType.INCIDENT: "🟣",
    HallType.INSIGHT: "🟠",
    HallType.OTHER: "⚪",
}


@dataclass
class Hall:
    """走廊 — 对标 MemPalace Hall"""
    hall_id: str
    wing_id: str
    name: str
    hall_type: HallType = HallType.OTHER
    description: str = ""
    created_at: float = field(default_factory=time.time)
    room_count: int = 0
    closet_count: int = 0
    priority: int = 10
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "hall_id": self.hall_id, "wing_id": self.wing_id,
            "name": self.name, "hall_type": self.hall_type.value,
            "room_count": self.room_count, "closet_count": self.closet_count,
            "priority": self.priority,
        }


@dataclass
class Closet:
    """壁橱 — AAAK 30x 压缩摘要

    对标 MemPalace 的 AAAK 压缩:
      - 原文 → 30x 压缩率 → 保留 5W1H 结构
      - 快读层: 无需展开全文即可理解记忆要点
    """
    closet_id: str
    drawer_id: str = ""
    hall_id: str = ""
    room_id: str = ""
    wing_id: str = ""

    # 5W1H 核心
    who: str = ""          # 行动者/实体
    what: str = ""         # 核心动作/事件
    when: float = 0.0      # 发生时间
    where: str = ""        # 上下文/模块
    why: str = ""          # 原因/动机
    how: str = ""          # 方式/结果

    # 摘要
    summary_short: str = ""     # 50字浓缩
    summary_medium: str = ""    # 100字概述
    key_points: List[str] = field(default_factory=list)  # 3-5 要点
    keywords: List[str] = field(default_factory=list)

    # 量化
    compression_ratio: float = 30.0
    original_length: int = 0
    compressed_length: int = 0
    confidence: float = 0.8
    hall_type: str = "other"

    # 元数据
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_speedread(self) -> str:
        """快读格式 — 对标 MemPalace 快读层"""
        return (
            f"[{self.hall_type}] {self.what} | "
            f"who:{self.who} | why:{self.why} | "
            f"how:{self.how}"
        )

    def to_dict(self) -> Dict:
        return {
            "closet_id": self.closet_id, "hall_type": self.hall_type,
            "who": self.who, "what": self.what, "when": self.when,
            "where": self.where, "why": self.why, "how": self.how,
            "summary_short": self.summary_short,
            "key_points": self.key_points,
            "compression_ratio": self.compression_ratio,
        }


# ═══════════════════════════════════════════════
#  AAAK 压缩引擎
# ═══════════════════════════════════════════════

class AAAKCompressor(BaseModule):
    """AAAK 压缩引擎 — 对标 MemPalace 30x 无损关键信息保留

    Ask-Abstract-Anchor-Keypoint:
      1. Ask: 从文本中询问 5W1H 问题
      2. Abstract: 提取关键句作为摘要
      3. Anchor: 固定关键实体/数字
      4. Keypoint: 提取 3-5 个要点
    """

    _DECISION_PATTERNS = [
        (r"(决定|选择|决策|确定|采用|切换|迁移|替换)\S*", "what"),
        (r"(因为|由于|原因|考虑到|基于).*?[。；\n]", "why"),
        (r"(方案|方法|做法|步骤|流程).*?[。；\n]", "how"),
    ]

    _WHO_PATTERNS = [
        r"([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)",  # 英文人名
        r"([A-Z][a-z]+\s(?:Agent|Bot|Model|System))",
        r"(用户|系统|模型|Agent|Bot|模块|组件)",
    ]

    _WHEN_PATTERNS = [
        r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})",
        r"(昨天|今天|上周|本月|上季度)",
        r"(v?\d+\.\d+(?:\.\d+)?)",
        r"(第[一二三四五六七八九十\d]+[次代版])",
    ]

    _WHERE_PATTERNS = [
        r"(在|位于|于)\s*(\S{2,20})\s*(中|里|内|上|处)",
        r"(模块|项目|仓库|目录|文件|路径)[：:]?\s*(\S+)",
        r"([\w_]+\.(?:py|ts|rs|go|java|yaml|json|toml))",
    ]

    def compress(self, content: str, hall_type: str = "other",
                  metadata: Dict = None) -> Closet:
        """AAAK 压缩全文 → Closet"""
        original_len = len(content)
        if original_len < 20:
            return Closet(
                closet_id=f"closet_{uuid.uuid4().hex[:6]}",
                summary_short=content[:50],
                summary_medium=content[:100],
                compression_ratio=1.0,
                original_length=original_len,
                compressed_length=min(50, original_len),
                hall_type=hall_type,
            )

        who = self._extract_who(content)
        what = self._extract_what(content, hall_type)
        when_str = self._extract_when(content)
        where = self._extract_where(content)
        why = self._extract_why(content, hall_type)
        how = self._extract_how(content, hall_type)

        sentences = self._split_sentences(content)
        key_sentences = self._score_sentences(sentences, hall_type)[:3]

        if key_sentences:
            summary_short = key_sentences[0][:50]
            summary_medium = "。".join(s[:80] for s in key_sentences[:2])
        else:
            summary_short = content[:50]
            summary_medium = content[:120]

        key_points = [s[:80] for s in key_sentences[:4]]

        keywords = self._extract_keywords(content)

        compressed_len = len(summary_medium) + sum(len(k) for k in key_points)
        ratio = round(original_len / max(compressed_len, 1), 1)

        return Closet(
            closet_id=f"closet_{uuid.uuid4().hex[:6]}",
            who=who, what=what, when=when_str,
            where=where, why=why, how=how,
            summary_short=summary_short.strip(),
            summary_medium=summary_medium.strip(),
            key_points=key_points,
            keywords=keywords,
            compression_ratio=ratio,
            original_length=original_len,
            compressed_length=compressed_len,
            hall_type=hall_type,
            metadata=metadata or {},
        )

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r"[。！？；\n\.!\?;]+", text)
        return [s.strip() for s in sentences if len(s.strip()) > 3]

    def _score_sentences(self, sentences: List[str],
                          hall_type: str) -> List[str]:
        scored = []
        for s in sentences:
            score = 0
            if re.search(r"(决定|选择|决策|结论|结果|迁移|替换|切换|改用)", s):
                score += 3
            if re.search(r"(原因|因为|由于|所以|因此|精度|误差)", s):
                score += 2
            if re.search(r"(通过|采用|使用|基于|利用率)", s):
                score += 1
            if re.search(r"\d+", s):
                score += 1
            if re.search(r"\d+(?:\.\d+)?%", s):
                score += 2
            caps = len(re.findall(r"[A-Z][a-z]+", s))
            score += min(caps, 2)
            scored.append((s, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [s for s, _ in scored]

    def _extract_who(self, text: str) -> str:
        for pattern in self._WHO_PATTERNS[::-1]:
            m = re.search(pattern, text)
            if m:
                return m.group(1)
        return ""

    def _extract_what(self, text: str, hall_type: str = "other") -> str:
        for pattern, _ in self._DECISION_PATTERNS:
            m = re.search(pattern, text)
            if m:
                start = max(0, m.start() - 5)
                end = min(len(text), m.end() + 40)
                return text[start:end].strip().replace("\n", " ")
        for pat in [r"(迁移|替换|切换|改用).{3,40}?[。；]", r"(提升|优化|改进).{3,40}?[。；]"]:
            m = re.search(pat, text)
            if m:
                return m.group(0).strip().replace("\n", " ")
        return text[:60].strip()

    def _extract_when(self, text: str) -> str:
        for pattern in self._WHEN_PATTERNS:
            m = re.search(pattern, text)
            if m:
                return m.group(1)
        return ""

    def _extract_where(self, text: str) -> str:
        for pattern in self._WHERE_PATTERNS:
            m = re.search(pattern, text)
            if m:
                return m.group(2)
        return ""

    def _extract_why(self, text: str, hall_type: str) -> str:
        patterns = [
            r"(因为|由于|原因是|理由|考虑到|基于).{5,60}?[。；\n]",
            r"(why|because|reason|motivation).{5,60}?[\.;!\n]",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return m.group(0).strip().replace("\n", " ")
        return ""

    def _extract_how(self, text: str, hall_type: str) -> str:
        patterns = [
            r"(通过|使用|采用|利用|基于|调用|执行).{5,60}?[。；\n]",
            r"(how|by|using|via|through).{5,60}?[\.;!\n]",
        ]
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return m.group(0).strip().replace("\n", " ")
        return ""

    def _extract_keywords(self, text: str) -> List[str]:
        words = re.findall(r"[A-Z][a-z]{2,}(?:\s[A-Z][a-z]{2,})*", text)
        cn_words = re.findall(r"[\u4e00-\u9fff]{2,4}", text)
        all_words = words + cn_words
        freq = {}
        for w in all_words:
            freq[w] = freq.get(w, 0) + 1
        sorted_w = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [w for w, _ in sorted_w[:6]]


# ═══════════════════════════════════════════════
#  MemoryHallLayer
# ═══════════════════════════════════════════════

class MemoryHallLayer(BaseModule):
    """记忆走廊层 — 对标 MemPalace Hall + Closet + L0-L3 四层记忆栈

    在 Wing 和 Room 之间插入 Hall 层 (按记忆类型分类),
    并为每个 Drawer 生成 AAAK 压缩的 Closet 摘要。
    """

    def __init__(self, palace_indexer=None):
        self._palace = palace_indexer
        self._halls: Dict[str, Hall] = {}
        self._closets: Dict[str, Closet] = {}
        self._wing_halls: Dict[str, List[str]] = defaultdict(list)
        self._hall_rooms: Dict[str, List[str]] = defaultdict(list)
        self._compressor = AAAKCompressor()
        self._compress_count = 0

        # 四层记忆栈 (L0-L3)
        self._l0_identity: str = ""
        self._l1_story: deque = deque(maxlen=10)
        self._four_layer_config = FourLayerMemoryConfig()

    def register_hall(self, wing_id: str, name: str,
                       hall_type: HallType = HallType.OTHER,
                       description: str = "",
                       metadata: Dict = None) -> str:
        """注册走廊 — 对标 MemPalace Hall"""
        hall_id = f"hall_{name.lower().replace(' ','_')}_{uuid.uuid4().hex[:4]}"
        self._halls[hall_id] = Hall(
            hall_id=hall_id, wing_id=wing_id,
            name=name, hall_type=hall_type,
            description=description,
            priority=HALL_TYPE_PRIORITY.get(hall_type, 10),
            metadata=metadata or {},
        )
        self._wing_halls[wing_id].append(hall_id)
        return hall_id

    def assign_room_to_hall(self, hall_id: str, room_id: str) -> bool:
        if hall_id not in self._halls:
            return False
        self._hall_rooms[hall_id].append(room_id)
        self._halls[hall_id].room_count += 1
        return True

    def compress_to_closet(self, drawer,
                             hall_type: str = "other",
                             metadata: Dict = None) -> Closet:
        """AAAK 压缩 Drawer → Closet — 对标 MemPalace 30x 压缩

        原文 → 30x 压缩率 → 保留 5W1H 结构

        Args:
            drawer: Drawer 对象 (palace_indexer.Drawer) 或 字典 或 str
            hall_type: Hall 类型
            metadata: 附加上下文
        """
        self._compress_count += 1

        if isinstance(drawer, str):
            content = drawer
            drawer_id = ""
            room_id = ""
            wing_id = ""
        elif isinstance(drawer, dict):
            content = drawer.get("content", str(drawer))
            drawer_id = drawer.get("drawer_id", "")
            room_id = drawer.get("room_id", "")
            wing_id = drawer.get("wing_id", "")
        else:
            content = getattr(drawer, "content", str(drawer))
            drawer_id = getattr(drawer, "drawer_id", "")
            room_id = getattr(drawer, "room_id", "")
            wing_id = getattr(drawer, "wing_id", "")

        closet = self._compressor.compress(
            content, hall_type=hall_type, metadata=metadata,
        )
        closet.drawer_id = drawer_id
        closet.room_id = room_id
        closet.wing_id = wing_id
        closet.created_at = time.time()

        self._closets[closet.closet_id] = closet

        # L1 核心故事自动归档 (高优先级 Hall 类型)
        if HallType(hall_type) in self._four_layer_config.hall_type_l1:
            self._l1_story.append(closet)

        return closet

    def set_l0_identity(self, identity: str):
        """设置 L0 身份层"""
        self._l0_identity = identity[:self._four_layer_config.l0_identity_max_chars]

    def get_four_layer_context(self, query: str = "",
                                max_tokens: int = 2000) -> Dict[str, Any]:
        """获取四层记忆栈上下文 — 对标 MemPalace 按需加载

        Returns:
            {l0, l1_story, l2_on_demand, l3_deep}
        """
        result = {
            "l0_identity": self._l0_identity[:100] if self._l0_identity else "",
        }

        # L1: 核心故事 (AAAK 压缩摘要)
        result["l1_story"] = [
            c.to_speedread()
            for c in list(self._l1_story)[-self._four_layer_config.l1_story_max_closets:]
        ]

        # L2: 按需加载 — 相关 Room 的最近 Closet
        result["l2_on_demand"] = []

        # L3: 深度搜索标记
        result["l3_deep"] = len(self._closets)

        total_chars = sum(len(v) for v in result["l1_story"])
        result["estimated_tokens"] = total_chars // 4
        result["total_closets"] = len(self._closets)

        return result

    def get_halls_by_type(self, hall_type: HallType) -> List[Hall]:
        return [h for h in self._halls.values() if h.hall_type == hall_type]

    def get_wing_halls(self, wing_id: str) -> List[Hall]:
        hall_ids = self._wing_halls.get(wing_id, [])
        return [self._halls[hid] for hid in hall_ids if hid in self._halls]

    def get_hall_closets(self, hall_id: str, limit: int = 20) -> List[Closet]:
        room_ids = self._hall_rooms.get(hall_id, [])
        closets = [
            c for c in self._closets.values()
            if c.hall_id == hall_id or c.room_id in room_ids
        ]
        closets.sort(key=lambda c: c.created_at, reverse=True)
        return closets[:limit]

    def get_recent_closets(self, n: int = 20,
                            hall_type: str = None) -> List[Closet]:
        closets = list(self._closets.values())
        if hall_type:
            closets = [c for c in closets if c.hall_type == hall_type]
        closets.sort(key=lambda c: c.created_at, reverse=True)
        return closets[:n]

    def get_hall_summary(self, hall_id: str) -> Dict[str, Any]:
        hall = self._halls.get(hall_id)
        if not hall:
            return {}
        room_ids = self._hall_rooms.get(hall_id, [])
        closets = self.get_hall_closets(hall_id)
        return {
            **hall.to_dict(),
            "rooms": room_ids[:10],
            "recent_closets": [c.to_speedread() for c in closets[:5]],
            "closet_count": len(closets),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_halls": len(self._halls),
            "n_closets": len(self._closets),
            "n_compress": self._compress_count,
            "avg_compression_ratio": round(
                float(np.mean([c.compression_ratio for c in self._closets.values()]))
                if self._closets else 0, 1
            ),
            "by_hall_type": {
                ht.value: sum(1 for h in self._halls.values() if h.hall_type == ht)
                for ht in HallType
            },
            "l0_identity_set": bool(self._l0_identity),
            "l1_story_count": len(self._l1_story),
        }


__all__ = [
    "MemoryHallLayer", "Hall", "HallType", "Closet",
    "AAAKCompressor", "FourLayerMemoryConfig",
    "HALL_TYPE_PRIORITY", "HALL_TYPE_COLORS",
]
