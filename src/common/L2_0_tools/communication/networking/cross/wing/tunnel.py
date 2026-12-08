# -*- coding: utf-8 -*-
"""
跨翼隧道 — 不同 Wing 的相同 Room 自动关联
============================================

对标 MemPalace (55K⭐) 的 Cross-Wing Tunnel 特性:

  MemPalace:
    "当不同项目出现相同 Room 时自动打通隧道,
     让 AI 在扫描一个项目的记忆时能自动关联相关项目。"

  核心机制:
    1. 自动发现: 扫描所有 Wing 的 Room, 检测同名/语义相似 Room
    2. 隧道创建: 在两个 Wing 之间建立双向隧道
    3. 跨翼检索: 查询一个 Wing 的 Room 时, 自动拉入关联 Wing 的相关记忆
    4. 隧道权重: 基于 Room 相似度的隧道强度 (影响检索排序)
    5. 重用指数: 某 Room 在 N 个 Wing 中出现 → 重用价值高

  对标 Tiandao 跨项目知识复用:
    天网 visual → D2NN → 检测 → "制造误差" Room
    天工 RSI   → 进化 → 检测 → "制造误差" Room
    → 隧道自动发现: 两者的制造误差经验可共享

  对标 MemPalace "每多一层结构，检索效率提升 34%":
    隧道层 = Wing 之间额外的关联维度

用法:
  tunnel = CrossWingTunnel(palace_indexer)
  tunnel.discover_tunnels()
  related = tunnel.get_related_wings("D2NN", "propagation")
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════

@dataclass
class Tunnel:
    """跨翼隧道 — 对标 MemPalace Cross-Wing Tunnel"""
    tunnel_id: str
    wing_a: str                      # 翼 A ID
    wing_b: str                      # 翼 B ID
    room_name: str                   # 共同 Room 名称
    room_id_a: str = ""              # A 侧 Room ID
    room_id_b: str = ""              # B 侧 Room ID
    similarity: float = 1.0          # Room 名称相似度 [0, 1]
    strength: float = 0.5            # 隧道强度 (越高越重要)
    discovered_at: float = field(default_factory=time.time)
    access_count: int = 0
    last_access: float = 0.0
    is_active: bool = True

    def touch(self):
        self.access_count += 1
        self.last_access = time.time()

    def to_dict(self) -> Dict:
        return {
            "tunnel_id": self.tunnel_id,
            "wing_a": self.wing_a, "wing_b": self.wing_b,
            "room_name": self.room_name,
            "similarity": round(self.similarity, 3),
            "strength": round(self.strength, 3),
            "is_active": self.is_active,
        }


@dataclass
class CrossWingSearchResult:
    """跨翼检索结果"""
    drawer_id: str = ""
    content_preview: str = ""
    wing_name: str = ""
    wing_id: str = ""
    room_name: str = ""
    tunnel_id: str = ""
    score: float = 0.0
    is_cross_wing: bool = False


@dataclass
class WingReusabilityReport:
    """翼的重用性分析报告"""
    wing_id: str
    wing_name: str
    total_rooms: int = 0
    reused_rooms: int = 0
    reused_room_names: List[str] = field(default_factory=list)
    reuse_ratio: float = 0.0
    connected_wings: List[str] = field(default_factory=list)
    tunnel_count: int = 0


# ═══════════════════════════════════════════════
#  CrossWingTunnel
# ═══════════════════════════════════════════════

class CrossWingTunnel(ToolBase):
    """跨翼隧道管理器 — 对标 MemPalace Cross-Wing Tunnel

    自动发现不同 Wing 之间的相同 Room,
    创建隧道进行跨项目记忆关联。
    """

    _ROOM_NAME_SYNONYMS = {
        "认证": ["登录", "鉴权", "登录认证", "授权"],
        "部署": ["上线", "发布", "部署上线", "运维"],
        "性能": ["优化", "加速", "性能优化", "调优"],
        "错误": ["异常", "bug", "故障", "崩溃"],
        "测试": ["验证", "单元测试", "集成测试", "检测"],
        "数据": ["存储", "持久化", "数据库", "缓存"],
        "配置": ["设置", "参数", "环境变量", "调参"],
        "安全": ["加密", "权限", "防护", "漏洞"],
    }

    def __init__(self, palace_indexer=None,
                  min_similarity: float = 0.45,
                  max_tunnels_per_room: int = 5):
        self._palace = palace_indexer
        self._min_similarity = min_similarity
        self._max_tunnels = max_tunnels_per_room

        self._tunnels: Dict[str, Tunnel] = {}
        self._wing_tunnels: Dict[str, List[str]] = defaultdict(list)
        self._room_tunnels: Dict[str, List[str]] = defaultdict(list)
        self._discover_count = 0

    def discover_tunnels(self) -> int:
        """自动发现所有跨翼隧道

        扫描所有 Wing × Wing 对, 检测同名/语义相似 Room。

        Returns:
            新发现的隧道数
        """
        self._discover_count += 1
        new_count = 0

        if not self._palace:
            return 0

        wings = self._palace.get_all_wings()
        if len(wings) < 2:
            return 0

        # 收集每个 Wing 的 Room 名称
        wing_rooms: Dict[str, Dict[str, str]] = {}
        for w in wings:
            wid = w["wing_id"]
            summary = self._palace.get_wing_summary(wid)
            rooms = summary.get("rooms", [])
            wing_rooms[wid] = {
                r.get("name", r.get("room_id", "")): r.get("room_id", "")
                for r in rooms if r
            }

        # 两两 Wing 比较
        wing_ids = list(wing_rooms.keys())
        for i in range(len(wing_ids)):
            for j in range(i + 1, len(wing_ids)):
                wa, wb = wing_ids[i], wing_ids[j]
                new_count += self._discover_between(wa, wb, wing_rooms)

        return new_count

    def get_related_wings(self, wing_id: str,
                           room_name: str = None) -> List[Dict]:
        """获取与指定 Wing 关联的其他 Wing

        Args:
            wing_id: 源翼 ID
            room_name: 限定 Room 名称 (None = 所有)

        Returns:
            关联 Wing 信息列表, 按隧道强度排序
        """
        tunnel_ids = self._wing_tunnels.get(wing_id, [])
        related: Dict[str, Dict] = {}

        for tid in tunnel_ids:
            t = self._tunnels.get(tid)
            if not t or not t.is_active:
                continue
            if room_name and t.room_name != room_name:
                continue

            other = t.wing_b if t.wing_a == wing_id else t.wing_a

            if other not in related:
                other_wing_info = {"DEFAULT": "unknown wing"}
                if self._palace:
                    summary = self._palace.get_wing_summary(other)
                    other_wing_info = summary

                related[other] = {
                    "wing_id": other,
                    "wing_name": other_wing_info.get("name", other),
                    "shared_rooms": [],
                    "total_strength": 0.0,
                    "max_similarity": 0.0,
                }

            related[other]["shared_rooms"].append(t.room_name)
            related[other]["total_strength"] += t.strength
            related[other]["max_similarity"] = max(
                related[other]["max_similarity"], t.similarity
            )

        return sorted(
            related.values(),
            key=lambda x: x["total_strength"], reverse=True,
        )

    def cross_wing_search(self, query: str, wing_id: str,
                           room_name: str = None,
                           max_results: int = 10
                           ) -> List[CrossWingSearchResult]:
        """跨翼搜索 — 自动拉入关联 Wing 的相关记忆

        对标 MemPalace:
          "查询一个项目的 Room 时, 自动拉入关联项目的相关记忆"
        """
        results = []

        if not self._palace:
            return results

        # 1. 本地 Wing 搜索
        local = self._palace.scoped_search(
            query, wing_id=wing_id, max_results=max_results,
        )
        for sr in local:
            results.append(CrossWingSearchResult(
                drawer_id=sr.drawer.drawer_id,
                content_preview=sr.drawer.content[:120],
                wing_name=self._get_wing_name(wing_id),
                wing_id=wing_id,
                room_name=self._get_room_name(sr.drawer.room_id),
                score=sr.score,
                is_cross_wing=False,
            ))

        # 2. 关联 Wing 搜索
        related = self.get_related_wings(wing_id, room_name)
        for rw in related[:3]:
            other_wid = rw["wing_id"]

            other_results = self._palace.scoped_search(
                query, wing_id=other_wid,
                max_results=min(5, max_results),
            )
            for sr in other_results[:2]:
                results.append(CrossWingSearchResult(
                    drawer_id=sr.drawer.drawer_id,
                    content_preview=sr.drawer.content[:120],
                    wing_name=rw["wing_name"],
                    wing_id=other_wid,
                    room_name=self._get_room_name(sr.drawer.room_id),
                    score=sr.score * 0.8,
                    is_cross_wing=True,
                ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:max_results]

    def get_wing_reusability(self, wing_id: str) -> WingReusabilityReport:
        """翼的记忆重用性分析"""
        if not self._palace:
            return WingReusabilityReport(wing_id=wing_id, wing_name=wing_id)

        summary = self._palace.get_wing_summary(wing_id)
        wing_name = summary.get("name", wing_id)
        rooms = summary.get("rooms", [])
        room_names = [r.get("name", "") for r in rooms if r]

        tunnel_ids = self._wing_tunnels.get(wing_id, [])
        shared_rooms = set()
        connected_wings = set()

        for tid in tunnel_ids:
            t = self._tunnels.get(tid)
            if t and t.is_active:
                shared_rooms.add(t.room_name)
                other = t.wing_b if t.wing_a == wing_id else t.wing_a
                connected_wings.add(other)

        return WingReusabilityReport(
            wing_id=wing_id, wing_name=wing_name,
            total_rooms=len(rooms),
            reused_rooms=len(shared_rooms),
            reused_room_names=list(shared_rooms),
            reuse_ratio=round(
                len(shared_rooms) / max(len(room_names), 1), 3
            ),
            connected_wings=list(connected_wings),
            tunnel_count=len(tunnel_ids),
        )

    def get_reusability_matrix(self) -> Dict[str, Any]:
        """所有 Wing 的重用性矩阵"""
        if not self._palace:
            return {"wings": []}

        wings = self._palace.get_all_wings()
        reports = [
            self.get_wing_reusability(w["wing_id"]) for w in wings
        ]

        return {
            "wings": [{
                "name": r.wing_name,
                "rooms": r.total_rooms,
                "reused_rooms": r.reused_rooms,
                "reuse_ratio": r.reuse_ratio,
                "connected_to": r.connected_wings,
            } for r in reports],
            "total_tunnels": len(self._tunnels),
            "avg_reuse_ratio": round(
                float(np.mean([r.reuse_ratio for r in reports]))
                if reports else 0, 3
            ),
        }

    def _discover_between(self, wa: str, wb: str,
                           wing_rooms: Dict[str, Dict[str, str]]) -> int:
        new_count = 0
        rooms_a = wing_rooms.get(wa, {})
        rooms_b = wing_rooms.get(wb, {})

        for name_a, rid_a in rooms_a.items():
            for name_b, rid_b in rooms_b.items():
                sim = self._name_similarity(name_a, name_b)
                if sim >= self._min_similarity:
                    existing = self._find_existing_tunnel(wa, wb, name_a)
                    if existing:
                        continue

                    tid = f"tunnel_{uuid.uuid4().hex[:6]}"
                    self._tunnels[tid] = Tunnel(
                        tunnel_id=tid, wing_a=wa, wing_b=wb,
                        room_name=name_a if len(name_a) <= len(name_b) else name_b,
                        room_id_a=rid_a, room_id_b=rid_b,
                        similarity=sim,
                        strength=min(1.0, sim + 0.2),
                    )
                    self._wing_tunnels[wa].append(tid)
                    self._wing_tunnels[wb].append(tid)
                    self._room_tunnels[name_a].append(tid)
                    new_count += 1

        return new_count

    def _name_similarity(self, a: str, b: str) -> float:
        """Room 名称相似度 (含同义词)"""
        al, bl = a.lower(), b.lower()

        if al == bl:
            return 1.0

        if al in bl or bl in al:
            return 0.85

        for group in self._ROOM_NAME_SYNONYMS.values():
            a_in = any(s in al for s in group)
            b_in = any(s in bl for s in group)
            if a_in and b_in:
                return 0.7

        al_set = set(al)
        bl_set = set(bl)
        if al_set and bl_set:
            jaccard = len(al_set & bl_set) / len(al_set | bl_set)
            if jaccard > 0.3:
                return jaccard

        return 0.0

    def _find_existing_tunnel(self, wa: str, wb: str,
                                room_name: str) -> Optional[Tunnel]:
        for t in self._tunnels.values():
            if ((t.wing_a == wa and t.wing_b == wb) or
                (t.wing_a == wb and t.wing_b == wa)):
                if t.room_name == room_name:
                    return t
        return None

    def _get_wing_name(self, wing_id: str) -> str:
        if self._palace:
            try:
                summary = self._palace.get_wing_summary(wing_id)
                return summary.get("name", wing_id)
            except Exception as e:
                logger.debug("_get_wing_name 操作失败: %s", e)
        return wing_id

    def _get_room_name(self, room_id: str) -> str:
        if self._palace:
            pass
        return room_id

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "n_tunnels": len(self._tunnels),
            "n_active": sum(1 for t in self._tunnels.values() if t.is_active),
            "n_wings_connected": len(self._wing_tunnels),
            "discover_count": self._discover_count,
            "avg_similarity": round(
                float(np.mean([t.similarity for t in self._tunnels.values()]))
                if self._tunnels else 0, 3
            ),
        }


__all__ = [
    "CrossWingTunnel", "Tunnel", "CrossWingSearchResult",
    "WingReusabilityReport",
]
