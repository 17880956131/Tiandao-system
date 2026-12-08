# -*- coding: utf-8 -*-
"""API Registry 知识库"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List

from ..types import APIEntry


# ═══════════════════════════════════════════════════════
# 4. 知识库索引 — Agent可查询的API知识底座
# ═══════════════════════════════════════════════════════
class APIKnowledgeBase(BaseModule):
    """public-apis 知识库 — 分类索引 + 全字段搜索 + 存活过滤

    Agent可调用:
      - search: 按关键词搜索API
      - by_category: 按分类浏览
      - alive_only: 仅返回可用的API
      - stats: 统计概览
    """

    def __init__(self, entries: Dict[str, List[APIEntry]] = None):
        self._entries = entries or {}
        self._flat: List[APIEntry] = []
        self._index: Dict[str, List[APIEntry]] = defaultdict(list)
        if entries:
            self._build_index()

    def _build_index(self):
        self._flat = []
        self._index.clear()
        for cat, api_list in self._entries.items():
            self._flat.extend(api_list)
            for entry in api_list:
                # 多维度索引: 名称、分类、描述关键词
                tokens = set()
                for word in entry.name.lower().split():
                    tokens.add(word)
                for word in entry.category.lower().split():
                    tokens.add(word)
                for word in entry.description.lower().split()[:5]:
                    tokens.add(word)
                for token in tokens:
                    if len(token) >= 2:
                        self._index[token].append(entry)

    def load_from_dict(self, data: Dict[str, list]):
        self._entries = {
            cat: [APIEntry.from_dict(d) for d in api_list]
            for cat, api_list in data.items()
        }
        self._build_index()

    def load_json(self, path: str) -> int:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.load_from_dict(data)
        return len(self._flat)

    def search(self, query: str, top_k: int = 20,
               alive_only: bool = False,
               https_only: bool = True) -> List[APIEntry]:
        """关键词搜索 → 返回最匹配的API

        Args:
            query: 搜索词 (如 "weather forecast")
            top_k: 返回数量
            alive_only: 仅返回已验证存活的
            https_only: 仅HTTPS
        """
        query_tokens = set(query.lower().split())
        scored = []

        for entry in self._flat:
            if https_only and entry.https != 'Yes':
                continue
            if alive_only and entry.url_alive is False:
                continue

            # 累计得分: 名称匹配 > 分类匹配 > 描述匹配
            score = 0
            name_lower = entry.name.lower()
            cat_lower = entry.category.lower()
            desc_lower = entry.description.lower()

            for token in query_tokens:
                if token in name_lower:
                    score += 10
                elif token in cat_lower:
                    score += 5
                elif token in desc_lower:
                    score += 2

            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda x: -x[0])
        return [entry for _, entry in scored[:top_k]]

    def by_category(self, category: str) -> List[APIEntry]:
        """按分类浏览"""
        return self._entries.get(category, [])

    def get_categories(self) -> List[str]:
        return sorted(self._entries.keys())

    def get_alive_ratio(self) -> float:
        """已验证存活的占比"""
        verified = [e for e in self._flat if e.url_alive is not None]
        if not verified:
            return 0.0
        alive = [e for e in verified if e.url_alive]
        return len(alive) / len(verified)

    def to_dict(self) -> Dict[str, list]:
        return {
            cat: [e.to_dict() for e in api_list]
            for cat, api_list in self._entries.items()
        }

    def save_json(self, path: str):
        data = self.to_dict()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @property
    def stats(self) -> Dict[str, Any]:
        verified = [e for e in self._flat if e.url_alive is not None]
        alive = [e for e in verified if e.url_alive]
        dead = [e for e in verified if e.url_alive is False]

        return {
            "total_entries": len(self._flat),
            "categories": len(self._entries),
            "verified": len(verified),
            "alive": len(alive),
            "dead": len(dead),
            "aliive_ratio": round(len(alive) / max(1, len(verified)), 3) if verified else None,
            "top_categories": sorted(
                [(c, len(l)) for c, l in self._entries.items()],
                key=lambda x: -x[1]
            )[:10],
            "auth_distribution": dict(
                sorted(
                    Counter(e.auth for e in self._flat).items(),
                    key=lambda x: -x[1]
                )
            ),
        }
