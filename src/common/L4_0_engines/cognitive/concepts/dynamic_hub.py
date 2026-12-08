# -*- coding: utf-8 -*-
r"""
动态概念枢纽 (DynamicConceptHub) — 意识空间概念动态管理

原位于 src/dynamic/concept/hub.py，迁移至 common/L4_0_engines/cognitive/concepts/
以符合五层金字塔架构规范（L4 认知引擎层）。

[P210] LLM Wiki 机制集成:
  - ConceptRecord 新增 article 字段 (人类可读维基文章)
  - DynamicConceptHub 新增 link_concepts/get_article/get_links 方法
  - 知识图谱持久化, 不随 checkpoint 淘汰
"""


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set
import numpy as np
import time


@dataclass
class ConceptRecord:
    name: str
    index: int
    weight: float
    activation_level: float
    coherence: float
    frequency: float
    # [恢复 2026-09-10] 意识概念自增长字段（ConsciousnessDaemon 恢复能力用；
    # 放 frequency 之后避免破坏 daemon 的 6 位置参数构造）
    activation_count: int = 0
    last_activated: int = 0
    # [P210] LLM Wiki: 人类可读维基文章 (可选, 深度阅读后生成)
    article: Optional[str] = None
    # [P210] LLM Wiki: 概念摘要 (深度阅读提取的核心语义)
    summary: Optional[str] = None
    # [P210] LLM Wiki: 创建时间 (用于持久化排序)
    created_at: float = field(default_factory=time.time)
    # [P210] LLM Wiki: 最后更新时间
    updated_at: float = field(default_factory=time.time)

    def as_vector(self, dim: int) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        if self.index < dim:
            vec[self.index] = self.weight
        return vec


class DynamicConceptHub:
    def __init__(self, initial_wave_dim: int = 64):
        self._wave_dim = initial_wave_dim
        self._concepts: Dict[str, ConceptRecord] = {}
        self._hilbert_np: Optional[np.ndarray] = None
        self._matrix: Optional[Any] = None
        # [恢复 2026-09-10] 意识概念自增长状态（ConsciousnessDaemon 恢复能力用）
        self._next_index: int = 0
        self._built: bool = False
        # [P208-8] FSEAM Memory 支柱默认值
        self.memory_trace = 0.0
        # [P210] LLM Wiki: 概念间链接 (知识图谱)
        # 格式: {concept_name: {linked_concept_name: relation_strength}}
        self._links: Dict[str, Dict[str, float]] = {}
        # [P210] LLM Wiki: 知识图谱持久化标记 (不随 checkpoint 淘汰)
        self._persistent: bool = True

    def add_concept(self, name: str, index: int, weight: float = 1.0,
                    article: Optional[str] = None,
                    summary: Optional[str] = None):
        """添加概念, 可选附带维基文章和摘要

        Args:
            name: 概念名称
            index: 概念索引
            weight: 概念权重
            article: [P210] 人类可读维基文章 (深度阅读后生成)
            summary: [P210] 概念摘要 (核心语义)
        """
        now = time.time()
        self._concepts[name] = ConceptRecord(
            name=name, index=index, weight=weight,
            activation_level=0.0, coherence=0.0, frequency=0.0,
            article=article, summary=summary,
            created_at=now, updated_at=now,
        )
        # 初始化链接字典
        if name not in self._links:
            self._links[name] = {}
        # [P208-8] FSEAM Memory 支柱: memory_trace = 概念数量归一化
        # 语义: 记忆痕迹强度 — 概念库越大, 记忆痕迹越强
        self.memory_trace = float(min(1.0, len(self._concepts) / 50.0))

    def link_concepts(self, source: str, target: str, strength: float = 1.0) -> bool:
        """[P210] LLM Wiki: 链接两个概念 (建立知识图谱边)

        Args:
            source: 源概念名称
            target: 目标概念名称
            strength: 链接强度 (0.0-1.0)

        Returns:
            bool: 是否成功链接
        """
        if source not in self._concepts or target not in self._concepts:
            return False
        if source not in self._links:
            self._links[source] = {}
        if target not in self._links:
            self._links[target] = {}
        # 双向链接 (无向图)
        self._links[source][target] = float(max(strength, self._links[source].get(target, 0.0)))
        self._links[target][source] = float(max(strength, self._links[target].get(source, 0.0)))
        return True

    def get_article(self, name: str) -> Optional[str]:
        """[P210] LLM Wiki: 获取概念的维基文章 (人类可读)"""
        if name not in self._concepts:
            return None
        return self._concepts[name].article

    def get_summary(self, name: str) -> Optional[str]:
        """[P210] LLM Wiki: 获取概念摘要"""
        if name not in self._concepts:
            return None
        return self._concepts[name].summary

    def get_links(self, name: str) -> Dict[str, float]:
        """[P210] LLM Wiki: 获取概念的所有链接"""
        return self._links.get(name, {})

    def get_all_articles(self) -> Dict[str, str]:
        """[P210] LLM Wiki: 获取所有有文章的概念 (用于人类审计)"""
        return {n: r.article for n, r in self._concepts.items() if r.article is not None}

    def update_article(self, name: str, article: str, summary: Optional[str] = None) -> bool:
        """[P210] LLM Wiki: 更新概念的维基文章"""
        if name not in self._concepts:
            return False
        self._concepts[name].article = article
        if summary is not None:
            self._concepts[name].summary = summary
        self._concepts[name].updated_at = time.time()
        return True

    def get_concept(self, name: str) -> Optional[ConceptRecord]:
        """[P210] 获取概念记录 (原项目缺失, 现补上)"""
        return self._concepts.get(name)

    def get_concept_names(self) -> List[str]:
        return list(self._concepts.keys())

    def get_link_stats(self) -> Dict[str, int]:
        """[P210] LLM Wiki: 知识图谱统计 (用于审计)"""
        total_links = sum(len(links) for links in self._links.values()) // 2
        return {
            "concept_count": len(self._concepts),
            "articles_count": sum(1 for r in self._concepts.values() if r.article is not None),
            "total_links": total_links,
            "avg_links_per_concept": total_links / max(1, len(self._concepts)),
        }

    def __len__(self) -> int:
        return len(self._concepts)

    # ═══════════════════════════════════════════════════════════
    # [恢复 2026-09-10] 意识概念自增长（ConsciousnessDaemon 恢复能力用）
    # 从 过期硬编码/_legacy/dynamic_concept_hub.py 下沉 activate/register_from_text，
    # 复用新版 add_concept（不引入旧版 DynamicWaveCodec/expand 复杂度），
    # 依赖 daemon 挂载的 _hilbert_np（外部 Hilbert 空间）。
    # ═══════════════════════════════════════════════════════════

    def activate(self, name: str) -> None:
        """标记概念被激活（自增长激活计数）"""
        c = self._concepts.get(name)
        if c is not None:
            c.activation_count += 1
            c.last_activated = c.activation_count

    def register_from_text(self, text: str, min_weight: float = 0.25) -> int:
        """中文文本提取新概念词（2-4 字滑动窗口），注册到概念库。

        新词走 add_concept（复用 P210 字段），已存在词走 activate。
        Returns:
            新增概念数。
        """
        clean = "".join(ch for ch in str(text)
                         if '\u4e00' <= ch <= '\u9fff' or ch.isalpha())
        candidates = set()
        for seg_len in (2, 3, 4):
            for i in range(len(clean) - seg_len + 1):
                seg = clean[i:i + seg_len]
                if any('\u4e00' <= ch <= '\u9fff' or ch.isalpha() for ch in seg):
                    candidates.add(seg)

        count = 0
        for w in candidates:
            if w not in self._concepts:
                wgt = min(float(min_weight) + len(w) * 0.05, 0.7)
                self.add_concept(w, self._next_index, wgt)
                self._next_index += 1
                count += 1
            else:
                self.activate(w)
        return count
