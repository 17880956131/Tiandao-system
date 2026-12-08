# -*- coding: utf-8 -*-
"""
天道知识图谱 — 概念提取 Mixin
================================================
KnowledgeGraphExtractionMixin: 从文本中提取概念和关系

提取自 graph.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L3_0_base/models_cognitive/kg/graph.py 行 581-789
"""
from typing import Any, Dict, List


class KnowledgeGraphExtractionMixin:
    """知识图谱概念提取 Mixin

    负责：
    - _is_valid_concept: 概念有效性判断
    - _segment_chinese: 简易中文分词
    - extract_concepts_from_text: 从文本提取概念
    - extract_relations_from_text: 从文本提取关系
    """

    # [P2-2] 中文虚词/连接词集合 — 用作隐式分词边界
    # 注意：不含"能/智/识/知/觉/感"等概念后缀字符，避免切断有效概念
    _WORD_BOUNDARY_CHARS = frozenset(
        "的是了在和也都很就你我他她它们这那有为以及或但而被把让使给到从向"
        "研究如何使其模拟核心分支技术"
    )

    def _is_valid_concept(self, term: str) -> bool:
        """[P2-2] 判断提取的术语是否为有效概念

        筛选规则：
        1. 不在停用词表中
        2. 不以停用词开头或结尾
        3. 包含至少一个实义词（通过后缀启发式判断）
        4. 长度2-6字（中文）或3+字母（英文）
        """
        if not term:
            return False

        term_lower = term.lower()

        # 完全匹配停用词
        if term_lower in self._STOPWORDS or term in self._STOPWORDS:
            return False

        # 以停用词开头/结尾
        for sw in self._STOPWORDS:
            if len(sw) >= 2 and (term.startswith(sw) or term.endswith(sw)):
                return False

        # 中文术语：检查是否包含实义词后缀
        import re
        if re.match(r'^[\u4e00-\u9fa5]+$', term):
            # 单字词通常不是概念
            if len(term) < 2:
                return False
            # 检查是否包含动词性成分（纯虚词组合）
            has_meaningful = False
            for suffix in self._CONCEPT_SUFFIXES:
                if suffix in term:
                    has_meaningful = True
                    break
            # 如果没有后缀特征，检查是否在已有知识图谱中（已知概念直接通过）
            if not has_meaningful and term not in self.nodes:
                # 额外检查：2字词如果不是停用词且不在后缀表，50%概率通过
                # （保留多样性，但降低置信度）
                if len(term) == 2:
                    return True
                # 3字以上无后缀的可能是无意义片段，过滤掉
                return False

        return True

    def _segment_chinese(self, text: str) -> list:
        """[P2-2] 简易中文分词 — 基于虚词边界的切分

        策略：将常见虚词/动词作为分隔符，切分出名词短语候选
        """
        import re
        # 先按标点分句
        segments = re.split(r'[，。！？；：、\s,;.!?()（）《》""'']+', text)

        results = []
        for seg in segments:
            seg = seg.strip()
            if not seg or len(seg) < 2:
                continue

            # 用虚词字符作为分隔符切分
            # 构建分隔符模式：每个虚词字符都是分隔点
            current = ""
            for ch in seg:
                if ch in self._WORD_BOUNDARY_CHARS:
                    if len(current) >= 2:
                        results.append(current)
                    current = ""
                else:
                    current += ch
            if len(current) >= 2:
                results.append(current)

        return results

    def extract_concepts_from_text(self, text: str, max_concepts: int = 5) -> List[Dict[str, Any]]:
        """从文本中提取候选概念（v3: 隐式分词+质量筛选）

        改进：
        - 虚词边界分词（无需 jieba 依赖）
        - 停用词过滤
        - 实义词后缀启发式判断

        Args:
            text: 输入文本
            max_concepts: 最多提取概念数

        Returns:
            候选概念列表 [{"concept": str, "confidence": float, "source": str, "frequency": int}]
        """
        if not self._evolution_enabled or not text:
            return []

        candidates = []
        try:
            import re

            # 1. 隐式分词
            cn_terms = self._segment_chinese(text)

            # 2. 提取英文单词
            en_terms = re.findall(r'[A-Za-z][A-Za-z_0-9]{2,}', text)

            all_terms = cn_terms + en_terms

            # 3. 质量筛选 + 词频统计
            term_freq = {}
            for term in all_terms:
                if not self._is_valid_concept(term):
                    continue
                # 截断过长的片段（>6字 likely 是多个词粘连）
                if len(term) > 6:
                    continue
                term_lower = term.lower()
                if term_lower not in term_freq:
                    term_freq[term_lower] = {"term": term, "count": 0}
                term_freq[term_lower]["count"] += 1

            # 4. 按频次排序，取前 N 个
            sorted_terms = sorted(term_freq.values(), key=lambda x: x["count"], reverse=True)

            for item in sorted_terms[:max_concepts]:
                term = item["term"]
                freq = item["count"]
                confidence = min(0.9, 0.3 + 0.15 * freq + 0.05 * len(term))
                if term in self.nodes:
                    confidence = min(0.95, confidence + 0.1)
                candidates.append({
                    "concept": term,
                    "confidence": round(confidence, 4),
                    "source": "text_extraction",
                    "frequency": freq,
                })

            self._extraction_count += len(candidates)

        except Exception as e:
            self.logger.warning("概念提取失败: %s", e)

        return candidates

    def extract_relations_from_text(self, text: str, max_relations: int = 10) -> List[Dict[str, Any]]:
        """从文本中提取候选关系

        Args:
            text: 输入文本
            max_relations: 最多提取关系数

        Returns:
            候选关系列表 [{"source": str, "target": str, "relation": str, "confidence": float}]
        """
        if not self._evolution_enabled or not text:
            return []

        candidates = []
        try:
            import re

            # 提取关系模式：A 是 B 的 X / A 属于 B / A 包含 B
            patterns = [
                (r'([\u4e00-\u9fa5A-Za-z0-9_]{2,})是([\u4e00-\u9fa5A-Za-z0-9_]{2,})的([\u4e00-\u9fa5A-Za-z0-9_]{2,})', 'is_property_of'),
                (r'([\u4e00-\u9fa5A-Za-z0-9_]{2,})属于([\u4e00-\u9fa5A-Za-z0-9_]{2,})', 'belongs_to'),
                (r'([\u4e00-\u9fa5A-Za-z0-9_]{2,})包含([\u4e00-\u9fa5A-Za-z0-9_]{2,})', 'contains'),
                (r'([\u4e00-\u9fa5A-Za-z0-9_]{2,})和([\u4e00-\u9fa5A-Za-z0-9_]{2,})相关', 'related_to'),
            ]

            found = set()
            for pattern, rel_name in patterns:
                matches = re.findall(pattern, text)
                for m in matches:
                    if len(m) == 3:
                        source, target, _ = m
                    else:
                        source, target = m

                    key = (source.lower(), target.lower(), rel_name)
                    if key in found:
                        continue
                    found.add(key)

                    candidates.append({
                        "source": source,
                        "target": target,
                        "relation": rel_name,
                        "confidence": 0.4,
                        "source_method": "pattern_matching",
                    })

                    if len(candidates) >= max_relations:
                        break

                if len(candidates) >= max_relations:
                    break

            self._extraction_count += len(candidates)

        except Exception as e:
            self.logger.warning("关系提取失败: %s", e)

        return candidates[:max_relations]
