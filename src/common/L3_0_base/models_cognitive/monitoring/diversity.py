# -*- coding: utf-8 -*-
import math
import time
import uuid
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
from collections import Counter
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule


class BubbleSeverity(Enum):
    NONE = "none"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


class DiversityDimension(Enum):
    SOURCE = "source"
    CONCEPT = "concept"
    DOMAIN = "domain"
    STANCE = "stance"
    TIME = "time"
    CONFIDENCE = "confidence"


@dataclass
class DiversityReport:
    report_id: str
    timestamp: float = 0.0
    source_entropy: float = 0.0
    source_count: int = 0
    concept_entropy: float = 0.0
    concept_count: int = 0
    domain_distribution: Dict[str, float] = field(default_factory=dict)
    source_distribution: Dict[str, int] = field(default_factory=dict)
    dominant_source_ratio: float = 0.0
    dominant_concept_ratio: float = 0.0
    bubble_score: float = 0.0
    bubble_severity: BubbleSeverity = BubbleSeverity.NONE
    bias_indicators: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.report_id:
            self.report_id = f"div_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"


class InformationDiversityMonitor(BaseModule):
    """
    信息多样性监控器 — 量化评估"认知茧房"程度

    五个维度的多样性评估：
    1. SOURCE     — 信息来源分布（是否过度依赖单一平台？）
    2. CONCEPT    — 概念分布（是否只接触有限概念域？）
    3. DOMAIN     — 领域分布（科技/人文/自然等是否均衡？）
    4. STANCE     — 立场分布（正面/负面/中性比例）
    5. TIME       — 时间分布（知识是否集中在某时段？）

    茧房评分公式：
        bubble_score = 1.0 - (source_entropy/max_entropy) * w_source
                         - (concept_entropy/max_entropy) * w_concept
                         - (domain_diversity) * w_domain
                         - (stance_balance) * w_stance

    得分越高 → 茧房越严重
    """

    def __init__(
        self,
        source_registry: Optional[Any] = None,
        web_storage: Optional[Any] = None,
        kg: Optional[Any] = None,
        bubble_thresholds: Dict[str, float] = None,
    ):
        super().__init__(name='InformationDiversityMonitor')
        self.source_registry = source_registry
        self.web_storage = web_storage
        self.kg = kg
        self.bubble_thresholds = bubble_thresholds or {
            "mild": 0.3, "moderate": 0.5, "severe": 0.7, "critical": 0.85,
        }

        self._history: List[DiversityReport] = []
        self._concept_frequency: Counter = Counter()
        self._source_frequency: Counter = Counter()
        self._domain_counts: Counter = Counter()
        self._stance_counts: Counter = Counter()
        self._last_assessment_time: float = 0.0

    def assess(self, recent_events: Optional[List[Any]] = None) -> DiversityReport:
        now = time.time()
        self._last_assessment_time = now

        report = DiversityReport(report_id="", timestamp=now)

        source_data = self._analyze_sources(recent_events)
        report.source_entropy = source_data["entropy"]
        report.source_count = source_data["unique_count"]
        report.source_distribution = source_data["distribution"]
        report.dominant_source_ratio = source_data["dominant_ratio"]

        concept_data = self._analyze_concepts()
        report.concept_entropy = concept_data["entropy"]
        report.concept_count = concept_data["unique_count"]
        report.dominant_concept_ratio = concept_data["dominant_ratio"]

        domain_data = self._analyze_domains()
        report.domain_distribution = domain_data

        max_sources = max(report.source_count, 1)
        max_concepts = max(report.concept_count, 1)

        norm_source_entropy = report.source_entropy / math.log(max_sources + 1) if max_sources > 1 else 0
        norm_concept_entropy = report.concept_entropy / math.log(max_concepts + 1) if max_concepts > 1 else 0

        domain_count = max(len(report.domain_distribution), 1)
        domain_diversity = domain_count / 10.0 if domain_count < 10 else 1.0

        stance_balance = 1.0 - abs(
            self._stance_counts.get("positive", 0) -
            self._stance_counts.get("negative", 0)
        ) / max(sum(self._stance_counts.values()), 1)

        weights = {"source": 0.30, "concept": 0.25, "domain": 0.25, "stance": 0.20}

        report.bubble_score = min(1.0, max(0.0,
            1.0
            - norm_source_entropy * weights["source"]
            - norm_concept_entropy * weights["concept"]
            - domain_diversity * weights["domain"]
            - stance_balance * weights["stance"]
        ))

        report.bubble_severity = self._classify_bubble(report.bubble_score)
        report.bias_indicators = self._detect_bias_indicators(report)
        report.warnings = self._generate_warnings(report)
        report.recommendations = self._generate_recommendations(report)
        report.details = {
            "source_entropy_raw": report.source_entropy,
            "concept_entropy_raw": report.concept_entropy,
            "norm_source_entropy": norm_source_entropy,
            "norm_concept_entropy": norm_concept_entropy,
            "domain_diversity_raw": domain_diversity,
            "stance_balance_raw": stance_balance,
        }

        self._history.append(report)
        if len(self._history) > 100:
            self._history.pop(0)

        self._maybe_alert(report)

        return report

    def _analyze_sources(self, recent_events=None) -> Dict[str, Any]:
        sources = dict(self._source_frequency)

        if self.web_storage:
            try:
                events = recent_events or self.web_storage.search(limit=1000)
                for evt in events:
                    src = getattr(evt, "source_type", None)
                    if src:
                        key = src.value if hasattr(src, "value") else str(src)
                        sources[key] = sources.get(key, 0) + 1
            except Exception:
                import traceback; import logging
                get_logger("information_diversity_monitor").debug('skip: %s', traceback.format_exc()[-120:])
        if self.source_registry:
            try:
                stats = self.source_registry.get_statistics()
                for name, info in stats.get("layers", {}).items():
                    sources[name] = sources.get(name, 0) + info.get("facts", 0)
            except Exception:
                import traceback; import logging
                get_logger("information_diversity_monitor").debug('skip: %s', traceback.format_exc()[-120:])
        total = max(sum(sources.values()), 1)
        {k: v / total for k, v in sources.items()}

        entropy = -sum(
            (v / total) * math.log(v / total)
            for v in sources.values() if v > 0
        )

        dominant_ratio = max(sources.values()) / total if sources else 0

        return {
            "entropy": entropy,
            "unique_count": len(sources),
            "distribution": {k: v for k, v in sorted(sources.items(), key=lambda x: -x[1])[:10]},
            "dominant_ratio": dominant_ratio,
        }

    def _analyze_concepts(self) -> Dict[str, Any]:
        concepts = dict(self._concept_frequency)

        if self.kg:
            try:
                for node_id in self.kg.get_all_nodes():
                    concepts[node_id] = concepts.get(node_id, 0) + 1
            except Exception:
                import traceback; import logging
                get_logger("information_diversity_monitor").debug('skip: %s', traceback.format_exc()[-120:])
        total = max(sum(concepts.values()), 1)
        entropy = -sum(
            (v / total) * math.log(v / total)
            for v in concepts.values() if v > 0
        )

        dominant_ratio = max(concepts.values()) / total if concepts else 0

        return {
            "entropy": entropy,
            "unique_count": len(concepts),
            "dominant_ratio": dominant_ratio,
        }

    def _analyze_domains(self) -> Dict[str, float]:
        domain_map = {
            "科技": ["算法", "AI", "编程", "计算机", "软件", "硬件", "互联网", "数据库"],
            "人文": ["哲学", "历史", "文学", "艺术", "语言", "宗教", "伦理"],
            "自然": ["物理", "化学", "生物", "天文", "地质", "气象", "海洋"],
            "社会": ["经济", "政治", "法律", "教育", "医疗", "人口", "城市"],
            "生活": ["饮食", "运动", "健康", "旅游", "购物", "家居", "宠物"],
        }

        domain_scores = {d: 0.0 for d in domain_map}
        total = max(len(self._concept_frequency), 1)

        for concept, count in self._concept_frequency.items():
            for domain, keywords in domain_map.items():
                if any(kw in concept for kw in keywords):
                    domain_scores[domain] += count / total
                    break

        max_score = max(domain_scores.values()) if domain_scores else 1.0
        return {
            k: round(v / max_score, 3) if max_score > 0 else 0
            for k, v in domain_scores.items()
        }

    def track_interaction(
        self, concept: str, source_type: str = "unknown",
        domain: str = "", stance: str = "neutral",
    ):
        self._concept_frequency[concept] += 1
        self._source_frequency[source_type] += 1
        if domain:
            self._domain_counts[domain] += 1
        if stance:
            self._stance_counts[stance] += 1

    def _classify_bubble(self, score: float) -> BubbleSeverity:
        if score < self.bubble_thresholds.get("mild", 0.3):
            return BubbleSeverity.NONE
        elif score < self.bubble_thresholds.get("moderate", 0.5):
            return BubbleSeverity.MILD
        elif score < self.bubble_thresholds.get("severe", 0.7):
            return BubbleSeverity.MODERATE
        elif score < self.bubble_thresholds.get("critical", 0.85):
            return BubbleSeverity.SEVERE
        return BubbleSeverity.CRITICAL

    def _detect_bias_indicators(self, report: DiversityReport) -> List[str]:
        indicators = []

        if report.dominant_source_ratio > 0.6:
            indicators.append(f"单一来源主导({report.dominant_source_ratio:.0%})")
        if report.dominant_concept_ratio > 0.4:
            indicators.append(f"概念集中度过高({report.dominant_concept_ratio:.0%})")
        if report.source_count < 3:
            indicators.append(f"来源极其有限(仅{report.source_count}个)")
        if report.concept_entropy < 1.0 and report.concept_count > 0:
            indicators.append("概念多样性不足")
        if len(report.domain_distribution) < 3:
            indicators.append("领域覆盖不足")

        return indicators

    def _generate_warnings(self, report: DiversityReport) -> List[str]:
        warnings = []
        if report.bubble_severity == BubbleSeverity.CRITICAL:
            warnings.append("认知茧房达到临界级别，系统处于严重信息同质化状态")
        elif report.bubble_severity == BubbleSeverity.SEVERE:
            warnings.append("严重信息茧房——推荐立即触发多样性探索")
        elif report.bubble_severity == BubbleSeverity.MODERATE:
            warnings.append("中等程度信息茧房——建议增加跨域查询")
        return warnings

    def _generate_recommendations(self, report: DiversityReport) -> List[str]:
        recs = []
        if report.dominant_source_ratio > 0.6:
            dominant = max(report.source_distribution, key=report.source_distribution.get, default="未知")
            recs.append(f"减少对 '{dominant}' 来源的依赖，增加其他来源查询")
        if report.concept_entropy < 2.0:
            recs.append("增加跨领域概念探索——主动查询不相关的知识域")
        if len(report.domain_distribution) < 4:
            recs.append("扩展领域覆盖：当前仅覆盖了有限的认知领域")
        if self._stance_counts.get("positive", 0) > self._stance_counts.get("negative", 0) * 3:
            recs.append("正面信息过度占比，建议检索对立观点")
        return recs

    def _maybe_alert(self, report: DiversityReport):
        if report.bubble_severity in (BubbleSeverity.SEVERE, BubbleSeverity.CRITICAL):
            self.logger.warning(
                "茧房告警: score=%.3f severity=%s indicators=%s",
                report.bubble_score, report.bubble_severity.value,
                report.bias_indicators,
            )

    def get_history(self, n: int = 20) -> List[Dict[str, Any]]:
        return [
            {
                "report_id": r.report_id,
                "timestamp": r.timestamp,
                "bubble_score": r.bubble_score,
                "severity": r.bubble_severity.value,
                "source_entropy": round(r.source_entropy, 3),
                "concept_entropy": round(r.concept_entropy, 3),
                "warnings": r.warnings,
            }
            for r in self._history[-n:]
        ]

    def get_statistics(self) -> Dict[str, Any]:
        recent_scores = [r.bubble_score for r in self._history[-10:]] if self._history else [0]
        return {
            "total_assessments": len(self._history),
            "avg_bubble_score": round(sum(recent_scores) / max(len(recent_scores), 1), 3),
            "current_bubble_severity": (
                self._history[-1].bubble_severity.value if self._history else "unknown"
            ),
            "total_concepts_tracked": len(self._concept_frequency),
            "total_sources_tracked": len(self._source_frequency),
        }


__all__ = [
    "BubbleSeverity",
    "InformationDiversityMonitor",
    "DiversityReport",
]
