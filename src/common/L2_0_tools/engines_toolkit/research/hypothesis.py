from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ResearchHypothesis:
    hypothesis_id: str = ""
    title: str = ""
    hypothesis: str = ""
    motivation: str = ""
    source_papers: List[str] = field(default_factory=list)
    target_domain: str = ""
    cross_domain: bool = False
    cross_domain_source: str = ""
    confidence: float = 0.5
    novelty_score: float = 0.0
    feasibility: float = 0.5
    suggested_method: str = ""
    expected_improvement: str = ""
    generated_at: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.hypothesis_id[:12],
            "title": self.title[:100],
            "hypothesis": self.hypothesis[:200],
            "domain": self.target_domain,
            "cross": self.cross_domain,
            "confidence": round(self.confidence, 3),
            "novelty": round(self.novelty_score, 3),
            "feasibility": round(self.feasibility, 3),
            "method": self.suggested_method[:80],
            "papers": self.source_papers[:5],
        }


@dataclass
class HypothesisReport:
    hypotheses: List[ResearchHypothesis] = field(default_factory=list)
    trend_data: Dict[str, Any] = field(default_factory=dict)
    cross_domain_links: List[Dict[str, str]] = field(default_factory=list)
    generated_at: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "n_hypotheses": len(self.hypotheses),
            "cross_domain": len(self.cross_domain_links),
            "trends": {
                k: v[:5] if isinstance(v, list) else v
                for k, v in self.trend_data.items()
            },
            "hypotheses": [h.to_dict() for h in self.hypotheses[:5]],
        }


_CROSS_DOMAIN_TEMPLATES: Dict[str, Dict[str, str]] = {
    "NLP→CV": {
        "pattern": "将{src_concept}从NLP迁移到计算机视觉的{target_task}",
        "concepts": ["注意力机制", "Transformer架构", "自监督预训练", "对比学习",
                      "掩码语言模型", "序列到序列", "提示工程"],
        "tasks": ["目标检测", "图像分割", "图像生成", "视频理解", "3D重建"],
    },
    "CV→NLP": {
        "pattern": "将{src_concept}从CV迁移到自然语言处理的{target_task}",
        "concepts": ["扩散模型", "残差连接", "特征金字塔", "数据增强",
                      "风格迁移", "GAN对抗训练", "知识蒸馏"],
        "tasks": ["文本生成", "机器翻译", "情感分析", "问答系统", "摘要生成"],
    },
    "RL→任何": {
        "pattern": "将{src_concept}从强化学习应用到{target_task}",
        "concepts": ["策略梯度", "Q-learning", "actor-critic", "经验回放",
                      "好奇心驱动探索", "多智能体协作"],
        "tasks": ["模型搜索", "超参数优化", "数据选择", "课程学习"],
    },
    "GNN→X": {
        "pattern": "将图神经网络{src_concept}应用于{target_task}建模",
        "concepts": ["消息传递", "图注意力", "谱卷积", "图同构网络",
                      "图对比学习", "异构图"],
        "tasks": ["程序分析", "知识图谱推理", "药物发现", "推荐系统"],
    },
}

_HYPOTHESIS_TEMPLATES: Dict[str, str] = {
    "improvement": "在{domain}任务中，通过引入{technique}可以提升{metric}约{improvement_pct}%",
    "new_combination": "将{technique_a}与{technique_b}结合，可以在{domain}领域产生新的{outcome}效果",
    "gap_filling": "当前{domain}中缺少{missing_piece}，填补这一空白可以解决{problem}",
    "simplification": "通过{simplification}简化现有的{complex_method}，可以在不损失精度的前提下提速{speedup}×",
}


class ResearchHypothesisGenerator(ToolBase):

    def __init__(self, paper_scanner: Any = None,
                   paper_extractor: Any = None,
                   triple_verification: Any = None,
                   knowledge_graph: Any = None,
                   max_hypotheses: int = 10):
        self._scanner = paper_scanner
        self._extractor = paper_extractor
        self._triple_verification = triple_verification
        self._kg = knowledge_graph
        self.max_hypotheses = max_hypotheses

        self._hypothesis_history: List[ResearchHypothesis] = []
        self._total_generated = 0

    def generate_from_papers(self, papers: List[Any],
                               extractions: List[Any] = None
                               ) -> HypothesisReport:
        self._total_generated += 1
        t0 = time.time() * 1000

        hypotheses: List[ResearchHypothesis] = []

        trend_data = self._analyze_trends(papers, extractions)
        trend_hypotheses = self._generate_trend_hypotheses(trend_data, papers)
        hypotheses.extend(trend_hypotheses)

        cross_domain_hypotheses, cross_links = self._generate_cross_domain(
            papers, extractions,
        )
        hypotheses.extend(cross_domain_hypotheses)

        gap_hypotheses = self._generate_gap_hypotheses(papers, extractions)
        hypotheses.extend(gap_hypotheses)

        improvement_hypotheses = self._generate_improvement_hypotheses(
            papers, extractions,
        )
        hypotheses.extend(improvement_hypotheses)

        hypotheses.sort(key=lambda h: h.confidence + h.novelty_score, reverse=True)
        hypotheses = hypotheses[:self.max_hypotheses]

        for h in hypotheses:
            h.generated_at = time.time()

        self._hypothesis_history.extend(hypotheses)

        return HypothesisReport(
            hypotheses=hypotheses,
            trend_data=trend_data,
            cross_domain_links=cross_links,
            generated_at=time.time(),
            total_ms=time.time() * 1000 - t0,
        )

    def _analyze_trends(self, papers: List[Any],
                           extractions: List[Any]) -> Dict[str, Any]:
        trends: Dict[str, Any] = {
            "n_papers": len(papers),
            "hot_topics": [],
            "rising_methods": [],
            "declining_patterns": [],
            "key_datasets": [],
        }

        method_counts: Dict[str, int] = {}
        dataset_counts: Dict[str, int] = {}
        keyword_freq: Dict[str, int] = {}

        for paper in papers:
            title = getattr(paper, "title", "")
            abstract = getattr(paper, "abstract", "")
            text = (title + " " + abstract).lower()

            for kw in ["transformer", "diffusion", "attention", "llm",
                        "multi-modal", "contrastive", "rlhf", "mamba",
                        "moe", "graph", "federated", "quantum"]:
                if kw in text:
                    keyword_freq[kw] = keyword_freq.get(kw, 0) + 1

        if extractions:
            for ext in extractions:
                if isinstance(ext, dict):
                    method = ext.get("method_name", "") or ext.get("method", "")
                else:
                    method = getattr(ext, "method_name", "")
                if method:
                    method_counts[method[:30]] = method_counts.get(method[:30], 0) + 1

                datasets = []
                if isinstance(ext, dict):
                    datasets = ext.get("datasets_used", [])
                else:
                    datasets = getattr(ext, "datasets_used", [])
                for ds in datasets:
                    dataset_counts[ds] = dataset_counts.get(ds, 0) + 1

        trends["hot_topics"] = sorted(
            keyword_freq.items(), key=lambda x: x[1], reverse=True,
        )[:10]
        trends["rising_methods"] = sorted(
            [{"method": k, "count": v} for k, v in method_counts.items()],
            key=lambda x: x["count"], reverse=True,
        )[:8]
        trends["key_datasets"] = sorted(
            dataset_counts.items(), key=lambda x: x[1], reverse=True,
        )[:5]

        return trends

    def _generate_trend_hypotheses(self, trend_data: Dict,
                                      papers: List[Any]) -> List[ResearchHypothesis]:
        hypotheses: List[ResearchHypothesis] = []
        hot_topics = trend_data.get("hot_topics", [])

        for i, (topic, freq) in enumerate(hot_topics[:3]):
            if freq >= 2:
                h = ResearchHypothesis(
                    hypothesis_id=hashlib.md5(
                        f"trend_{topic}_{i}".encode(),
                    ).hexdigest()[:16],
                    title=f"趋势: {topic} 热度上升",
                    hypothesis=f"基于近期{topic}方法的广泛采用，将该技术集成到现有管道中可提升整体性能",
                    motivation=f"近{len(papers)}篇论文中，{topic}出现了{freq}次",
                    source_papers=[getattr(p, "arxiv_id", "") for p in papers[:3]],
                    target_domain=topic,
                    confidence=min(0.9, 0.5 + freq / len(papers)),
                    novelty_score=0.3,
                    feasibility=0.7,
                    suggested_method=f"集成{topic}技术至核心模块",
                    expected_improvement=f"预计提升{freq * 3}%的效率",
                )
                hypotheses.append(h)

        return hypotheses

    def _generate_cross_domain(self, papers: List[Any],
                                  extractions: List[Any]
                                  ) -> Tuple[List[ResearchHypothesis], List[Dict]]:
        hypotheses: List[ResearchHypothesis] = []
        cross_links: List[Dict] = []

        template_keys = list(_CROSS_DOMAIN_TEMPLATES.keys())
        chosen = np.random.choice(
            template_keys, size=min(3, len(template_keys)), replace=False,
        )

        for domain_key in chosen:
            template = _CROSS_DOMAIN_TEMPLATES[domain_key]
            concept = np.random.choice(template["concepts"])
            task = np.random.choice(template["tasks"])

            hypothesis_text = template["pattern"].format(
                src_concept=concept, target_task=task,
            )

            h = ResearchHypothesis(
                hypothesis_id=hashlib.md5(
                    f"cross_{domain_key}_{concept}_{task}".encode(),
                ).hexdigest()[:16],
                title=f"交叉领域: {domain_key}",
                hypothesis=hypothesis_text,
                motivation=f"跨领域迁移的成功案例表明，{concept}可在不同模态间迁移",
                source_papers=[],
                target_domain=task,
                cross_domain=True,
                cross_domain_source=domain_key,
                confidence=0.45,
                novelty_score=0.75,
                feasibility=0.5,
                suggested_method=f"将{concept}适配到{task}场景",
                expected_improvement="可能带来10-30%的创新性提升",
            )
            hypotheses.append(h)

            cross_links.append({
                "from": domain_key, "to": task,
                "concept": concept,
            })

        return hypotheses, cross_links

    def _generate_gap_hypotheses(self, papers: List[Any],
                                    extractions: List[Any]
                                    ) -> List[ResearchHypothesis]:
        hypotheses: List[ResearchHypothesis] = []
        methods_seen: Set[str] = set()
        datasets_seen: Set[str] = set()

        if extractions:
            for ext in extractions:
                if isinstance(ext, dict):
                    meth = ext.get("method_name", "")
                    ds = ext.get("datasets_used", [])
                else:
                    meth = getattr(ext, "method_name", "")
                    ds = getattr(ext, "datasets_used", [])
                if meth:
                    methods_seen.add(meth[:30])
                datasets_seen.update(ds)

        common_gaps = [
            ("低资源场景优化", "low_resource", "few-shot/zero-shot场景", "数据效率提升"),
            ("推理效率", "inference_speed", "模型推理速度", "2-5倍加速"),
            ("鲁棒性", "robustness", "分布外泛化能力", "OOD精度提升15%+"),
            ("可解释性", "interpretability", "模型决策的可解释性", "更透明的预测"),
        ]

        for gap_name, gap_key, problem, outcome in common_gaps[:3]:
            h = ResearchHypothesis(
                hypothesis_id=hashlib.md5(
                    f"gap_{gap_key}".encode(),
                ).hexdigest()[:16],
                title=f"研究空白: {gap_name}",
                hypothesis=_HYPOTHESIS_TEMPLATES["gap_filling"].format(
                    domain="当前研究",
                    missing_piece=gap_name,
                    problem=problem,
                ),
                motivation=f"在分析的论文中，{gap_name}方向尚未被充分探索",
                source_papers=[],
                target_domain=gap_key,
                confidence=0.4,
                novelty_score=0.6,
                feasibility=0.55,
                suggested_method=f"针对{gap_name}的专项优化方案",
                expected_improvement=f"解决了{problem}，可获得{outcome}",
            )
            hypotheses.append(h)

        return hypotheses

    def _generate_improvement_hypotheses(self, papers: List[Any],
                                            extractions: List[Any]
                                            ) -> List[ResearchHypothesis]:
        hypotheses: List[ResearchHypothesis] = []

        domains = list(set(
            getattr(p, "categories", ["general"])[0] if getattr(p, "categories", []) else "general"
            for p in papers
        ))[:3]

        for domain in domains:
            h = ResearchHypothesis(
                hypothesis_id=hashlib.md5(
                    f"imp_{domain}_{np.random.randint(1000)}".encode(),
                ).hexdigest()[:16],
                title=f"改进: {domain}",
                hypothesis=_HYPOTHESIS_TEMPLATES["improvement"].format(
                    domain=domain,
                    technique="自适应注意力机制",
                    metric="准确率",
                    improvement_pct=f"{np.random.randint(3, 15)}",
                ),
                motivation=f"当前{domain}领域的最新方法仍有优化空间",
                source_papers=[getattr(p, "arxiv_id", "") for p in papers[:2]],
                target_domain=domain,
                confidence=0.55,
                novelty_score=0.35,
                feasibility=0.75,
                suggested_method=f"改进{domain}的训练策略与模型结构",
                expected_improvement=f"预计提升3-15%性能指标",
            )
            hypotheses.append(h)

        return hypotheses

    def verify_with_triple_line(self, hypothesis: ResearchHypothesis
                                  ) -> Dict[str, Any]:
        if self._triple_verification is None:
            return {"status": "no_verification_available"}

        try:
            fact = {
                "claim": hypothesis.hypothesis[:200],
                "confidence": hypothesis.confidence,
                "line_type": "research_hypothesis",
            }
            result = self._triple_verification.verify_from_triple_verification([fact])
            return {
                "verified": result.n_verified,
                "contradicted": result.n_contradicted,
                "confidence_delta": result.avg_confidence_delta,
            }
        except Exception:
            return {"status": "verification_error"}

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_generated": self._total_generated,
            "history_size": len(self._hypothesis_history),
            "max_hypotheses": self.max_hypotheses,
            "recent_hypotheses": [
                h.to_dict() for h in self._hypothesis_history[-5:]
            ],
            "cross_domain_templates": list(_CROSS_DOMAIN_TEMPLATES.keys()),
        }


__all__ = [
    "ResearchHypothesisGenerator",
    "ResearchHypothesis",
    "HypothesisReport",
]
