
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPaperContent:
    paper_id: str = ""
    arxiv_id: str = ""
    title: str = ""
    summary: str = ""
    method_name: str = ""
    method_description: str = ""
    key_contributions: List[str] = field(default_factory=list)
    experimental_results: Dict[str, Any] = field(default_factory=dict)
    datasets_used: List[str] = field(default_factory=list)
    baseline_comparisons: List[Dict[str, Any]] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    source_references: List[Dict[str, str]] = field(default_factory=list)
    confidence: float = 0.5
    extraction_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "paper_id": self.paper_id[:12],
            "title": self.title[:100],
            "summary": self.summary[:300],
            "method": self.method_name[:80],
            "contributions": self.key_contributions[:5],
            "results": {
                k: round(v, 4) if isinstance(v, float) else str(v)[:60]
                for k, v in self.experimental_results.items()
            },
            "datasets": self.datasets_used[:5],
            "confidence": round(self.confidence, 3),
        }


@dataclass
class ExtractionReport:
    papers_processed: int = 0
    extractions: List[ExtractedPaperContent] = field(default_factory=list)
    total_ms: float = 0.0
    avg_confidence: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "n_processed": self.papers_processed,
            "n_extractions": len(self.extractions),
            "avg_confidence": round(self.avg_confidence, 3),
            "ms": round(self.total_ms, 1),
        }


_SECTION_PATTERNS: Dict[str, List[str]] = {
    "method": [
        r"(?:^|\n)\s*(?:Method|Approach|Proposed Method|Our Method|Methodology|Architecture)\s*\n",
        r"(?:^|\n)\s*\d+\.\s*(?:Method|Approach|Proposed)\s*\n",
    ],
    "results": [
        r"(?:^|\n)\s*(?:Experiments|Results|Experimental Results|Evaluation|Performance)\s*\n",
        r"(?:^|\n)\s*\d+\.\s*(?:Experiments|Results|Evaluation)\s*\n",
    ],
    "conclusion": [
        r"(?:^|\n)\s*(?:Conclusion|Conclusions|Discussion|Future Work)\s*\n",
    ],
    "limitations": [
        r"(?:^|\n)\s*(?:Limitations|Limitation|Discussion)\s*\n",
    ],
}

_BENCHMARK_DATASETS: List[str] = [
    "ImageNet", "CIFAR-10", "CIFAR-100", "MNIST", "COCO",
    "SQuAD", "GLUE", "SuperGLUE", "WMT", "WikiText", "PTB",
    "OpenAI Gym", "MuJoCo", "Atari", "Waymo", "KITTI",
    "Cityscapes", "Pascal VOC", "MS COCO", "ADE20K",
    "LibriSpeech", "CommonVoice", "VoxCeleb",
    "BoolQ", "RACE", "LAMBADA", "HellaSwag", "MMLU",
]

_METRIC_PATTERNS: Dict[str, str] = {
    r"(\d+\.\d+)\s*(?:%|percent).*(?:accuracy|acc)": "accuracy",
    r"(?:accuracy|acc).*?(\d+\.\d+)": "accuracy",
    r"(?:BLEU|bleu).*?(\d+\.\d+)": "bleu",
    r"(?:F1|f1).*?(\d+\.\d+)": "f1_score",
    r"(?:perplexity|ppl|PPL).*?(\d+\.\d+)": "perplexity",
    r"(?:mAP|map|mAP@0\.5).*?(\d+\.\d+)": "mAP",
    r"(?:IoU|iou|mIoU).*?(\d+\.\d+)": "mIoU",
    r"(?:loss).*?(\d+\.\d+)": "loss",
    r"(?:FLOPs|GFLOPs|MACs).*?(\d+\.?\d*)": "FLOPs",
    r"(?:latency|inference.time|speed).*?(\d+\.?\d+)\s*(?:ms|s)": "latency_ms",
}


class PaperContentExtractor(BaseModule):

    def __init__(self, llm_client: Any = None,
                   max_papers_per_batch: int = 20,
                   min_confidence_threshold: float = 0.3):
        self._llm = llm_client
        self.max_papers_per_batch = max_papers_per_batch
        self.min_confidence_threshold = min_confidence_threshold

        self._extraction_cache: Dict[str, ExtractedPaperContent] = {}
        self._total_extractions = 0

    def extract(self, paper: Any) -> ExtractedPaperContent:
        self._total_extractions += 1
        t0 = time.time() * 1000

        arxiv_id = getattr(paper, "arxiv_id", "")
        paper_id = arxiv_id or hashlib.md5(
            f"{getattr(paper, 'title', '')}_{time.time_ns()}".encode(),
        ).hexdigest()[:12]

        if paper_id in self._extraction_cache:
            return self._extraction_cache[paper_id]

        title = getattr(paper, "title", "")
        abstract = getattr(paper, "abstract", "")
        full_text = self._collect_full_text(paper)

        summary = abstract if abstract else title
        method_name, method_desc = self._extract_method(full_text, title)
        contributions = self._extract_contributions(full_text, abstract, title)
        results = self._extract_metrics(full_text)
        datasets = self._extract_datasets(full_text)
        limitations = self._extract_limitations(full_text)
        references = self._locate_source_references(full_text, abstract)

        confidence = self._compute_extraction_confidence(
            summary, method_desc, contributions, results, full_text,
        )

        content = ExtractedPaperContent(
            paper_id=paper_id, arxiv_id=arxiv_id,
            title=title, summary=summary,
            method_name=method_name, method_description=method_desc,
            key_contributions=contributions,
            experimental_results=results,
            datasets_used=datasets,
            limitations=limitations,
            source_references=references,
            confidence=confidence,
            extraction_ms=time.time() * 1000 - t0,
            metadata={
                "abstract_length": len(abstract),
                "full_text_length": len(full_text),
                "authors": getattr(paper, "authors", [])[:5],
            },
        )

        self._extraction_cache[paper_id] = content
        return content

    def extract_batch(self, papers: List[Any]) -> ExtractionReport:
        t0 = time.time() * 1000
        batch = papers[:self.max_papers_per_batch]
        extractions: List[ExtractedPaperContent] = []
        errors: List[str] = []

        for paper in batch:
            try:
                content = self.extract(paper)
                if content.confidence >= self.min_confidence_threshold:
                    extractions.append(content)
            except Exception as e:
                errors.append(f"{getattr(paper, 'title', '?')[:40]}: {str(e)[:80]}")

        avg_conf = (
            np.mean([e.confidence for e in extractions]) if extractions else 0.0
        )

        return ExtractionReport(
            papers_processed=len(batch),
            extractions=extractions,
            total_ms=time.time() * 1000 - t0,
            avg_confidence=avg_conf,
            errors=errors,
        )

    def _collect_full_text(self, paper: Any) -> str:
        parts = [
            getattr(paper, "title", ""),
            getattr(paper, "abstract", ""),
        ]
        return "\n\n".join(p for p in parts if p)

    def _extract_method(self, text: str, title: str) -> Tuple[str, str]:
        method_name = ""
        method_desc = ""

        noun_phrases = re.findall(
            r'(?:Transformer|Network|Model|Architecture|Framework|System)\s+(?:based|for|with)',
            text, re.IGNORECASE,
        )
        if noun_phrases:
            method_name = noun_phrases[0][:80]
        elif ":" in title:
            method_name = title.split(":")[0].strip()[:80]
        else:
            words = title.split()
            method_name = " ".join(words[:8])[:80]

        for section_key in ["method"]:
            patterns = _SECTION_PATTERNS.get(section_key, [])
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    start = match.end()
                    end = min(start + 800, len(text))
                    next_section = re.search(
                        r'\n\s*(?:Experiments|Results|Conclusion|References|'
                        r'\d+\.\s*Experiment|Acknowledgments)\s*\n',
                        text[start:end], re.IGNORECASE,
                    )
                    end = start + next_section.start() if next_section else end
                    method_desc = text[start:end].strip()[:600]

        if not method_desc:
            sentences = re.split(r'(?<=[.!?])\s+', text)
            method_keywords = ("propose", "introduce", "present",
                                "method", "approach", "model",
                                "architecture", "novel", "our")
            relevant = []
            for s in sentences[:15]:
                if any(kw in s.lower() for kw in method_keywords):
                    relevant.append(s)
            method_desc = " ".join(relevant[:3])[:500]

        return method_name, method_desc

    def _extract_contributions(self, text: str, abstract: str,
                                 title: str) -> List[str]:
        contributions: List[str] = []

        contrib_patterns = [
            r'(?:contribution|contributions|we\s+(?:propose|introduce|present|develop|design))[^.]*\.',
            r'(?:achieve|outperform|improve|state-of-the-art|SOTA|novel)[^.]*\.',
            r'(?:first|novel|new|key).*?(?:method|approach|technique|framework)[^.]*\.',
        ]

        search_text = abstract if abstract else text[:2000]
        for pattern in contrib_patterns:
            matches = re.findall(pattern, search_text, re.IGNORECASE)
            contributions.extend(m[:150] for m in matches[:3])

        if not contributions:
            contributions = [title[:150]]

        return list(dict.fromkeys(contributions))[:5]

    def _extract_metrics(self, text: str) -> Dict[str, Any]:
        results: Dict[str, Any] = {}

        for pattern, metric_name in _METRIC_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                values = [float(m) if isinstance(m, str) else m for m in matches]
                results[metric_name] = round(np.mean(values[:5]), 4)

        return results

    def _extract_datasets(self, text: str) -> List[str]:
        found: List[str] = []
        text_lower = text.lower()
        for dataset in _BENCHMARK_DATASETS:
            if dataset.lower() in text_lower:
                found.append(dataset)
        return found[:10]

    def _extract_limitations(self, text: str) -> List[str]:
        limitations: List[str] = []
        for section_key in ["limitations", "conclusion"]:
            patterns = _SECTION_PATTERNS.get(section_key, [])
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    start = match.end()
                    end = min(start + 500, len(text))
                    section = text[start:end]
                    sentences = re.split(r'(?<=[.!?])\s+', section)
                    for s in sentences[:5]:
                        if any(kw in s.lower() for kw in [
                            "limit", "fail", "not", "future", "improve",
                            "challeng", "issue", "drawback", "weakness",
                            "shortcoming",
                        ]):
                            limitations.append(s.strip()[:200])
        return limitations[:5]

    def _locate_source_references(self, text: str,
                                     abstract: str) -> List[Dict[str, str]]:
        refs: List[Dict[str, str]] = []
        if abstract:
            refs.append({
                "source": "abstract",
                "text": abstract[:200],
                "position": "paragraph 1",
            })
        return refs

    def _compute_extraction_confidence(self, summary: str,
                                          method: str,
                                          contributions: List[str],
                                          results: Dict,
                                          full_text: str) -> float:
        confidence = 0.3

        if summary and len(summary) > 50:
            confidence += 0.15
        if method and len(method) > 30:
            confidence += 0.15
        if contributions:
            confidence += 0.10
        if results:
            confidence += 0.15
        if len(full_text) > 500:
            confidence += 0.15

        return min(1.0, confidence)

    def to_knowledge_graph_insert(self, content: ExtractedPaperContent
                                    ) -> Dict[str, Any]:
        return {
            "entity_type": "paper",
            "entity_id": content.arxiv_id,
            "attributes": {
                "title": content.title,
                "summary": content.summary,
                "method": content.method_name,
                "contributions": content.key_contributions,
                "experimental_results": content.experimental_results,
                "datasets": content.datasets_used,
                "confidence": content.confidence,
            },
            "relations": [
                {"target": ds, "relation": "evaluated_on"}
                for ds in content.datasets_used
            ],
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_extractions": self._total_extractions,
            "cache_size": len(self._extraction_cache),
            "min_confidence": self.min_confidence_threshold,
            "max_per_batch": self.max_papers_per_batch,
        }


__all__ = [
    "PaperContentExtractor",
    "ExtractedPaperContent",
    "ExtractionReport",
]
