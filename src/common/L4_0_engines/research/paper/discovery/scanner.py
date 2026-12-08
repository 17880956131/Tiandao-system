
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import json
import logging
import os
import re
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ArxivPaper:
    arxiv_id: str = ""
    title: str = ""
    authors: List[str] = field(default_factory=list)
    abstract: str = ""
    categories: List[str] = field(default_factory=list)
    published: str = ""
    updated: str = ""
    pdf_url: str = ""
    doi: str = ""
    citation_count: int = 0
    venue: str = ""
    relevance_score: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)
    source: str = "arxiv"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.arxiv_id, "title": self.title[:120],
            "authors": self.authors[:5],
            "abstract": self.abstract[:300],
            "categories": self.categories,
            "published": self.published,
            "relevance": round(self.relevance_score, 3),
            "keywords": self.matched_keywords[:5],
            "venue": self.venue,
        }


@dataclass
class PaperScanResult:
    scan_id: str = ""
    timestamp: float = 0.0
    papers_found: int = 0
    papers_matched: int = 0
    papers: List[ArxivPaper] = field(default_factory=list)
    keywords_used: List[str] = field(default_factory=list)
    categories_queried: List[str] = field(default_factory=list)
    time_range: str = ""
    scan_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "scan_id": self.scan_id,
            "found": self.papers_found, "matched": self.papers_matched,
            "n_papers": len(self.papers),
            "keywords": self.keywords_used,
            "categories": self.categories_queried,
            "time_range": self.time_range,
            "ms": round(self.scan_ms, 1),
        }


_ARXIV_CATEGORIES: Dict[str, str] = {
    "cs.CV": "计算机视觉与模式识别",
    "cs.CL": "计算语言学与自然语言处理",
    "cs.LG": "机器学习",
    "cs.AI": "人工智能",
    "cs.RO": "机器人学",
    "cs.NE": "神经与进化计算",
    "stat.ML": "机器学习(统计学)",
    "q-bio.NC": "神经科学",
    "eess.IV": "图像与视频处理",
}


_VENUE_FILTER: Set[str] = {
    "CVPR", "ICCV", "ECCV", "NeurIPS", "ICML", "ICLR",
    "ACL", "EMNLP", "NAACL", "AAAI", "IJCAI", "ICRA",
    "IROS", "RSS", "CoRL", "SIGGRAPH", "CHI", "UIST",
}


class PaperDiscoveryScanner(BaseModule):

    ARXIV_API_BASE = "http://export.arxiv.org/api/query"

    def __init__(self, keywords: List[str] = None,
                   categories: List[str] = None,
                   max_results: int = 50,
                   lookback_days: int = 7,
                   min_citation_threshold: int = 0,
                   venue_filter: bool = False,
                   cache_dir: str = "data/paper_cache"):
        self.keywords = keywords or [
            "transformer", "attention mechanism", "neural network",
            "diffusion model", "multi-modal", "language model",
            "reinforcement learning", "representation learning",
            "graph neural network", "self-supervised learning",
        ]
        self.categories = categories or [
            "cs.CV", "cs.CL", "cs.LG", "cs.AI", "stat.ML",
        ]
        self.max_results = max_results
        self.lookback_days = lookback_days
        self.min_citation_threshold = min_citation_threshold
        self.venue_filter = venue_filter
        self.cache_dir = cache_dir

        os.makedirs(cache_dir, exist_ok=True)

        self._scan_history: List[PaperScanResult] = []
        self._paper_cache: Dict[str, ArxivPaper] = {}
        self._total_scans = 0
        self._total_papers_matched = 0

    def scan(self, override_keywords: List[str] = None,
               override_categories: List[str] = None,
               force_refresh: bool = False) -> PaperScanResult:
        self._total_scans += 1
        kw = override_keywords or self.keywords
        cat = override_categories or self.categories
        sid = hashlib.md5(
            f"scan_{self._total_scans}_{'-'.join(kw[:3])}".encode(),
        ).hexdigest()[:12]
        t0 = time.time() * 1000

        date_from = (datetime.now() - timedelta(days=self.lookback_days)).strftime("%Y%m%d")
        date_to = datetime.now().strftime("%Y%m%d")
        time_range = f"{date_from} → {date_to}"

        papers: List[ArxivPaper] = []
        mock_mode = True

        try:
            papers = self._query_arxiv(cat, kw, date_from, date_to)
            mock_mode = False
        except Exception as e:
            logger.warning("scan 执行失败: %s", e)
            papers = self._generate_mock_papers(kw, cat)

        matched: List[ArxivPaper] = []
        for paper in papers[:self.max_results]:
            relevance, hits = self._compute_relevance(paper, kw)
            paper.relevance_score = relevance
            paper.matched_keywords = hits

            if relevance >= 0.15:
                matched.append(paper)
                cid = paper.arxiv_id or hashlib.md5(
                    f"{paper.title}_{paper.published}".encode(),
                ).hexdigest()[:16]
                self._paper_cache[cid] = paper

        matched.sort(key=lambda p: p.relevance_score, reverse=True)

        result = PaperScanResult(
            scan_id=sid, timestamp=time.time(),
            papers_found=len(papers), papers_matched=len(matched),
            papers=matched,
            keywords_used=list(kw),
            categories_queried=cat,
            time_range=time_range,
            scan_ms=time.time() * 1000 - t0,
            metadata={"mock_mode": mock_mode},
        )

        self._total_papers_matched += len(matched)
        self._scan_history.append(result)

        self._save_cache_snapshot(sid, matched)

        logger.info("论文扫描 #%d: %d/%d 匹配 (mock=%s)",
                      self._total_scans, len(matched), len(papers), mock_mode)
        return result

    def _query_arxiv(self, categories: List[str], keywords: List[str],
                       date_from: str, date_to: str) -> List[ArxivPaper]:
        cat_query = "+OR+".join(f"cat:{c}" for c in categories)
        kw_query = "+OR+".join(
            f'all:"{urllib.parse.quote(k)}"' for k in keywords[:5]
        )

        query = (
            f"search_query=({cat_query})+AND+({kw_query})"
            f"&start=0&max_results={self.max_results}"
            f"&sortBy=submittedDate&sortOrder=descending"
        )

        url = f"{self.ARXIV_API_BASE}?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": "Tiandao/1.0"})

        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read().decode("utf-8")

        return self._parse_arxiv_xml(data)

    def _parse_arxiv_xml(self, xml_data: str) -> List[ArxivPaper]:
        papers: List[ArxivPaper] = []
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }

        root = ET.fromstring(xml_data)
        for entry in root.findall("atom:entry", ns):
            arxiv_id = ""
            id_elem = entry.find("atom:id", ns)
            if id_elem is not None:
                arxiv_id = id_elem.text.split("/")[-1] if id_elem.text else ""

            title_elem = entry.find("atom:title", ns)
            title = title_elem.text.strip() if title_elem is not None else ""

            authors = []
            for author_elem in entry.findall("atom:author", ns):
                name_elem = author_elem.find("atom:name", ns)
                if name_elem is not None:
                    authors.append(name_elem.text)

            abstract_elem = entry.find("atom:summary", ns)
            abstract = abstract_elem.text.strip() if abstract_elem is not None else ""

            categories = []
            for cat_elem in entry.findall("atom:category", ns):
                term = cat_elem.get("term", "")
                if term:
                    categories.append(term)

            published_elem = entry.find("atom:published", ns)
            published = published_elem.text if published_elem is not None else ""

            pdf_url = ""
            for link in entry.findall("atom:link", ns):
                if link.get("title") == "pdf":
                    pdf_url = link.get("href", "")
                    break

            papers.append(ArxivPaper(
                arxiv_id=arxiv_id, title=title, authors=authors,
                abstract=abstract, categories=categories,
                published=published, pdf_url=pdf_url,
            ))

        return papers

    def _generate_mock_papers(self, keywords: List[str],
                                categories: List[str]) -> List[ArxivPaper]:
        papers: List[ArxivPaper] = []
        n = min(self.max_results, 30)

        for i in range(n):
            kw_subset = keywords[i % len(keywords):i % len(keywords) + 2]
            cat = categories[i % len(categories)]
            venue = np.random.choice([
                "CVPR", "NeurIPS", "ICLR", "ICML", "ACL", "AAAI", "ICCV", "",
            ]) if np.random.random() < 0.4 else ""

            papers.append(ArxivPaper(
                arxiv_id=f"2506.{10000 + i:05d}",
                title=f"{kw_subset[0].title()} Enhanced {kw_subset[1] if len(kw_subset) > 1 else 'Model'}: "
                      f"A Novel Approach to {cat.replace('cs.', '')} with {np.random.randint(10, 99)}% Improvement",
                authors=[f"Author_{i}A", f"Author_{i}B", f"Author_{i}C"],
                abstract=f"We propose a novel approach to {' '.join(kw_subset)} that achieves "
                         f"state-of-the-art results on standard benchmarks. Our method introduces "
                         f"an innovative architecture combining attention mechanisms with {kw_subset[0]} "
                         f"optimization, yielding significant improvements in both accuracy and efficiency. "
                         f"Extensive experiments on 5 datasets demonstrate the effectiveness of our approach.",
                categories=[cat],
                published=(datetime.now() - timedelta(days=i % self.lookback_days)).isoformat(),
                pdf_url=f"https://arxiv.org/pdf/2506.{10000 + i:05d}",
                venue=venue,
                citation_count=np.random.randint(0, 100),
            ))

        return papers

    def _compute_relevance(self, paper: ArxivPaper,
                             keywords: List[str]) -> Tuple[float, List[str]]:
        text = (paper.title + " " + paper.abstract).lower()
        total_weight = 0.0
        hits: List[str] = []

        for kw in keywords:
            kw_lower = kw.lower()
            count = len(re.findall(re.escape(kw_lower), text))
            if count > 0:
                weight = min(1.0, count * 0.3)
                if kw_lower in paper.title.lower():
                    weight *= 1.5
                total_weight += weight
                hits.append(kw)

        if self.venue_filter and paper.venue and paper.venue in _VENUE_FILTER:
            total_weight += 0.15

        return min(1.0, total_weight), hits

    def _save_cache_snapshot(self, scan_id: str,
                                papers: List[ArxivPaper]):
        path = os.path.join(
            self.cache_dir, f"scan_{scan_id}_{time.strftime('%Y%m%d_%H%M%S')}.json",
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"scan_id": scan_id, "papers": [p.to_dict() for p in papers]},
                f, ensure_ascii=False, indent=2,
            )

    def get_trend_keywords(self, n_keywords: int = 10) -> List[Tuple[str, float]]:
        if not self._paper_cache:
            return []

        kw_counts: Dict[str, float] = {}
        for paper in self._paper_cache.values():
            for kw in paper.matched_keywords:
                kw_counts[kw] = kw_counts.get(kw, 0) + paper.relevance_score

        sorted_kw = sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)
        total = max(sum(v for _, v in sorted_kw), 1)
        return [(kw, round(score / total, 3)) for kw, score in sorted_kw[:n_keywords]]

    def get_category_distribution(self) -> Dict[str, int]:
        dist: Dict[str, int] = {}
        for paper in self._paper_cache.values():
            for cat in paper.categories:
                dist[cat] = dist.get(cat, 0) + 1
        return dict(sorted(dist.items(), key=lambda x: x[1], reverse=True))

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_scans": self._total_scans,
            "total_matched": self._total_papers_matched,
            "cache_size": len(self._paper_cache),
            "keywords": self.keywords,
            "categories": self.categories,
            "lookback_days": self.lookback_days,
            "venue_filter": self.venue_filter,
            "trend_keywords": self.get_trend_keywords(5),
            "category_distribution": self.get_category_distribution(),
        }


__all__ = [
    "PaperDiscoveryScanner",
    "ArxivPaper",
    "PaperScanResult",
]
