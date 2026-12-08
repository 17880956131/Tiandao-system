
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VerifiedFact:
    fact_id: str = ""
    claim: str = ""
    source_url: str = ""
    source_title: str = ""
    extracted_evidence: str = ""
    confidence_before: float = 0.0
    confidence_after: float = 0.0
    verdict: str = "unverified"
    verification_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_verification_dict(self) -> Dict:
        return {
            "fact_id": self.fact_id,
            "claim": self.claim[:200],
            "source": self.source_url[:100],
            "evidence": self.extracted_evidence[:500],
            "confidence": {
                "before": round(self.confidence_before, 3),
                "after": round(self.confidence_after, 3),
                "delta": round(self.confidence_after - self.confidence_before, 3),
            },
            "verdict": self.verdict,
            "verification_ms": round(self.verification_time_ms, 1),
        }


@dataclass
class VerificationRunResult:
    facts: List[VerifiedFact] = field(default_factory=list)
    n_verified: int = 0
    n_failed: int = 0
    n_contradicted: int = 0
    total_ms: float = 0.0
    avg_confidence_delta: float = 0.0

    def to_report(self) -> Dict:
        return {
            "n_facts": len(self.facts),
            "verified": self.n_verified,
            "failed": self.n_failed,
            "contradicted": self.n_contradicted,
            "avg_confidence_delta": round(self.avg_confidence_delta, 3),
            "total_ms": round(self.total_ms, 1),
            "facts": [f.to_verification_dict() for f in self.facts[:10]],
        }


_SEARCH_URL_TEMPLATES = {
    "fact": "https://www.google.com/search?q={query}",
    "price": "https://www.google.com/search?q={query}+price+2026",
    "definition": "https://en.wikipedia.org/wiki/{query}",
    "news": "https://news.google.com/search?q={query}",
}


class WebwrightVerificationBridge(BaseModule):

    def __init__(self, webwright_adapter: Any = None,
                   anysearch_adapter: Any = None,
                   confidence_threshold: float = 0.6,
                   max_facts_per_run: int = 10,
                   search_template: str = "fact"):
        self._ww = webwright_adapter
        self._anysearch = anysearch_adapter
        self.confidence_threshold = confidence_threshold
        self.max_facts_per_run = max_facts_per_run
        self.search_template = search_template

        self._verified_cache: Dict[str, VerifiedFact] = {}
        self._run_history: List[VerificationRunResult] = []
        self._total_verifications = 0

        if self._ww is None:
            try:
                from common.L4_0_engines.desktop.webwright.browser.adapter import (
                    WebwrightBrowserAdapter,
                )
                self._ww = WebwrightBrowserAdapter(max_steps=5)
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)
        if self._anysearch is None:
            try:
                from common.L2_0_tools.inference.search.anysearch_adapter import AnySearchAdapter
                self._anysearch = AnySearchAdapter()
            except ImportError as e:
                logger.debug("__init__ 执行失败: %s", e)

    def verify_fact(self, claim: str,
                      confidence_before: float = 0.5,
                      search_type: str = "fact",
                      fact_id: str = "") -> VerifiedFact:
        cache_key = hashlib.md5(
            f"{claim[:100]}_{search_type}".encode(),
        ).hexdigest()[:16]

        if cache_key in self._verified_cache:
            cached = self._verified_cache[cache_key]
            cached.verification_time_ms = 0.0
            return cached

        t0 = time.time() * 1000
        fid = fact_id or hashlib.md5(
            f"{claim}_{time.time_ns()}".encode(),
        ).hexdigest()[:12]

        source_url = ""
        source_title = ""
        evidence = ""
        confidence_after = confidence_before
        verdict = "unverified"

        query = claim[:150].replace(" ", "+")
        search_url = _SEARCH_URL_TEMPLATES.get(
            search_type, _SEARCH_URL_TEMPLATES["fact"],
        ).format(query=query)

        try:
            if self._anysearch:
                results = self._anysearch.search(claim[:200]) or []
                if results:
                    source_title = str(results[0])[:200] if isinstance(results[0], str) else str(results[0])
                    source_url = search_url
                    evidence = source_title[:500]
                    confidence_after = min(1.0, confidence_before + 0.15)
                    verdict = "verified"
            elif self._ww:
                run = self._ww.run(
                    f"Search and extract information about: {claim[:150]}",
                    start_url=search_url,
                )
                if run.structured_output:
                    extracted = run.structured_output.get("extracted", [])
                    if extracted:
                        evidence = str(extracted[:3])[:500]
                        source_url = search_url
                        source_title = str(extracted[0])[:200] if extracted else ""
                        confidence_after = min(1.0, confidence_before + 0.2)
                        verdict = "verified"
                else:
                    verdict = "failed"
            else:
                # [P573续 2026-10-13 L6/L10] 无验证后端时显式声明 unavailable，
                # 禁伪造证据文本（原 "Mock verification:..." 假证据已删）；
                # 未验证不加置信（原 +0.05 伪装已删）——"能运行"≠"已验证"。
                evidence = "验证后端未配置（anysearch/webwright 均不可用），无法采集对抗性证据"
                source_url = search_url
                verdict = "unverified"

        except Exception as e:
            logger.debug("验证失败: %s → %s", claim[:50], e)
            verdict = "failed"
            evidence = f"验证错误: {str(e)[:200]}"

        fact = VerifiedFact(
            fact_id=fid, claim=claim,
            source_url=source_url, source_title=source_title,
            extracted_evidence=evidence,
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            verdict=verdict,
            verification_time_ms=time.time() * 1000 - t0,
        )

        self._verified_cache[cache_key] = fact
        self._total_verifications += 1
        return fact

    def verify_from_triple_verification(self, low_confidence_items:
                                          List[Dict[str, Any]]) -> VerificationRunResult:
        t0 = time.time() * 1000
        facts: List[VerifiedFact] = []
        n_verified = 0
        n_failed = 0
        n_contradicted = 0

        items = low_confidence_items[:self.max_facts_per_run]

        for item in items:
            claim = item.get("claim", item.get("text", item.get("fact", "")))
            confidence = float(item.get("confidence", 0.5))
            line_type = item.get("line_type", "unknown")

            if confidence >= self.confidence_threshold:
                continue

            if any(kw in claim.lower() for kw in [
                "price", "价格", "cost", "费用", "stock", "股价",
            ]):
                stype = "price"
            elif any(kw in claim.lower() for kw in [
                "definition", "定义", "what is", "什么是",
            ]):
                stype = "definition"
            elif any(kw in claim.lower() for kw in [
                "news", "新闻", "latest", "最新",
            ]):
                stype = "news"
            else:
                stype = "fact"

            fact = self.verify_fact(
                claim=claim, confidence_before=confidence,
                search_type=stype,
                fact_id=f"{line_type}_{len(facts)}",
            )

            if fact.verdict == "verified":
                n_verified += 1
            elif fact.verdict == "failed":
                n_failed += 1

            if fact.confidence_after < fact.confidence_before:
                n_contradicted += 1

            facts.append(fact)

        avg_delta = (
            np.mean([f.confidence_after - f.confidence_before for f in facts])
            if facts else 0.0
        )

        result = VerificationRunResult(
            facts=facts, n_verified=n_verified,
            n_failed=n_failed, n_contradicted=n_contradicted,
            total_ms=time.time() * 1000 - t0,
            avg_confidence_delta=avg_delta,
        )

        self._run_history.append(result)
        return result

    def to_triple_verification_vector(self, fact: VerifiedFact,
                                        dim: int = 128) -> np.ndarray:
        vector = np.zeros(dim, dtype=np.float32)
        claim = fact.claim[:dim]
        for i, ch in enumerate(claim):
            vector[i % dim] += ord(ch) / 255.0
        vector[:4] = [
            fact.confidence_after,
            fact.confidence_before,
            fact.confidence_after - fact.confidence_before,
            1.0 if fact.verdict == "verified" else 0.0,
        ]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_verifications": self._total_verifications,
            "cache_size": len(self._verified_cache),
            "confidence_threshold": self.confidence_threshold,
            "max_facts_per_run": self.max_facts_per_run,
            "has_webwright": self._ww is not None,
            "has_anysearch": self._anysearch is not None,
            "recent_verdicts": {
                "verified": sum(1 for f in self._verified_cache.values()
                                 if f.verdict == "verified"),
                "failed": sum(1 for f in self._verified_cache.values()
                               if f.verdict == "failed"),
                "unverified": sum(1 for f in self._verified_cache.values()
                                   if f.verdict == "unverified"),
            },
            "n_runs": len(self._run_history),
            "avg_facts_per_run": (
                np.mean([len(r.facts) for r in self._run_history])
                if self._run_history else 0
            ),
        }


__all__ = [
    "WebwrightVerificationBridge",
    "VerifiedFact",
    "VerificationRunResult",
]
