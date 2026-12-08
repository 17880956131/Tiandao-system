
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.desktop.self_repair_types import SelfRepairResult

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RepairCandidate:
    action_idx: int = 0
    original_selector: str = ""
    alternative_selectors: List[str] = field(default_factory=list)
    score: float = 0.0
    strategy: str = ""

    def to_dict(self) -> Dict:
        return {
            "action": self.action_idx,
            "original": self.original_selector,
            "alternatives": self.alternative_selectors[:3],
            "score": round(self.score, 3),
            "strategy": self.strategy,
        }


class WebwrightRepairExtension(BaseModule):

    SELECTOR_REPAIR_STRATEGIES: Dict[str, List[str]] = {
        "id": [
            "select by id attribute (slower, more specific)",
            "select by partial-id matching",
        ],
        "class": [
            "select by class substring match",
            "select by aria-label fallback",
            "select by text content",
        ],
        "css": [
            "decompose into simpler selectors",
            "use XPath fallback",
            "use text-content proximity",
        ],
        "timeout": [
            "extend wait timeout + 5s",
            "wait for network idle instead",
            "wait for specific element visibility",
        ],
        "block": [
            "retry with different User-Agent",
            "add referrer header",
            "increase delay between requests",
            "switch to mobile viewport",
        ],
    }

    @classmethod
    def generate_alternatives(cls, failed_selector: str,
                                   error_type: str = "css",
                                   current_step: int = 0) -> List[RepairCandidate]:
        candidates: List[RepairCandidate] = []

        strategies = cls.SELECTOR_REPAIR_STRATEGIES.get(error_type, cls.SELECTOR_REPAIR_STRATEGIES["css"])

        if "id" in failed_selector.lower() or failed_selector.startswith("#"):
            base_id = failed_selector.replace("#", "")
            candidates.extend([
                RepairCandidate(
                    action_idx=current_step,
                    original_selector=failed_selector,
                    alternative_selectors=[
                        f"[id*='{base_id[:8]}']",
                        f"#{base_id[:12]}",
                        f"*[id='{base_id}']",
                    ],
                    score=0.7, strategy="id_partial",
                ),
            ])

        if error_type in ("css", "class"):
            parts = failed_selector.replace(".", " ").replace(">", " ").split()
            for i in range(max(1, len(parts) - 1), 0, -1):
                simpler = " ".join(parts[:i])
                candidates.append(RepairCandidate(
                    action_idx=current_step,
                    original_selector=failed_selector,
                    alternative_selectors=[simpler, f"//{simpler}", f"text='{parts[0]}'"],
                    score=0.5 + 0.1 * i / max(len(parts), 1),
                    strategy="decompose",
                ))

        if error_type in ("timeout", "block"):
            candidates.append(RepairCandidate(
                action_idx=current_step,
                original_selector="page.wait_for_load_state('networkidle', timeout=15000)",
                alternative_selectors=[
                    "page.wait_for_load_state('load')",
                    "page.wait_for_timeout(5000)",
                    "page.wait_for_selector('body')",
                ],
                score=0.6, strategy="extend_timeout",
            ))

        if error_type == "block":
            candidates.append(RepairCandidate(
                action_idx=current_step,
                original_selector="page.goto(url)",
                alternative_selectors=[
                    "page.goto(url, wait_until='domcontentloaded')",
                    "page.goto(url, referer='https://www.google.com/')",
                    "page.set_extra_http_headers({'Accept-Language': 'en-US'})",
                ],
                score=0.5, strategy="anti_block",
            ))

        if not candidates:
            candidates.append(RepairCandidate(
                action_idx=current_step,
                original_selector=failed_selector,
                alternative_selectors=[
                    "body",
                    "main",
                    "*[role='main']",
                    "document.querySelector('body')",
                ],
                score=0.3, strategy="fallback_root",
            ))

        return candidates

    @classmethod
    def classify_error(cls, error_message: str) -> str:
        msg = error_message.lower() if error_message else ""
        if "timeout" in msg:
            return "timeout"
        if any(kw in msg for kw in ["block", "403", "429", "captcha", "denied"]):
            return "block"
        if any(kw in msg for kw in ["selector", "element", "not found", "no such"]):
            return "css"
        if "id" in msg:
            return "id"
        if "class" in msg or "." in msg:
            return "class"
        return "css"

    @classmethod
    def run_self_repair_loop(cls, execute_fn, action: Dict,
                               step_idx: int, max_retries: int = 3,
                               anti_blocking: Any = None) -> Tuple[Any, SelfRepairResult]:
        t_start = time.time() * 1000
        repair_candidates: List[RepairCandidate] = []
        last_error = ""
        error_type = "css"

        for retry in range(max_retries + 1):
            try:
                if anti_blocking and retry > 0:
                    delay = anti_blocking.random_delay() * (retry + 1)
                    time.sleep(delay / 1000.0)

                result = execute_fn(action, step_idx, {})
                return result, SelfRepairResult(
                    success=True,
                    original_error=last_error,
                    repair_attempts=retry,
                    final_action_idx=step_idx,
                    candidates=repair_candidates,
                    total_repair_ms=time.time() * 1000 - t_start,
                )
            except Exception as e:
                last_error = str(e)
                error_type = cls.classify_error(last_error)
                logger.debug("Webwright 自修复: step=%d retry=%d/%d error=%s",
                              step_idx, retry + 1, max_retries, error_type)

                selector = action.get("params", {}).get(
                    "selector", action.get("params", {}).get(
                        "click_selector", action.get("code", ""),
                    ),
                )
                candidates = cls.generate_alternatives(
                    str(selector), error_type, step_idx,
                )
                repair_candidates.extend(candidates)

                if retry < max_retries:
                    best_candidate = max(candidates, key=lambda c: c.score)
                    if best_candidate.alternative_selectors:
                        alt = best_candidate.alternative_selectors[0]
                        if "selector" in action.get("params", {}):
                            action["params"]["selector"] = alt
                        if "click_selector" in action.get("params", {}):
                            action["params"]["click_selector"] = alt

        return None, SelfRepairResult(
            success=False,
            original_error=last_error,
            repair_attempts=max_retries,
            final_action_idx=step_idx,
            repaired_selector=action.get("params", {}).get("selector", ""),
            candidates=repair_candidates,
            total_repair_ms=time.time() * 1000 - t_start,
        )

    @classmethod
    def get_repair_statistics(cls, results: List[SelfRepairResult]) -> Dict[str, Any]:
        if not results:
            return {"status": "no_repairs"}

        success_count = sum(1 for r in results if r.success)
        avg_attempts = np.mean([r.repair_attempts for r in results]) if results else 0
        avg_time = np.mean([r.total_repair_ms for r in results]) if results else 0

        return {
            "total_repairs": len(results),
            "success_rate": round(success_count / len(results), 3),
            "avg_attempts": round(avg_attempts, 1),
            "avg_repair_ms": round(avg_time, 1),
            "strategies_used": list(set(
                s.strategy for r in results for s in r.candidates
            )),
        }


__all__ = [
    "WebwrightRepairExtension",
    "RepairCandidate",
    "SelfRepairResult",
]
