# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""代码记忆库 — 存储成功解法, 提取可复用模式。

功能:
  1. 存储成功解法 (按概念索引)
  2. 提取代码模板/模式 (跨任务迁移)
  3. 根据任务相似度检索历史解法
"""
import re
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.programming_types import StoredSolution


class CodeLearnerMemory(BaseModule):
    """代码记忆库 — 存储成功解法, 提取可复用模式"""

    MAX_SOLUTIONS = 200

    def __init__(self):
        self._solutions: Dict[str, StoredSolution] = {}
        self._concept_index: Dict[str, List[str]] = {}
        self._templates: Dict[str, str] = {}
        self._total_solved = 0
        self._total_attempts = 0
        self._total_failures = 0

    def store(self, solution: StoredSolution) -> None:
        key = solution.task_id
        self._solutions[key] = solution
        for concept in solution.concepts_involved:
            if concept not in self._concept_index:
                self._concept_index[concept] = []
            if key not in self._concept_index[concept]:
                self._concept_index[concept].append(key)
        self._total_solved += 1

        if len(self._solutions) > self.MAX_SOLUTIONS:
            oldest = min(self._solutions.values(), key=lambda s: s.timestamp)
            del self._solutions[oldest.task_id]

        self._extract_template(solution)

    def _extract_template(self, solution: StoredSolution) -> None:
        code = solution.code
        patterns = {
            "loop_for": r"for\s+\w+\s+in\s+(range|enumerate|zip)",
            "loop_while": r"while\s+",
            "list_comprehension": r"\[.*for\s+\w+\s+in",
            "condition_if": r"if\s+",
            "function_def": r"def\s+(\w+)\s*\(",
            "return": r"return\s+",
            "try_except": r"try\s*:",
            "with_statement": r"with\s+",
        }
        for name, pattern in patterns.items():
            if re.search(pattern, code):
                if name not in self._templates:
                    self._templates[name] = code
                elif len(code) < len(self._templates[name]):
                    self._templates[name] = code

    def record_attempt(self) -> None:
        self._total_attempts += 1

    def record_failure(self) -> None:
        self._total_failures += 1

    def retrieve_by_concept(self, concept: str) -> List[StoredSolution]:
        task_ids = self._concept_index.get(concept, [])
        return [self._solutions[tid] for tid in task_ids if tid in self._solutions]

    def retrieve_similar(self, task_description: str,
                         top_k: int = 3) -> List[StoredSolution]:
        """基于关键词匹配检索相似历史解法"""
        words = set(re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', task_description.lower()))
        scores = []
        for key, sol in self._solutions.items():
            task_words = set(re.findall(
                r'[\u4e00-\u9fff]+|[a-zA-Z]+', sol.task_id.lower()))
            overlap = len(words & task_words)
            if overlap > 0:
                scores.append((sol, overlap))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [s for s, _ in scores[:top_k]]

    def get_template(self, pattern_name: str) -> Optional[str]:
        return self._templates.get(pattern_name)

    def stats(self) -> Dict[str, Any]:
        return {
            "total_solved": self._total_solved,
            "total_attempts": self._total_attempts,
            "total_failures": self._total_failures,
            "success_rate": (
                self._total_solved / max(self._total_attempts, 1)),
            "stored_solutions": len(self._solutions),
            "concepts_indexed": len(self._concept_index),
            "templates_extracted": len(self._templates),
        }
