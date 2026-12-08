# -*- coding: utf-8 -*-
from __future__ import annotations
"""编程学习者类型定义 — 执行结果、任务、存储解法和学习事件

这是 programming_learner 拆分的类型层，所有 dataclass 定义集中于此，
避免各模块之间的循环导入。
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ExecutionResult:
    """代码执行结果"""
    success: bool
    stdout: str
    stderr: str
    return_value: Any = None
    error_type: str = ""
    error_line: int = 0
    error_message: str = ""
    execution_time_ms: float = 0.0
    is_timeout: bool = False
    is_security_blocked: bool = False
    cognitive_impact: Dict[str, float] = field(default_factory=dict)
    error: 'Any' = None
    execution_time: 'Any' = None
    result: 'Any' = None
    status: 'Any' = None
    task_id: 'Any' = None
    action_type: 'Any' = None
    duration: 'Any' = None

    @property
    def is_correct(self) -> bool:
        return self.success and not self.stderr and not self.error_message

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success, "stdout": self.stdout[:200],
            "error_type": self.error_type, "error_line": self.error_line,
            "error_message": self.error_message[:200],
            "time_ms": round(self.execution_time_ms, 2),
            "is_correct": self.is_correct,
        }


@dataclass
class CodeTask:
    """编程任务"""
    task_id: str
    description: str
    function_name: str = ""
    input_example: Any = None
    expected_output: Any = None
    test_cases: List[Dict[str, Any]] = field(default_factory=list)
    hints: List[str] = field(default_factory=list)
    max_attempts: int = 10
    difficulty: str = "beginner"
    concepts: List[str] = field(default_factory=list)
    reference_knowledge: str = ""

    def to_prompt(self) -> str:
        parts = [f"任务: {self.description}"]
        if self.function_name:
            parts.append(f"函数名: {self.function_name}")
        if self.input_example is not None:
            parts.append(f"输入示例: {self.input_example}")
        if self.expected_output is not None:
            parts.append(f"期望输出: {self.expected_output}")
        if self.test_cases:
            cases = ", ".join(
                f"{tc.get('input')}→{tc.get('expected')}"
                for tc in self.test_cases[:3])
            parts.append(f"测试用例: {cases}")
        return "\n".join(parts)


@dataclass
class StoredSolution:
    """一条已存储的成功解法"""
    task_id: str
    code: str
    passed_at_attempt: int
    execution_time_ms: float
    concepts_involved: List[str]
    template_hash: str
    cognitive_state_snapshot: Dict[str, float]
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id, "code_preview": self.code[:100],
            "attempt": self.passed_at_attempt,
            "concepts": self.concepts_involved,
        }


@dataclass
class LearningEpisode:
    """一次完整的编程学习事件"""

    task_id: str
    description: str
    success: bool
    attempts_made: int
    final_code: str
    error_summary: List[str]
    time_total_ms: float
    concepts_learned: List[str]
    cognitive_delta: Dict[str, float]
    timestamp: float = field(default_factory=time.time)
    accepted: 'Any' = None
    cognitive_state: 'Any' = None
    concept_id: 'Any' = None
    label: 'Any' = None
    lang: 'Any' = None
    source: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id, "success": self.success,
            "attempts": self.attempts_made,
            "code_preview": self.final_code[:80],
            "errors": self.error_summary[:3],
            "time_ms": round(self.time_total_ms, 1),
            "concepts": self.concepts_learned,
        }


# 域前缀别名 — 消除与 decision/loop_types / concept/label_types 的命名歧义
ProgramExecutionResult = ExecutionResult
ProgramLearningEpisode = LearningEpisode
