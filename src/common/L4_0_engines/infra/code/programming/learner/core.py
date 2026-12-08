# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
"""编程自学习引擎 — 生成→执行→反思→记忆 完整闭环。

核心组件:
  - ProgrammingLearner: 顶层编排器
  - 生成→执行→反思→修正 (最多 max_attempts 次)
  - 成功→存储到 CodeLearnerMemory → 更新认知状态
  - 批量学习 learn_batch / 课程学习 learn_curriculum

用法:
  learner = ProgrammingLearner()
  episode = learner.learn(CodeTask(
      task_id="fib_1",
      description="写一个函数计算斐波那契数列的第n项",
      function_name="fibonacci",
      test_cases=[{"input": 10, "expected": 55}],
  ))
"""
import hashlib
import logging
import time
import traceback
from typing import Any, Dict, List, Optional

from common.L2_0_tools.importer.dynamic import inject_locals, resolve, init

from common.L4_0_engines.infra.code.generator import CodeGenerator
from common.L4_0_engines.infra.code.learner.memory import CodeLearnerMemory
from common.L4_0_engines.pipelines.execution.analyzer import ExecutionAnalyzer
from common.L1_0_definitions.types.programming_types import (
    CodeTask,
    ExecutionResult,
    LearningEpisode,
    StoredSolution,
)

# [dynamic] from .cognitive_wave_monitor import CognitiveWaveState
inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")

logger = logging.getLogger(__name__)


class ProgrammingLearner(BaseModule):
    """编程自学习引擎 — 生成→执行→反思→记忆 完整闭环。

    流程:
      1. 接收 CodeTask
      2. CodeGenerator 生成代码 (查模板→查记忆→空模板)
      3. 通过 CodeSandbox 安全执行
      4. ExecutionAnalyzer 分析结果
      5. 如果失败 → 提取修正建议 → 调整认知状态 → 重新生成
      6. 如果成功 → 存储到 CodeLearnerMemory → 更新认知状态
    """

    def __init__(self, sandbox=None):
        self._sandbox = sandbox
        self._generator = CodeGenerator()
        self._memory = CodeLearnerMemory()
        self._analyzer = ExecutionAnalyzer()
        self._generator._memory = self._memory
        self._episodes: List[LearningEpisode] = []
        self._current_confidence = 1.0
        self._cognitive_state: Dict[str, float] = {
            "energy": 0.7, "entropy": 0.2, "attention": 0.8,
        }
        self._total_code_executions = 0

    def bind_sandbox(self, sandbox) -> None:
        self._sandbox = sandbox

    def set_cognitive_state(self, energy: float, entropy: float,
                            attention: float) -> None:
        self._cognitive_state = {
            "energy": energy, "entropy": entropy, "attention": attention}

    def _execute(self, code: str) -> ExecutionResult:
        """执行代码 — 优先用沙箱, 退回到 exec"""
        self._total_code_executions += 1

        if self._sandbox and hasattr(self._sandbox, 'execute'):
            try:
                raw = self._sandbox.execute(code)
                return ExecutionResult(
                    success=raw.get("success", False),
                    stdout=str(raw.get("stdout", "")),
                    stderr=str(raw.get("stderr", "")),
                    return_value=raw.get("result"),
                    error_type="",
                    error_message=raw.get("error", ""),
                    execution_time_ms=raw.get("duration_ms", 0),
                    is_timeout="超时" in str(raw.get("error", "")),
                    is_security_blocked=not raw.get(
                        "success", True) and "禁止" in str(raw.get("error", "")),
                )
            except Exception as e:
                return ExecutionResult(
                    success=False, stdout="", stderr=str(e),
                    error_type=type(e).__name__, error_message=str(e))

        t0 = time.time()
        local_env: Dict[str, Any] = {}
        try:
            exec(code, {"__builtins__": __builtins__}, local_env)
            elapsed = (time.time() - t0) * 1000
            return ExecutionResult(
                success=True, stdout="", stderr="",
                return_value=local_env,
                execution_time_ms=elapsed)
        except SyntaxError as e:
            elapsed = (time.time() - t0) * 1000
            return ExecutionResult(
                success=False, stdout="", stderr=str(e),
                error_type="SyntaxError", error_line=e.lineno or 0,
                error_message=str(e), execution_time_ms=elapsed)
        except Exception as e:
            elapsed = (time.time() - t0) * 1000
            return ExecutionResult(
                success=False, stdout="", stderr=traceback.format_exc(),
                error_type=type(e).__name__, error_message=str(e),
                execution_time_ms=elapsed)

    def _run_test_case(self, code: str, test_case: Dict[str, Any],
                       function_name: str) -> ExecutionResult:
        """运行单个测试用例"""
        test_input = test_case.get("input")
        expected = test_case.get("expected")

        wrapper = f"{code}\n\nresult = {function_name}({repr(test_input)})"
        result = self._execute(wrapper)

        if result.success and expected is not None:
            func_result = None
            if result.return_value is not None:
                func_result = result.return_value.get("result")
            result.success = (func_result == expected)
            if not result.success:
                result.error_message = (
                    f"输出不匹配: 得到 {func_result}, 期望 {expected}")
        return result

    def learn(self, task: CodeTask) -> LearningEpisode:
        """主学习循环 — 针对一个任务进行 生成→执行→反思→修正。

        Returns:
            LearningEpisode (包含完整学习过程)
        """
        t_start = time.time()
        errors: List[str] = []
        final_code = ""
        success = False

        fail_count = self._analyzer.get_error_stats().get("SyntaxError", 0)
        if fail_count > 3:
            self._cognitive_state["attention"] = min(
                1.0, self._cognitive_state["attention"] + 0.1)

        for attempt in range(1, task.max_attempts + 1):
            self._memory.record_attempt()

            code, gen_confidence = self._generator.generate(
                task, self._cognitive_state, attempt)
            self._current_confidence = gen_confidence

            all_passed = True
            last_result = None

            if task.test_cases:
                for tc in task.test_cases:
                    result = self._run_test_case(
                        code, tc, task.function_name)
                    if not result.success:
                        all_passed = False
                        last_result = result
                        break
            else:
                result = self._execute(code)
                last_result = result
                all_passed = result.success
                if not all_passed and task.expected_output is not None:
                    all_passed = False

            if last_result is None:
                last_result = ExecutionResult(
                    success=True, stdout="", stderr="")

            analysis = self._analyzer.analyze(
                last_result,
                task.test_cases[0].get("expected") if task.test_cases else task.expected_output)

            if all_passed and last_result.is_correct:
                success = True
                final_code = code
                concepts = self._extract_concepts(code, task)

                hash_val = int(hashlib.md5(code.encode()).hexdigest(), 16)
                solution = StoredSolution(
                    task_id=task.task_id, code=code,
                    passed_at_attempt=attempt,
                    execution_time_ms=last_result.execution_time_ms,
                    concepts_involved=concepts,
                    template_hash=str(hash_val % 1000000),
                    cognitive_state_snapshot=dict(self._cognitive_state),
                )
                self._memory.store(solution)

                cog_effect = analysis.get("cognitive_effect", {})
                self._cognitive_state["energy"] = min(1.0, self._cognitive_state.get(
                    "energy", 0.7) + cog_effect.get("energy", 0) + 0.05)
                self._cognitive_state["entropy"] = max(0.0, self._cognitive_state.get(
                    "entropy", 0.2) + cog_effect.get("entropy", 0) - 0.03)
                break
            else:
                self._memory.record_failure()
                error_info = (
                    f"[第{attempt}次] {analysis['error_category']}: "
                    f"{analysis['fix_hint'][:80]}")
                errors.append(error_info)

                cog_effect = analysis.get("cognitive_effect", {})
                self._cognitive_state["energy"] = max(0.1, self._cognitive_state.get(
                    "energy", 0.7) + cog_effect.get("energy", 0))
                self._cognitive_state["entropy"] = min(1.0, self._cognitive_state.get(
                    "entropy", 0.2) + cog_effect.get("entropy", 0))
                self._cognitive_state["attention"] = min(1.0, self._cognitive_state.get(
                    "attention", 0.8) + cog_effect.get("attention", 0) + 0.02)

                self._current_confidence = max(
                    0.05, self._current_confidence + analysis["confidence_impact"])

                if analysis["severity"] == "critical":
                    break

        total_ms = (time.time() - t_start) * 1000
        if not success:
            final_code = code if 'code' in dir() else ""

        episode = LearningEpisode(
            task_id=task.task_id, description=task.description,
            success=success, attempts_made=(
                attempt if success else task.max_attempts),
            final_code=final_code, error_summary=errors,
            time_total_ms=total_ms,
            concepts_learned=(
                self._extract_concepts(final_code, task) if success else []),
            cognitive_delta={
                "energy": (self._cognitive_state.get("energy", 0.7)
                           - (0.7 - (0.05 if success else -0.05))),
                "confidence": self._current_confidence,
            },
        )
        self._episodes.append(episode)
        return episode

    def learn_batch(self, tasks: List[CodeTask]) -> List[LearningEpisode]:
        """批量学习 — 多个任务逐个执行"""
        episodes = []
        for task in tasks:
            ep = self.learn(task)
            episodes.append(ep)
        return episodes

    def learn_curriculum(self, tasks: List[CodeTask]) -> Dict[str, Any]:
        """课程学习 — 从易到难逐步学习, 难任务可借鉴简单任务的经验。

        如果连续失败任务超过允许次数, 暂停并返回状态。
        """
        episodes = []
        consecutive_failures = 0
        max_consecutive_fails = 3

        for task in tasks:
            ep = self.learn(task)
            episodes.append(ep)
            if ep.success:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_fails:
                    break

        return {
            "total_tasks": len(tasks),
            "completed": len(episodes),
            "successes": sum(1 for e in episodes if e.success),
            "failures": sum(1 for e in episodes if not e.success),
            "consecutive_failures": consecutive_failures,
            "episodes": [e.to_dict() for e in episodes],
        }

    def _extract_concepts(self, code: str, task: CodeTask) -> List[str]:
        concepts = list(task.concepts)
        if "for " in code:
            concepts.append("loop_for")
        if "while " in code:
            concepts.append("loop_while")
        if "if " in code:
            concepts.append("condition_if")
        if "def " in code:
            concepts.append("function_def")
        if "return " in code:
            concepts.append("return")
        if "try:" in code:
            concepts.append("try_except")
        if "class " in code:
            concepts.append("class")
        if "import " in code:
            concepts.append("import")
        return list(set(concepts))

    def progress(self) -> Dict[str, Any]:
        """学习进度报告"""
        mem_stats = self._memory.stats()
        err_stats = self._analyzer.get_error_stats()
        return {
            "memory": mem_stats,
            "error_distribution": err_stats,
            "common_fix": self._analyzer.common_fix_hint(),
            "cognitive_state": dict(self._cognitive_state),
            "current_confidence": round(self._current_confidence, 3),
            "total_executions": self._total_code_executions,
            "total_episodes": len(self._episodes),
            "recent_episodes": [e.to_dict() for e in self._episodes[-5:]],
        }

    def get_memory(self) -> CodeLearnerMemory:
        return self._memory

    def get_cognitive_wave(self) -> CognitiveWaveState:
        return CognitiveWaveState(
            energy=self._cognitive_state.get("energy", 0.7),
            entropy=self._cognitive_state.get("entropy", 0.2),
            attention=self._cognitive_state.get("attention", 0.8),
            source="programming_learner",
            object_label="code_learning",
            metadata={"confidence": self._current_confidence,
                       "episodes": len(self._episodes)},
        )

    def export_state(self) -> Dict[str, Any]:
        return self.progress()
