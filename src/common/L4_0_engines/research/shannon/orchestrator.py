# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.shannon_orchestrator_types import AgentRunResult
"""Shannon DAG Orchestrator — DAG 调度执行器

Shannon (Keygraph) Temporal Workflow + Activities:
  - runWithConcurrencyLimit(max=5): 并发控制
  - shouldSkip: 跳过已完成的Agent
  - getProgress: 实时查询进度
  - 优雅失败: 单Agent失败不影响同层其他Agent

Tiandao:
  - execute_pipeline(): 按DAG分层执行
  - 每层内并行, 层间串行
  - checkpoint + rollback + retry
"""
import concurrent.futures
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set

from .agent_registry import AgentRegistry
from .checkpoint.manager import ShannonCheckpointMgr as CheckpointManager
from .error.classifier import DualErrorClassifier, ErrorCode
from .output.validator import OutputValidatorOutput as OutputValidator
from .workflow.container import WorkflowContainer


class DAGOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。DAGOrchestrator是Shannon时序工作流DAG调度执行器，支持并发控制+跳过已完成+实时进度+优雅失败。)

    Shannon Temporal Workflow + Activities — DAG 调度执行器

    Shannon 核心:
      - runWithConcurrencyLimit(max=5): 并发控制
      - shouldSkip: 跳过已完成的Agent
      - getProgress: 实时查询进度
      - 优雅失败: 单Agent失败不影响同层其他Agent

    Tiandao:
      - execute_pipeline(): 按DAG分层执行
      - 每层内并行, 层间串行
      - checkpoint + rollback + retry
    """

    def __init__(self, registry: AgentRegistry,
                 container: WorkflowContainer = None,
                 concurrency: int = 5):
        self._registry = registry
        self._container = container or WorkflowContainer()
        self._concurrency = concurrency
        self._checkpoints = CheckpointManager()
        self._validator = OutputValidator()
        self._classifier = DualErrorClassifier()

        self._executors: Dict[str, Callable] = {}

        self._completed: Set[str] = set()
        self._failed: Set[str] = set()
        self._skipped: Set[str] = set()
        self._history: List[AgentRunResult] = []
        self._lock = threading.Lock()

    def register_executor(self, agent_name: str, executor: Callable):
        self._executors[agent_name] = executor

    def execute_pipeline(self, initial_state: dict = None,
                         skip_completed: bool = True) -> Dict[str, Any]:
        """Shannon runWorkflow — 完整管道执行

        Returns: {results, stats, progress}
        """
        pipeline = self._registry.get_pipeline()
        state = initial_state or {}

        for layer_idx, layer in enumerate(pipeline):
            feasible = [
                name for name in layer
                if name not in self._completed
                and name not in self._skipped
                and name not in self._failed
            ]
            if not feasible:
                continue

            results = self._run_layer(feasible, state, layer_idx)

            for r in results:
                self._history.append(r)
                if r.success:
                    self._completed.add(r.agent)
                else:
                    self._failed.add(r.agent)

        return {
            "completed": len(self._completed),
            "failed": len(self._failed),
            "skipped": len(self._skipped),
            "total": len(self._registry._agents),
            "history": [
                {"agent": r.agent, "success": r.success, "error": r.error_code}
                for r in self._history[-10:]
            ],
            "pipeline": pipeline,
        }

    def _run_layer(self, agent_names: List[str],
                   state: dict, layer_idx: int) -> List[AgentRunResult]:
        """Shannon runWithConcurrencyLimit — 并发执行同一层Agent"""
        results = []

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self._concurrency, len(agent_names))
        ) as executor:
            futures = {
                executor.submit(self._run_single_agent, name, state): name
                for name in agent_names
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    name = futures[future]
                    results.append(AgentRunResult(
                        agent=name, success=False,
                        error_message=str(e)[:500],
                    ))

        return results

    def _run_single_agent(self, agent_name: str,
                           state: dict) -> AgentRunResult:
        """Shannon runAgentActivity — 单Agent完整生命周期"""
        agent = self._registry[agent_name]
        retry_policy = DualErrorClassifier.get_retry_policy(agent.retry_config)
        t0 = time.time()

        cid = self._checkpoints.checkpoint(agent_name, state)

        executor = self._executors.get(agent_name, lambda s: {"done": True})
        output = None
        last_error = ""

        for attempt in range(retry_policy["max_retries"] + 1):
            try:
                output = executor(state)

                validation = self._validator.validate(
                    agent_name, output, self._checkpoints
                )
                if not validation.valid:
                    if attempt < retry_policy["max_retries"]:
                        self._checkpoints.rollback()
                        time.sleep(retry_policy["backoff_s"] * (2 ** (attempt - 1)) / 1000.0)
                        continue
                    raise ValueError(validation.reason)

                return AgentRunResult(
                    agent=agent_name, success=True,
                    output=output, checkpoint_id=cid,
                    duration_ms=(time.time() - t0) * 1000,
                )

            except Exception as e:
                last_error = str(e)
                err_code, _ = self._classifier.classify(e)

                if not self._classifier.is_retryable(err_code):
                    break

                if attempt < retry_policy["max_retries"]:
                    self._checkpoints.rollback()
                    time.sleep(retry_policy["backoff_s"] * (2 ** attempt) / 1000.0)

        return AgentRunResult(
            agent=agent_name, success=False,
            error_code=ErrorCode.AGENT_EXECUTION_FAILED.value,
            error_message=last_error[:500],
            retries=retry_policy["max_retries"],
            checkpoint_id=cid,
            duration_ms=(time.time() - t0) * 1000,
        )

    def skip_agent(self, agent_name: str):
        self._skipped.add(agent_name)

    def get_progress(self) -> Dict[str, Any]:
        """Shannon getProgress — 实时进度查询"""
        pipeline = self._registry.get_pipeline()
        return {
            "completed": sorted(self._completed),
            "failed": sorted(self._failed),
            "skipped": sorted(self._skipped),
            "pipeline_depth": len(pipeline),
            "completed_count": len(self._completed),
            "total_count": len(self._registry._agents),
            "current_layer": next(
                (i for i, layer in enumerate(pipeline)
                 if any(name not in self._completed and name not in self._failed
                        and name not in self._skipped for name in layer)),
                len(pipeline)
            ),
        }

    def reset(self):
        self._completed.clear()
        self._failed.clear()
        self._skipped.clear()
        self._history.clear()
        self._checkpoints.clear()
        self._validator.reset_retries()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "registry": self._registry.stats,
            "checkpoints": self._checkpoints.stats,
            "validator": self._validator.stats,
            "classifier": self._classifier.stats,
            "progress": self.get_progress(),
        }
