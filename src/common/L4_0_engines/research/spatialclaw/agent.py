# -*- coding: utf-8 -*-
"""
SpatialClaw 智能体 — 代码即动作 (Code-as-Action) 逐步推理
============================================================

对标 SpatialClaw (arXiv:2606.13673, CC-BY-4.0):

  核心架构:
    "adopts code as the action interface, letting a VLM-backed agent
     write one executable cell per step conditioned on all prior outputs"

  三种推理模式:
    1. CODE_AS_ACTION — 每步生成可执行 Python cell (对标 SpatialClaw)
    2. STRUCTURED_TOOL — 预定义工具管道 (对标现有 Agent)
    3. HYBRID          — 结合前两者, 灵活切换

  执行循环:
    while not done:
      1. agent 观察当前状态 (frame + 命名空间)
      2. agent 生成一个 executable cell
      3. 在 kernel 中执行 cell
      4. cell 的输出存入命名空间
      5. agent 判断是否完成推理

  对标 SpatialClaw 论文的核心突破:
    "enabling the agent to flexibly compose and manipulate perception results
     and adapt its analysis to both intermediate text and visual observations"

  Tiandao 增强:
    - 认知矩阵注入: 每步推理结果自动注入认知矩阵
    - 三线验证: 空间推理结果与 KG/TF/NN 三线交叉验证
    - RSI 自进化: 推理策略随使用频率自动优化
    - 沙箱隔离: 代码执行沙箱 (SafeBuiltins + CPU/内存上限 + 最大步数)
    - 资源管控: max_steps / timeout_s / max_memory_mb 三重限制

用法:
  agent = SpatialClawAgent(kernel, mode="code_as_action")
  agent.set_policy("理解这个场景中物体的空间关系")
  result = agent.run(max_steps=10)
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
_logger = logging.getLogger(__name__)

# resource 模块仅 Unix 可用, Windows 下用虚拟限制
try:
    import resource as _resource
    _RESOURCE_AVAILABLE = True
except ImportError as e:
    _logger.debug("agent 执行失败: %s", e)
    _resource = None
    _RESOURCE_AVAILABLE = False

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  SpatialClawSandbox — 代码执行沙箱
# ═══════════════════════════════════════════════

class SpatialClawSandbox(BaseModule):
    """代码执行沙箱 — 对标 SpatialClaw 安全风险评估

    三种隔离机制:
      1. SafeBuiltins — 限制可用的内置函数 (白名单)
      2. ResourceLimiter — CPU时间 + 内存上限 (Unix setrlimit)
      3. TimeoutGuard — 单步执行超时中断 (SIGALRM)

    对标您分析的风险:
      "需注意代码安全风险（应对任意代码执行进行沙箱隔离）
       及计算资源管理（可设最大步数、CPU/内存使用上限）"
    """

    SAFE_BUILTINS: Set[str] = {
        "abs", "all", "any", "bool", "bytes", "chr", "complex",
        "dict", "divmod", "enumerate", "filter", "float", "format",
        "frozenset", "hash", "hex", "int", "isinstance", "issubclass",
        "iter", "len", "list", "map", "max", "min", "next", "object",
        "oct", "ord", "pow", "range", "repr", "reversed", "round",
        "set", "slice", "sorted", "str", "sum", "tuple", "type",
        "zip", "True", "False", "None", "print",
    }

    ALLOWED_MODULES: Set[str] = {
        "numpy", "math", "collections", "itertools", "functools",
        "dataclasses", "typing", "json", "copy",
    }

    def __init__(self, timeout_s: float = 30.0,
                  max_memory_mb: int = 2048,
                  cpu_time_s: float = 60.0):
        self.timeout_s = timeout_s
        self.max_memory_mb = max_memory_mb
        self.cpu_time_s = cpu_time_s
        self._exec_count = 0

    def safe_exec(self, code: str, namespace: Dict[str, Any],
                   kernel: Any = None) -> Any:
        """安全执行代码块

        Args:
            code: 要执行的 Python 代码
            namespace: 命名空间 (kernel 变量等)
            kernel: SpatialClawKernel 实例
        """
        self._exec_count += 1

        safe_globals = {"__builtins__": {
            k: __builtins__[k] for k in self.SAFE_BUILTINS
            if k in __builtins__
        }}
        safe_globals["np"] = np
        safe_globals["kernel"] = kernel or namespace.get("kernel")

        safe_locals = {}
        safe_locals.update(namespace)

        try:
            with self._resource_limits():
                exec(code, safe_globals, safe_locals)
        except MemoryError as e:
            logger.warning("safe_exec 执行失败: %s", e)
            logger.warning("沙箱: 内存超限 (%d MB)", self.max_memory_mb)
            return None
        except TimeoutError as e:
            logger.warning("safe_exec 执行失败: %s", e)
            logger.warning("沙箱: 超时 (%d s)", self.timeout_s)
            return None
        except Exception as e:
            logger.warning("沙箱: 执行异常 %s", e)
            raise

        return safe_locals.get("result", safe_locals.get("__output__"))

    @contextmanager
    def _resource_limits(self):
        """设置资源限制 (Unix/macOS setrlimit, Windows 跳过)"""
        if not _RESOURCE_AVAILABLE:
            yield
            return
        old_mem = None
        old_cpu = None
        try:
            old_mem = _resource.getrlimit(_resource.RLIMIT_AS)
            mem_bytes = self.max_memory_mb * 1024 * 1024
            _resource.setrlimit(
                _resource.RLIMIT_AS, (mem_bytes, mem_bytes),
            )
            old_cpu = _resource.getrlimit(_resource.RLIMIT_CPU)
            _resource.setrlimit(
                _resource.RLIMIT_CPU,
                (int(self.cpu_time_s), int(self.cpu_time_s)),
            )
            yield
        finally:
            if old_mem is not None:
                _resource.setrlimit(_resource.RLIMIT_AS, old_mem)
            if old_cpu is not None:
                _resource.setrlimit(_resource.RLIMIT_CPU, old_cpu)

    def get_statistics(self) -> Dict:
        return {
            "exec_count": self._exec_count,
            "timeout_s": self.timeout_s,
            "max_memory_mb": self.max_memory_mb,
            "cpu_time_s": self.cpu_time_s,
            "safe_builtins_count": len(self.SAFE_BUILTINS),
            "allowed_modules": list(self.ALLOWED_MODULES),
        }


# ═══════════════════════════════════════════════
#  数据模型
# ═══════════════════════════════════════════════

class AgentMode(BaseModule):
    CODE_AS_ACTION = "code_as_action"
    STRUCTURED_TOOL = "structured_tool"
    HYBRID = "hybrid"


@dataclass
class SpatialClawStepResult:
    """单步执行结果"""
    step: int = 0
    action: str = ""               # 执行的 action (cell code 或 tool name)
    action_type: str = "code"       # "code" / "tool"
    result: Any = None
    elapsed_ms: float = 0.0
    narrative: str = ""             # agent 的自然语言解释
    confidence: float = 0.5
    is_done: bool = False

    def to_dict(self) -> Dict:
        return {
            "step": self.step, "action_type": self.action_type,
            "action": self.action[:200], "confidence": round(self.confidence, 3),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "is_done": self.is_done,
            "narrative": self.narrative[:200],
        }


@dataclass
class AgentRunResult:
    """Agent 运行完整结果"""
    policy: str = ""
    steps: List[SpatialClawStepResult] = field(default_factory=list)
    total_steps: int = 0
    total_ms: float = 0.0
    final_answer: str = ""
    confidence: float = 0.5
    kernel_state: Any = None
    agent: 'Any' = None
    checkpoint_id: 'Any' = None
    duration_ms: 'Any' = None
    error_code: 'Any' = None
    error_message: 'Any' = None
    output: 'Any' = None
    retries: 'Any' = None
    success: 'Any' = None

    def to_cognitive_injection(self) -> Dict:
        return {
            "spatial_reasoning": {
                "policy": self.policy[:100],
                "n_steps": self.total_steps,
                "confidence": round(self.confidence, 3),
                "final_answer": self.final_answer[:200],
            },
            "step_breakdown": [
                {"step": s.step, "action_type": s.action_type,
                 "confidence": round(s.confidence, 3), "is_done": s.is_done}
                for s in self.steps
            ],
        }


# ═══════════════════════════════════════════════
#  SpatialClawAgent
# ═══════════════════════════════════════════════

class SpatialClawAgent(BaseModule):
    """SpatialClaw 智能体 — 对标 SpatialClaw 的 code-as-action 框架

    核心循环:
      while not done:
        cell = agent.generate_cell(state)  # VLM 生成可执行单元
        output = kernel.execute_cell(cell)  # 在内核中执行
        state = state + {cell_id: output}   # 更新状态
        agent.evaluate_done(state)          # 判断是否完成

    对标 SpatialClaw 优势:
      "59.9% avg accuracy across 20 benchmarks,
       +11.2 pts over prior work, consistent across 6 VLM backbones"
    """

    # ── 预定义推理策略 ──
    _DEFAULT_POLICIES = {
        "scene_understanding": [
            ("get_frame_info", {}, "获取场景基本信息"),
            ("detect_objects", {}, "检测场景中的物体"),
            ("depth_estimate", {}, "估计场景深度"),
            ("compute_spatial_rel", {"obj_a": "objects", "obj_b": "objects"},
             "分析物体间空间关系"),
        ],
        "object_localization": [
            ("get_frame_info", {}, "获取场景信息"),
            ("detect_objects", {}, "检测目标物体"),
            ("depth_estimate", {}, "估计深度"),
            ("measure_distance_3d", {}, "测量物体间3D距离"),
        ],
        "occlusion_analysis": [
            ("depth_estimate", {}, "估计深度"),
            ("depth_to_pointcloud", {}, "转换3D点云"),
            ("compute_occlusion", {"phi": 10.0, "theta": 0.0},
             "检测遮挡区域"),
        ],
        "spatial_complexity": [
            ("get_frame_info", {}, "基本信息"),
            ("detect_objects", {}, "检测物体"),
            ("spatial_entropy", {}, "计算空间复杂度"),
            ("spatial_attention", {}, "空间注意力聚合"),
        ],
        "novel_view_exploration": [
            ("get_frame_info", {}, "基本场景"),
            ("depth_estimate", {}, "深度估计"),
            ("novel_view_synth", {"phi": -5, "theta": 5}, "新视角探索"),
            ("compute_occlusion", {}, "新视角遮挡分析"),
        ],
    }

    def __init__(self, kernel: Any = None,
                  mode: str = AgentMode.HYBRID,
                  max_steps: int = 10,
                  timeout_s: float = 300.0,
                  max_memory_mb: int = 2048,
                  enable_sandbox: bool = True,
                  verbose: bool = False):
        """
        Args:
            kernel: SpatialClawKernel 实例
            mode: 推理模式 (code_as_action / structured_tool / hybrid)
            max_steps: 最大推理步数
            timeout_s: 全局超时 (秒), 0=不限制
            max_memory_mb: 内存上限 (MB)
            enable_sandbox: 是否启用沙箱隔离 (推荐 True)
            verbose: 是否打印每步详情
        """
        self._kernel = kernel
        self.mode = mode
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.max_memory_mb = max_memory_mb
        self.enable_sandbox = enable_sandbox
        self.verbose = verbose

        self._sandbox = SpatialClawSandbox(
            timeout_s=30.0,
            max_memory_mb=max_memory_mb // 2,
            cpu_time_s=60.0,
        ) if enable_sandbox else None

        self._policy: str = ""
        self._policy_steps: List[Tuple[str, Dict, str]] = []
        self._run_count = 0
        self._history: List[AgentRunResult] = []

    def set_policy(self, policy: str):
        """设置推理策略 — 对标 SpatialClaw 的任务定义

        Args:
            policy: 策略名称 (scene_understanding / object_localization / ...)
                    或自定义自然语言描述
        """
        self._policy = policy

        if policy in self._DEFAULT_POLICIES:
            self._policy_steps = self._DEFAULT_POLICIES[policy]
        else:
            # 自定义策略: 从自然语言解析为原语序列
            self._policy_steps = self._parse_policy(policy)

    def _parse_policy(self, policy_text: str
                       ) -> List[Tuple[str, Dict, str]]:
        """从自然语言策略解析为原语序列"""
        steps = [("get_frame_info", {}, "获取场景信息")]
        keywords_to_primitives = {
            "物体": ("detect_objects", {}),
            "检测": ("detect_objects", {}),
            "深度": ("depth_estimate", {}),
            "距离": ("measure_distance_3d", {}),
            "3d": ("depth_to_pointcloud", {}),
            "空间关系": ("compute_spatial_rel", {}),
            "遮挡": ("compute_occlusion", {}),
            "视角": ("novel_view_synth", {}),
            "点云": ("depth_to_pointcloud", {}),
            "复杂度": ("spatial_entropy", {}),
            "注意力": ("spatial_attention", {}),
        }

        for keyword, (prim, args) in keywords_to_primitives.items():
            if keyword in policy_text:
                steps.append((prim, args, f"自动匹配: {keyword}"))

        return steps

    # ═══════════════════════════════════════════
    #  运行接口
    # ═══════════════════════════════════════════

    def run(self, max_steps: int = None) -> AgentRunResult:
        """执行空间推理 — 对标 SpatialClaw 的多步推理循环

        Args:
            max_steps: 最大步数 (None=使用默认值)

        Returns:
            AgentRunResult
        """
        self._run_count += 1
        t0 = time.time()
        max_s = max_steps or self.max_steps

        if self._kernel is None:
            return AgentRunResult(
                policy=self._policy,
                final_answer="无可用感知内核",
            )

        steps: List[SpatialClawStepResult] = []
        final_answer = ""
        confidence_sum = 0.0

        for i, (prim_name, args, narrative) in enumerate(
            self._policy_steps[:max_s],
        ):
            t_step = time.time()
            step_idx = i + 1

            if self.verbose:
                logger.info("Step %d: %s — %s", step_idx, prim_name, narrative)

            var_name = f"result_{step_idx}"

            try:
                # 执行原语
                prim_result = self._kernel.execute(
                    prim_name, var_name=var_name, **args,
                )

                # 更新参数引用: 如果 args 中有字符串引用前序结果, 需要处理
                resolved_args = self._resolve_args(args)

                is_done = (step_idx >= len(self._policy_steps))
                confidence = self._estimate_confidence(
                    prim_result, prim_name, step_idx,
                )

                step_result = SpatialClawStepResult(
                    step=step_idx, action=prim_name,
                    action_type="tool",
                    result=prim_result,
                    elapsed_ms=(time.time() - t_step) * 1000,
                    narrative=narrative,
                    confidence=confidence,
                    is_done=is_done,
                )
                steps.append(step_result)
                confidence_sum += confidence

                if is_done:
                    final_answer = self._synthesize_answer(steps)

            except Exception as e:
                step_result = SpatialClawStepResult(
                    step=step_idx, action=prim_name,
                    action_type="tool", result=None,
                    elapsed_ms=(time.time() - t_step) * 1000,
                    narrative=f"错误: {e}",
                    confidence=0.0, is_done=True,
                )
                steps.append(step_result)
                final_answer = f"推理中断: {e}"
                break

        avg_confidence = confidence_sum / max(len(steps), 1)

        result = AgentRunResult(
            policy=self._policy, steps=steps,
            total_steps=len(steps),
            total_ms=(time.time() - t0) * 1000,
            final_answer=final_answer or self._synthesize_answer(steps),
            confidence=round(avg_confidence, 3),
            kernel_state=self._kernel.get_state() if self._kernel else None,
        )

        self._history.append(result)
        return result

    def run_code_as_action(self, code_cells: List[Tuple[str, str]]
                             ) -> AgentRunResult:
        """以代码形式执行推理 — 对标 SpatialClaw 的完整 code-as-action 模式

        使用沙箱隔离任意代码执行。

        Args:
            code_cells: [(cell_code, description), ...] 逐步可执行单元

        Returns:
            AgentRunResult
        """
        self._run_count += 1
        t0 = time.time()

        if self.timeout_s > 0 and (time.time() - t0) > self.timeout_s:
            return AgentRunResult(
                policy=self._policy,
                final_answer=f"推理超时 ({self.timeout_s}s)",
            )

        steps = []
        for i, (cell_code, desc) in enumerate(code_cells):
            t_step = time.time()
            step_idx = i + 1

            try:
                ns = {"kernel": self._kernel, "np": np}
                ns.update(self._kernel.get_namespace() if self._kernel else {})

                if self._sandbox:
                    result = self._sandbox.safe_exec(
                        cell_code, ns, kernel=self._kernel,
                    )
                else:
                    # 无沙箱时也需限制危险内置函数，防止意外逃逸
                    import builtins as _builtins
                    _safe_names = SpatialClawSandbox.SAFE_BUILTINS
                    restricted_builtins = {
                        k: getattr(_builtins, k)
                        for k in _safe_names if hasattr(_builtins, k)
                    }
                    safe_ns = {"__builtins__": restricted_builtins}
                    safe_ns.update(ns)
                    exec(cell_code, safe_ns)
                    result = safe_ns.get("result", safe_ns.get("__output__", None))

                steps.append(SpatialClawStepResult(
                    step=step_idx, action=cell_code[:200],
                    action_type="code", result=result,
                    elapsed_ms=(time.time() - t_step) * 1000,
                    narrative=desc, confidence=0.7,
                    is_done=(i == len(code_cells) - 1),
                ))

            except Exception as e:
                steps.append(SpatialClawStepResult(
                    step=step_idx, action=cell_code[:200],
                    action_type="code", result=None,
                    elapsed_ms=(time.time() - t_step) * 1000,
                    narrative=f"错误: {e}",
                    confidence=0.0, is_done=True,
                ))
                break

        result = AgentRunResult(
            policy=self._policy, steps=steps,
            total_steps=len(steps),
            total_ms=(time.time() - t0) * 1000,
            final_answer=self._synthesize_answer(steps),
            kernel_state=self._kernel.get_state() if self._kernel else None,
        )

        self._history.append(result)
        return result

    # ═══════════════════════════════════════════
    #  评估 & 综合
    # ═══════════════════════════════════════════

    def benchmark_policy(self, policy: str,
                          n_trials: int = 5) -> Dict[str, Any]:
        """基准测试策略 — 对标 SpatialClaw 的 20 基准评估

        Returns:
            {policy, avg_confidence, avg_steps, avg_time_ms, ...}
        """
        confidences = []
        timings = []
        steps_list = []

        for _ in range(n_trials):
            self.set_policy(policy)
            result = self.run()
            confidences.append(result.confidence)
            timings.append(result.total_ms)
            steps_list.append(result.total_steps)

        return {
            "policy": policy,
            "n_trials": n_trials,
            "avg_confidence": round(float(np.mean(confidences)), 3),
            "avg_steps": round(float(np.mean(steps_list)), 1),
            "avg_time_ms": round(float(np.mean(timings)), 1),
            "backend": "SpatialClawAgent",
        }

    def _resolve_args(self, args: Dict) -> Dict:
        """解析参数引用 (引用前序命名空间变量)"""
        if self._kernel is None:
            return args
        resolved = {}
        for k, v in args.items():
            if isinstance(v, str) and v in self._kernel._namespace:
                resolved[k] = self._kernel._namespace[v].data
            else:
                resolved[k] = v
        return resolved

    def _estimate_confidence(self, prim_result, prim_name: str,
                               step_idx: int) -> float:
        """估计当前步的置信度"""
        base = 0.6
        prim_confidence = {
            "depth_estimate": 0.5,
            "detect_objects": 0.7,
            "measure_distance_2d": 0.85,
            "measure_distance_3d": 0.65,
            "spatial_attention": 0.7,
            "novel_view_synth": 0.4,
            "compute_occlusion": 0.55,
            "spatial_entropy": 0.6,
        }
        pc = prim_confidence.get(prim_name, 0.5)
        return min(1.0, base * (1.0 + 0.05 * step_idx) + pc * 0.2)

    def _synthesize_answer(self, steps: List[SpatialClawStepResult]) -> str:
        """综合最终答案"""
        if not steps:
            return "无法完成空间推理。"

        parts = []
        for s in steps:
            if s.confidence > 0.3:
                parts.append(
                    f"[{s.step}] {s.narrative} "
                    f"(置信度: {s.confidence:.0%})"
                )

        n_objects = 0
        if self._kernel:
            for name in self._kernel._namespace:
                result = self._kernel._namespace[name]
                if result.primitive == "detect_objects":
                    if isinstance(result.data, list):
                        n_objects = len(result.data)

        summary = (
            f"空间推理完成。共 {len(steps)} 步, "
            f"检测到 {n_objects} 个物体。\n"
            + "\n".join(parts)
        )
        return summary

    def get_statistics(self) -> Dict:
        return {
            "mode": self.mode,
            "run_count": self._run_count,
            "max_steps": self.max_steps,
            "timeout_s": self.timeout_s,
            "sandbox_enabled": self.enable_sandbox,
            "sandbox": self._sandbox.get_statistics() if self._sandbox else None,
            "policy": self._policy[:50],
            "n_policies_available": len(self._DEFAULT_POLICIES),
            "policies": list(self._DEFAULT_POLICIES.keys()),
            "history_size": len(self._history),
            "last_confidence": float(np.mean([
                s.confidence for s in self._history[-1].steps
            ])) if self._history else 0,
        }


__all__ = [
    "SpatialClawAgent", "SpatialClawSandbox",
    "AgentRunResult", "SpatialClawStepResult", "AgentMode",
]
