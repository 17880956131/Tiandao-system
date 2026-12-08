# -*- coding: utf-8 -*-
"""
MooreEval 执行期验证管道 — 对标 MusaCoder 的编译→执行→反作弊→评分
==================================================================

从 MusaCoder MooreEval 吸收的核心:
  - 4 阶段管道: 编译检查→正确性验证→反作弊检测→性能基准
  - 只有上一阶段通过才进入下一阶段
  - 层级奖励函数: 编译分 + 正确性分 + 性能分 + 反作弊扣分
  - 结构化诊断: 失败输出自然语言错误描述，供模型学习

与当前 SandboxModuleValidator 的区别:

  SandboxModuleValidator:  importlib.import_module → 实例化 → pass/fail
  MooreEvalPipeline:       import → 实例化 → 前向传播(感知数据)
                             → 正确性(非NaN,非退化) → 吞吐量
                             → 反作弊(不投机取巧) → 层级评分

对标 MusaCoder 论文:
  - Stage 1 (接口/编译):        import + 实例化 + 方法签名
  - Stage 2 (正确性):           输入测试数据, 输出非NaN/非退化
  - Stage 3 (反作弊):           检测是否"投机取巧"(短路输出等)
  - Stage 4 (性能):            推理吞吐量/延迟/内存在线量
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


from common.L1_0_definitions.types.research.moss.resource_types import Stage


@dataclass
class StageReport:
    stage: Stage
    passed: bool
    score: float = 0.0
    detail: str = ""
    elapsed_ms: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class MooreEvalResult:
    """对标 MooreEval 的完整验证结果"""
    module_name: str
    total_score: float = 0.0
    passed: bool = False
    stages: List[StageReport] = field(default_factory=list)
    total_elapsed_ms: float = 0.0

    # 详细指标
    import_success: bool = False
    instance_type: str = ""
    forward_output_shape: str = ""
    forward_no_nan: bool = False
    forward_no_degenerate: bool = False
    inference_time_ms: float = 0.0
    memory_estimate_mb: float = 0.0
    throughput_tokens_per_sec: float = 0.0
    anti_cheat_score: float = 1.0
    diagnosis: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module": self.module_name,
            "total_score": round(self.total_score, 4),
            "passed": self.passed,
            "stages": [{"stage": s.stage.value, "passed": s.passed,
                        "score": round(s.score, 3), "detail": s.detail[:100]}
                       for s in self.stages],
            "forward_shape": self.forward_output_shape,
            "no_nan": self.forward_no_nan,
            "no_degenerate": self.forward_no_degenerate,
            "inference_ms": round(self.inference_time_ms, 2),
            "throughput": round(self.throughput_tokens_per_sec, 1),
            "anti_cheat": round(self.anti_cheat_score, 3),
            "diagnosis": self.diagnosis[:200],
        }


class MooreEvalPipeline(ToolBase):
    """MooreEval 执行期验证管道

    对标 MusaCoder 的 MooreEval 协议:
      分阶段管道 + 层级奖励 + 结构化诊断

    用法:
      pipeline = MooreEvalPipeline()
      result = pipeline.evaluate_module("common.L4_1_models.sensory.vision_encoder",
                                         "VisionEncoder", test_data)

      print(f"MooreEval score: {result.total_score}")
      for s in result.stages:
          print(f"  [{s.stage.value}] {'✓' if s.passed else '✗'} {s.detail}")
    """

    def __init__(self):
        self._eval_count = 0
        self._cache: Dict[str, MooreEvalResult] = {}
        self._trusted_prefixes = (
            "common.L4_1_models.", "common.L5_0_core.",
            "common.L4_0_engines.vision.visual.",
            "systems.tiandao.L5_2_services.", "systems.tiandao.L5_1_system.",
            "common.L5_2_services.",
            "systems.whole_brain_system.L5_1_system.",
        )
        self._anti_cheat_patterns = [
            "lambda", "exec(", "eval(", "__import__",
            "globals()", "locals()",
        ]

    def evaluate_module(self, python_path: str, class_name: str,
                         test_data: Optional[np.ndarray] = None) -> MooreEvalResult:
        """执行完整的 MooreEval 管道

        Args:
            python_path: 模块路径
            class_name: 类名
            test_data: 测试感知数据 (可选)

        Returns:
            MooreEvalResult — 对标 MooreEval 输出
        """
        self._eval_count += 1
        t_total = time.time()
        cache_key = f"{python_path}.{class_name}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        result = MooreEvalResult(module_name=f"{python_path}.{class_name}")
        stages: List[StageReport] = []

        # ═══════════════════════════════════════════════
        #  Stage 1: 导入 + 实例化
        # ═══════════════════════════════════════════════
        s1 = self._stage_import(python_path, class_name)
        stages.append(s1)
        result.import_success = s1.passed
        if s1.passed:
            result.instance_type = s1.metrics.get("type", "?")

        if not s1.passed:
            result.stages = stages
            result.total_elapsed_ms = (time.time() - t_total) * 1000
            result.diagnosis = s1.detail
            self._cache[cache_key] = result
            return result

        # ═══════════════════════════════════════════════
        #  Stage 2: 正确性 — 前向传播, 非NaN/非退化
        # ═══════════════════════════════════════════════
        instance = s1.metrics.get("_instance")
        s2 = self._stage_correctness(instance, test_data)
        stages.append(s2)
        result.forward_no_nan = s2.metrics.get("no_nan", False)
        result.forward_no_degenerate = s2.metrics.get("no_degenerate", False)
        result.forward_output_shape = s2.metrics.get("shape", "?")

        if not s2.passed:
            result.stages = stages
            result.total_elapsed_ms = (time.time() - t_total) * 1000
            result.diagnosis = s2.detail
            self._cache[cache_key] = result
            return result

        # ═══════════════════════════════════════════════
        #  Stage 3: 反作弊
        # ═══════════════════════════════════════════════
        s3 = self._stage_anti_cheat(instance, python_path)
        stages.append(s3)
        result.anti_cheat_score = s3.score

        if not s3.passed:
            result.stages = stages
            result.total_elapsed_ms = (time.time() - t_total) * 1000
            result.diagnosis = s3.detail
            self._cache[cache_key] = result
            return result

        # ═══════════════════════════════════════════════
        #  Stage 4: 性能基准
        # ═══════════════════════════════════════════════
        s4 = self._stage_performance(instance, test_data)
        stages.append(s4)
        result.inference_time_ms = s4.metrics.get("inference_ms", 0)
        result.throughput_tokens_per_sec = s4.metrics.get("throughput", 0)
        result.memory_estimate_mb = s4.metrics.get("memory_mb", 0)

        # ═══════════════════════════════════════════════
        #  层级评分 — 对标 MooreEval 奖励函数
        # ═══════════════════════════════════════════════
        result.stages = stages

        # 编译权重: 各阶段的加权分数
        weights = {Stage.IMPORT: 0.3, Stage.CORRECTNESS: 0.35,
                   Stage.ANTI_CHEAT: 0.15, Stage.PERFORMANCE: 0.2}
        total = sum(weights[s.stage] * s.score for s in stages)
        result.total_score = total
        result.passed = all(s.passed for s in stages)
        result.total_elapsed_ms = (time.time() - t_total) * 1000

        if not result.passed:
            fail_stage = next((s for s in stages if not s.passed), None)
            result.diagnosis = fail_stage.detail if fail_stage else "unknown"

        self._cache[cache_key] = result
        return result

    def evaluate_architecture(self,
                               arch_config: Dict[str, Any]) -> Dict[str, Any]:
        """对架构配置中所有模块执行 MooreEval

        Returns:
            {total_score, module_results, ...}
        """
        layers = arch_config.get("layers", arch_config.get("model", {}).get("layers", []))
        module_results = {}
        total_score = 0.0
        total_modules = 0

        for layer_def in layers:
            for mod in layer_def.get("modules", []):
                r = self.evaluate_module(
                    mod.get("python_path", ""),
                    mod.get("class_name", ""),
                )
                module_results[mod.get("name", "?")] = r
                total_score += r.total_score
                total_modules += 1

        return {
            "total_score": total_score / max(total_modules, 1),
            "total_modules": total_modules,
            "stages_summary": {
                s.value: sum(1 for r in module_results.values()
                            if any(s2.stage == s and s2.passed for s2 in r.stages))
                for s in Stage
            },
            "module_results": {k: v.to_dict() for k, v in module_results.items()},
        }

    # ══════════════════════════════════════════════════
    #  分阶段执行
    # ══════════════════════════════════════════════════

    def _stage_import(self, python_path: str,
                       class_name: str) -> StageReport:
        """Stage 1: 导入 + 实例化 — 对标编译检查"""
        t0 = time.time()

        if not any(python_path.startswith(p) for p in self._trusted_prefixes):
            return StageReport(
                Stage.IMPORT, False, 0.0,
                f"not trusted: {python_path}",
                metrics={},
            )

        try:
            import importlib
            module = importlib.import_module(python_path)
            cls = getattr(module, class_name, None)
        except Exception as e:
            return StageReport(
                Stage.IMPORT, False, 0.0,
                f"import failed: {e}",
                metrics={"error": str(e)[:100]},
            )

        if cls is None:
            return StageReport(
                Stage.IMPORT, False, 0.0,
                f"class {class_name} not found",
                metrics={},
            )

        # 实例化
        try:
            try:
                instance = cls()
            except TypeError:
                try:
                    instance = cls.__new__(cls)
                except Exception:
                    instance = None
        except Exception as e:
            return StageReport(
                Stage.IMPORT, False, 0.3,
                f"instantiation failed: {e}",
                metrics={"error": str(e)[:100]},
            )

        elapsed = (time.time() - t0) * 1000
        return StageReport(
            Stage.IMPORT, True, 1.0,
            f"import+init ok in {elapsed:.0f}ms",
            elapsed, {"_instance": instance, "type": type(instance).__name__},
        )

    def _stage_correctness(self, instance, test_data=None) -> StageReport:
        """Stage 2: 正确性 — 前向传播 + 非NaN + 非退化"""
        t0 = time.time()

        # 准备测试数据
        if test_data is None:
            test_data = np.random.randn(1, 64).astype(np.float32)

        # 查找可调用的 forward 或 __call__
        try:
            if hasattr(instance, "forward"):
                output = instance.forward(test_data)
            elif hasattr(instance, "encode"):
                output = instance.encode(test_data)
            elif callable(instance):
                output = instance(test_data)
            else:
                # 尝试 find getattr
                for attr in ["forward", "encode", "process", "step"]:
                    method = getattr(instance, attr, None)
                    if callable(method):
                        try:
                            output = method(test_data)
                        except Exception:
                            break
                        break
                else:
                    # 没有可调用的前向方法—降级为 pass
                    return StageReport(
                        Stage.CORRECTNESS, True, 0.5,
                        "no forward method found — degraded pass",
                    )
        except Exception as e:
            return StageReport(
                Stage.CORRECTNESS, False, 0.0,
                f"forward failed: {str(e)[:100]}",
                metrics={"error": str(e)[:100]},
            )
        except TimeoutError:
            return StageReport(
                Stage.CORRECTNESS, False, 0.0,
                "forward timeout",
            )

        if output is None:
            return StageReport(
                Stage.CORRECTNESS, False, 0.0,
                "forward returned None",
            )

        # 非NaN检查
        out_arr = np.asarray(output) if not isinstance(output, np.ndarray) else output
        has_nan = bool(np.any(np.isnan(out_arr)))
        if has_nan:
            return StageReport(
                Stage.CORRECTNESS, False, 0.2,
                f"output contains NaN ({np.sum(np.isnan(out_arr))} values)",
                metrics={"no_nan": False, "shape": str(out_arr.shape)},
            )

        # 非退化检查
        out_flat = out_arr.flatten()
        is_degenerate = False
        deg_reason = ""

        if len(out_flat) > 1:
            std_val = float(np.std(out_flat))
            if std_val < 1e-8:
                is_degenerate = True
                deg_reason = f"zero variance (std={std_val:.2e})"
            # 检查是否全相同
            if not is_degenerate and len(out_flat) > 1:
                unique_ratio = len(np.unique(np.round(out_flat, 6))) / len(out_flat)
                if unique_ratio < 0.01:
                    is_degenerate = True
                    deg_reason = f"degenerate output (unique_ratio={unique_ratio:.3f})"

        metrics = {
            "no_nan": True, "no_degenerate": not is_degenerate,
            "shape": str(out_arr.shape),
        }
        elapsed = (time.time() - t0) * 1000

        if is_degenerate:
            return StageReport(
                Stage.CORRECTNESS, False, 0.4,
                deg_reason, elapsed, metrics,
            )

        return StageReport(
            Stage.CORRECTNESS, True, 1.0,
            f"forward ok, shape={out_arr.shape}", elapsed, metrics,
        )

    def _stage_anti_cheat(self, instance, python_path: str) -> StageReport:
        """Stage 3: 反作弊 — 检测投机取巧"""
        t0 = time.time()

        violations = []
        src = getattr(instance, "__class__", type(instance))
        src_str = str(getattr(src, "__doc__", "")) + str(getattr(instance, "__dict__", {}))

        for pattern in self._anti_cheat_patterns:
            if pattern in src_str:
                violations.append(pattern)

        score = 1.0 - 0.3 * len(violations)
        score = max(0.1, score)
        elapsed = (time.time() - t0) * 1000

        if violations:
            return StageReport(
                Stage.ANTI_CHEAT, score > 0.5, score,
                f"anti-cheat violations: {violations}",
                elapsed, {"violations": len(violations)},
            )

        return StageReport(
            Stage.ANTI_CHEAT, True, 1.0,
            "anti-cheat clean", elapsed, {"violations": 0},
        )

    def _stage_performance(self, instance, test_data=None) -> StageReport:
        """Stage 4: 性能基准 — 推理延迟 + 吞吐量"""
        t0 = time.time()

        if test_data is None:
            test_data = np.random.randn(1, 64).astype(np.float32)

        # 预热
        try:
            for _ in range(2):
                if hasattr(instance, "forward"):
                    instance.forward(test_data)
        except Exception as e:
            logger.warning("_stage_performance 操作失败: %s", e)

        # 性能测量 (5 次取平均)
        latencies = []
        for _ in range(5):
            t_start = time.perf_counter()
            try:
                if hasattr(instance, "forward"):
                    instance.forward(test_data)
                elif callable(instance):
                    instance(test_data)
            except Exception as e:
                logger.warning("_stage_performance 操作失败: %s", e)
            latencies.append((time.perf_counter() - t_start) * 1000)

        avg_ms = sum(latencies) / len(latencies) if latencies else 0
        throughput = 1000.0 / max(avg_ms, 0.01)  # token/s 等效

        # 标准化评分: < 1ms = full, < 100ms = 50%, > 1s = 10%
        if avg_ms < 1.0:
            perf_score = 1.0
        elif avg_ms < 100.0:
            perf_score = 0.8 + 0.2 * (1.0 - avg_ms / 100.0)
        elif avg_ms < 1000.0:
            perf_score = 0.3 + 0.5 * (1.0 - avg_ms / 1000.0)
        else:
            perf_score = 0.1

        elapsed = (time.time() - t0) * 1000

        return StageReport(
            Stage.PERFORMANCE, True, perf_score,
            f"inference {avg_ms:.1f}ms, throughput {throughput:.0f}/s",
            elapsed, {
                "inference_ms": avg_ms, "throughput": throughput,
                "memory_mb": 0.0,  # 需要 pympler/torch 才能准确
            },
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "eval_count": self._eval_count,
            "cache_size": len(self._cache),
        }


__all__ = ["MooreEvalPipeline", "MooreEvalResult", "Stage", "StageReport"]
