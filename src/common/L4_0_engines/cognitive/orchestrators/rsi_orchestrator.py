# -*- coding: utf-8 -*-
"""
RSI 自进化编排器 — 沙盒 + 架构配置 + 模块 = 组合演化
========================================================

这是"递归自我改进 (RSI, Recursive Self-Improvement)"的完整实现。

核心流程:
  ┌──────────────────────────────────────────────────────┐
  │                    RSI 自进化循环                      │
  │                                                      │
  │  1. 读取当前 layer5_engines.yaml                 │
  │  2. ArchitectureEvolver 生成 N 个变异体                │
  │  3. SandboxModuleValidator 沙盒验证每个变异体           │
  │     → importlib 导入 → 实例化 → 检查能否运行            │
  │  4. 评分 (有效性 + 新颖度 + 紧凑度 + 多样性)            │
  │  5. 选优 → 导出候选配置                                │
  │  6. (可选) ModelArchitectureBuilder 构建最佳模型         │
  │  7. (可选) 对比新旧模型在感知数据上的表现                │
  │  8. 如新模型更好 → 替换旧配置 + 权重迁移                 │
  │                                                      │
  │  goto 1 (迭代 max_generations 次)                     │
  └──────────────────────────────────────────────────────┘

用法:
  rsi = RSIOrchestrator()
  report = rsi.run(    # 一键自进化
      pop_size=20,
      generations=5,
      validate_in_sandbox=True,
      build_best=True,
  )
  print(f"最佳架构: score={report.best_score}, 模块数={report.best_modules}")
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import yaml

from common.L4_0_engines.infra.architecture.evolver import ArchitectureEvolver, Individual
from common.L4_0_engines.infra.sandbox.module_registry.validator import SandboxModuleValidator
from common.L4_1_models.cognitive.recursive.self.improver import (
    RecursiveSelfImproverL497 as RecursiveSelfImprover, ConsciousnessTrigger, RSIResult,
)
from common.L3_0_base.base.service.service_locator import get_system

from ._types import RSIReport

logger = logging.getLogger(__name__)


def _resolve_config_path(name: str, fallback: str) -> str:
    try:
        import os
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


class RSIOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。RSIOrchestrator是RSI自进化编排器，沙盒+配置+模块组合演化，单例模式，驱动架构进化的核心编排器。)
    RSI 自进化编排器 — 沙盒+配置+模块=组合演化

    单例模式，全系统共享一个自进化实例。
    """

    _instance: Optional["RSIOrchestrator"] = None
    _lock = None

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = _resolve_config_path(
                "layer5_engines", "configs/model/layers/layer5_engines.yaml")
        self._config_path = config_path
        self._evolver: Optional[ArchitectureEvolver] = None
        self._validator: Optional[SandboxModuleValidator] = None
        self._last_report: Optional[RSIReport] = None
        self._run_count = 0

    @classmethod
    def get_instance(cls) -> "RSIOrchestrator":
        if cls._lock is None:
            import threading
            cls._lock = threading.Lock()
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def run(self, population_size: int = 20, generations: int = 5,
            validate_in_sandbox: bool = True,
            build_best: bool = False,
            export_dir: str = "data/exports/architecture_evolution/") -> RSIReport:
        """执行完整的 RSI 自进化

        Args:
            population_size: 每代个体数
            generations: 进化代数
            validate_in_sandbox: 是否在沙盒中验证每个变异体
            build_best: 是否用 ModelArchitectureBuilder 构建最优模型
            export_dir: 导出目录

        Returns:
            RSIReport 完整报告
        """
        self._run_count += 1
        t_start = time.time()

        if not os.path.isabs(export_dir):
            export_dir = str(PROJECT_ROOT / export_dir)
        os.makedirs(export_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        report = RSIReport(
            timestamp=timestamp,
            config_path=self._config_path,
            populations_size=population_size,
            generations=generations,
            total_sandbox_checks=0,
        )

        # 1. 初始化演化器
        self._evolver = ArchitectureEvolver(
            config_path=self._config_path,
            population_size=population_size,
            max_generations=generations,
        )
        seed = self._evolver.initialize()
        report.original_modules = self._evolver._count_modules()
        logger.info("[RSI] 种子架构: %d 模块", report.original_modules)

        # 2. 初始化沙盒验证器
        if validate_in_sandbox:
            self._validator = SandboxModuleValidator()
            # 预热验证种子
            seed.validation_result = self._validator.test_full_architecture(seed.config)
            seed.score = self._evolver._score(seed)

        # 3. 迭代演化
        gen_data = []
        for gen in range(generations):
            gen_start = time.time()
            offspring = self._evolver.evolve_generation(
                validator=self._validator if validate_in_sandbox else None
            )
            gen_time = time.time() - gen_start

            best_of_gen = max(offspring, key=lambda x: x.score) if offspring else seed

            gen_entry = {
                "generation": gen + 1,
                "offspring": len(offspring),
                "best_score": round(best_of_gen.score, 4),
                "avg_score": round(
                    sum(o.score for o in offspring) / max(len(offspring), 1), 4
                ),
                "time_s": round(gen_time, 2),
                "best_modules": self._evolver._count_modules(best_of_gen.config),
            }
            gen_data.append(gen_entry)

            logger.info(
                "[RSI] gen=%d/%d best_score=%.4f avg=%.4f time=%.1fs",
                gen + 1, generations,
                gen_entry["best_score"], gen_entry["avg_score"], gen_time,
            )

        report.generational_data = gen_data

        # 4. 最终最优
        best = self._evolver.best()
        if best:
            report.best_score = best.score
            report.best_modules = self._evolver._count_modules(best.config)

            # 导出最优配置
            best_path = os.path.join(export_dir, f"best_architecture_{timestamp}.yaml")
            self._evolver.export_best(best_path)
            report.best_config_path = best_path

            # 可选: 构建最佳模型
            if build_best:
                self._build_and_compare(best, export_dir, timestamp)

        # 5. 统计
        if self._validator:
            report.total_sandbox_checks = self._validator.get_statistics().get(
                "test_count", 0
            )

        report.total_elapsed_s = time.time() - t_start
        report.save(os.path.join(export_dir, f"rsi_report_{timestamp}.json"))

        self._last_report = report
        logger.info(
            "[RSI] 完成: %d代 %d个体 → best_score=%.4f (%d→%d 模块) %.1fs",
            generations, population_size * generations,
            report.best_score,
            report.original_modules, report.best_modules,
            report.total_elapsed_s,
        )

        return report

    def _build_and_compare(self, best: Individual,
                           export_dir: str, timestamp: str):
        """尝试构建最优模型并与原模型对比"""
        try:
            from common.L4_0_engines.modeling.model.architecture_builder import ModelArchitectureBuilder

            # 1. 临时保存配置
            tmp_path = os.path.join(export_dir, f"_tmp_best_{timestamp}.yaml")
            self._evolver.export_best(tmp_path)

            # 2. 构建
            builder = ModelArchitectureBuilder(tmp_path)
            model = builder.build()

            # 3. 对比
            results = {
                "layers": {
                    lid: len(instances)
                    for lid, instances in model.layers.items()
                },
                "total_modules": sum(len(v) for v in model.layers.values()),
                "fusion_dim": model.fusion_dim,
                "buildable": True,
            }

            compare_path = os.path.join(export_dir, f"build_result_{timestamp}.json")
            with open(compare_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            logger.info("[RSI] 模型构建成功: %d 层 %d 模块",
                        len(results["layers"]), results["total_modules"])

        except Exception as e:
            logger.warning("[RSI] 模型构建失败: %s", e)

    def quick_validate(self, config_path: str) -> Dict[str, Any]:
        """快速验证一个架构配置的有效性（不演化）"""
        validator = SandboxModuleValidator()
        config = _load_yaml(config_path)
        return validator.test_full_architecture(config)

    # ═══════════════════════════════════════════════════
    #  认知意识矩阵对接 — loop_verify 层核心闭环
    # ═══════════════════════════════════════════════════

    def run_consciousness_cycle(self,
                                 system=None,
                                 max_iterations: int = 3) -> List[RSIResult]:
        """与认知意识矩阵对接的 RSI 循环

        这是 RSI 在 loop_verify 层中的核心入口。每个周期：
          1. 从认知意识矩阵读取当前状态
          2. RecursiveSelfImprover 判断触发条件
          3. 沙盒进化生成架构候选
          4. Hilbert 空间投影（量子叠加态编码）
          5. 反馈到验证层 → 注入认知矩阵
        """
        improver = RecursiveSelfImproverL497()
        results: List[RSIResult] = []

        for i in range(max_iterations):
            cstate = self._read_consciousness_state(system)
            if cstate is None:
                logger.debug("[RSI-cycle] 无法读取意识状态")
                break

            drift = self._read_cognitive_drift(system)
            step = int(cstate.get("current_step", 0))
            result = improver.evaluate_cycle(cstate, step=step, drift=drift)

            if not result.triggered:
                self._inject_to_hilbert_if_available(system, result)
                results.append(result)
                break

            self._inject_to_hilbert_if_available(system, result)
            self._feedback_to_verification(system, result)
            results.append(result)

            if improver.should_stop():
                logger.info("[RSI-cycle] 停滞检测，停止自进化")
                break

        self._run_count += 1
        return results

    def run_connected_loop(self, interval_s: float = 30.0,
                            system=None) -> "threading.Thread":
        """后台持续 RSI 循环 — 与认知意识矩阵持续联动"""
        import threading

        def _loop():
            improver = RecursiveSelfImproverL497()
            while True:
                try:
                    cstate = self._read_consciousness_state(system)
                    if cstate:
                        drift = self._read_cognitive_drift(system)
                        step = int(cstate.get("current_step", 0))
                        result = improver.evaluate_cycle(cstate, step=step, drift=drift)
                        if result.triggered:
                            self._inject_to_hilbert_if_available(system, result)
                            self._feedback_to_verification(system, result)
                except Exception as e:
                    logger.debug("[RSI-loop] %s", e)
                time.sleep(interval_s)

        t = threading.Thread(target=_loop, daemon=True, name="rsi-connected-loop")
        t.start()
        return t

    def _read_consciousness_state(self, system=None) -> Optional[Dict[str, Any]]:
        try:
            if system is None:
                system = get_system()
            orch = getattr(system, "learn_orchestrator", None)
            if orch is None:
                return None
            consciousness = getattr(orch, "_consciousness", None)
            if consciousness is None:
                return None
            if hasattr(consciousness, "get_consciousness_state"):
                return consciousness.get_consciousness_state()
        except Exception as e:
            logger.debug("[RSI-read] %s", e)
        return None

    def _read_cognitive_drift(self, system=None) -> float:
        try:
            if system is None:
                system = get_system()
            orch = getattr(system, "learn_orchestrator", None)
            if orch is None:
                return 0.0
            stability = getattr(orch, "_get_verification_stability", None)
            if callable(stability):
                return 1.0 - float(stability())
            if hasattr(orch, "_drift_history") and orch._drift_history:
                return float(orch._drift_history[-1])
        except Exception as e:
            logger.warning("_read_cognitive_drift 执行失败: %s", e)
        return 0.0

    def _inject_to_hilbert_if_available(self, system, result):
        if result is None:
            return
        try:
            if system is None:
                system = get_system()
            orch = getattr(system, "learn_orchestrator", None)
            if orch is None:
                return
            hilbert_bridge = getattr(orch, "_hilbert_bridge", None)
            if hilbert_bridge is None:
                return
            improver = RecursiveSelfImproverL497()
            improver._generation_count = self._run_count
            improver.inject_to_hilbert(hilbert_bridge, result)
        except Exception as e:
            logger.debug("[RSI-hilbert] %s", e)

    def _feedback_to_verification(self, system, result):
        """RSI 结果反馈到验证层

        对应 layer5_engines.yaml:
          feedback: from: loop_verify → to: verification
        """
        if result is None or result.improvement <= 0.001:
            return
        try:
            if system is None:
                system = get_system()
            orch = getattr(system, "learn_orchestrator", None)
            if orch is None:
                return
            consciousness = getattr(orch, "_consciousness", None)
            if consciousness is None:
                return
            feature = np.zeros(256, dtype=np.float32)
            feature[0] = float(result.improvement)
            feature[1] = float(result.best_score)
            consciousness.update(
                feature,
                attention=None,
                residual=True,
                residual_weight=0.1 * max(0, float(result.improvement)),
            )
        except Exception as e:
            logger.debug("[RSI-feedback] %s", e)

    def get_last_report(self) -> Optional[RSIReport]:
        return self._last_report

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "run_count": self._run_count,
            "config_path": self._config_path,
            "evolver": self._evolver.get_statistics() if self._evolver else {},
            "validator": self._validator.get_statistics() if self._validator else {},
            "last_report": self._last_report.to_dict() if self._last_report else {},
        }


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


__all__ = ["RSIOrchestrator", "RSIReport"]
