# -*- coding: utf-8 -*-
"""
固定时间预算 RSI 实验运行器 — 对标 autoresearch 的 5 分钟实验循环
===============================================================

从 Karpathy autoresearch 吸收的核心算法:

  autoresearch 循环:
    1. 外部 Agent 修改 train.py
    2. 真实 GPU 训练 5 分钟
    3. 读取 val_bpb
    4. 决定 keep/discard
    5. 写入 results.tsv
    6. goto 1 (直到外部 Agent 停止)

  Tiandao 时间预算循环:
    1. ArchitectureEvolver 变异生成 N 个候选架构
    2. SandboxModuleValidator 沙盒验证 (对标准备时间)
    3. 统一标量评分 (对标 val_bpb)
    4. KeepOrDiscardDecider 决策
    5. ExperimentLogger 记录
    6. 如 keep: 保留 → 进入下一代 → 选优 → 导出
    7. 如 discard: 回滚到 best → 变异 → 重试
    8. 时间到 → 导出 best + 报告

关键区别:
  - autoresearch: 外部 Agent → 单文件 → 真实 GPU 训练 → 单一 val_bpb
  - Tiandao: 内部遗传算法 → 架构配置 → 沙盒验证 → 多维统一标量
  两者都遵循 "改→训→评→保留/丢弃" 的核心循环
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from common.L4_0_engines.infra.architecture.evolver import ArchitectureEvolver
from common.L4_0_engines.infra.logging.experiment_logger import ExperimentLogger, ExperimentRecord
from common.L4_0_engines.infra.sandbox.module_registry.validator import SandboxModuleValidator

from common.L1_0_definitions.types.research.rsi_types import (
    TimeBudgetConfig,
    TimeBudgetResult,
)
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger(__name__)


class TimeBudgetedRSIRunner(BaseModule):
    """固定时间预算 RSI 实验运行器

    对标 autoresearch 的核心创新:
      每个实验固定时间预算 → 所有实验直接可比
      时间到就停 → 自动探索速度最大化
      早晨看报告 → 人类审查最佳候选

    Tiandao 增强:
      - 不是单文件修改而是架构配置层级进化
      - 不是外部 Agent 驱动而是内部遗传算法
      - 不是单一 val_bpb 而是多维统一标量
      - 支持持续后台运行 + 双主体审查
    """

    def __init__(self, config: Optional[TimeBudgetConfig] = None):
        self._config = config or TimeBudgetConfig()
        if not os.path.isabs(self._config.export_dir):
            self._config.export_dir = str(PROJECT_ROOT / self._config.export_dir)
        self._logger = ExperimentLogger(
            log_dir=self._config.export_dir
        )
        self._best_config = None
        self._stagnation = 0
        self._best_score = 0.0
        self._progress: List[Dict] = []

    def run(self) -> TimeBudgetResult:
        """对标 autoresearch: 启动时间预算实验循环

        Returns:
            TimeBudgetResult — 早晨看到的实验报告
        """
        budget_s = self._config.budget_minutes * 60.0
        t_start = time.time()
        gen = 0
        kept = 0
        discarded = 0

        logger.info(
            "[TimeBudget RSI] 启动: budget=%.1fmin pop=%d max_gen=%d",
            self._config.budget_minutes,
            self._config.population_per_gen,
            self._config.max_generations,
        )

        # 1. 初始化演化器
        try:
            from common.L3_0_base.config.config_router import get_config_path
            _cfg_path = get_config_path("layer5_engines", required=False)
        except Exception as e:
            logger.warning("run 执行失败: %s", e)
            _cfg_path = None
        evolver = ArchitectureEvolver(
            config_path=_cfg_path or "configs/model/layers/layer5_engines.yaml",
            population_size=self._config.population_per_gen,
            max_generations=self._config.max_generations,
        )
        seed = evolver.initialize()
        orig_modules = evolver._count_modules()

        # 2. 沙盒验证器
        if self._config.sandbox_validate:
            validator = SandboxModuleValidator()
        else:
            validator = None

        while True:
            # 时间预算检查 — 对标 autoresearch 5 分钟固定窗口
            elapsed = time.time() - t_start
            if elapsed >= budget_s:
                logger.info(
                    "[TimeBudget RSI] 时间预算用完: %.1fs / %.1fs",
                    elapsed, budget_s,
                )
                break

            gen += 1

            # 3. 一代演化 — 对标 autoresearch "修改代码 → 训练 → 评估"
            gen_start = time.time()
            try:
                offspring = evolver.evolve_generation(validator=validator)
            except Exception as e:
                logger.warning("[TimeBudget RSI] gen=%d 异常: %s", gen, e)
                continue

            # 4. 选出这代最佳 — 对标 autoresearch "读取 val_bpb"
            best_of_gen = max(offspring, key=lambda x: x.score) if offspring else None
            if best_of_gen is None:
                continue

            g_score = best_of_gen.score
            g_modules = evolver._count_modules(best_of_gen.config)
            gen_time = time.time() - gen_start

            # 5. Keep/Discard 决策 — 对标 autoresearch 核心算法
            decision = self._keep_or_discard(g_score)
            best_of_gen.decision_reason = decision["reason"]

            # 6. 记录实验 — 对标 autoresearch results.tsv
            record = ExperimentRecord(
                generation=gen,
                population_size=self._config.population_per_gen,
                modules_before=orig_modules if gen == 1 else self._best_modules or orig_modules,
                modules_after=g_modules,
                validity_score=best_of_gen.validation_result.get("overall_score", 0.5) if best_of_gen.validation_result else 0.5,
                novelty_score=evolver._w_novelty,
                compactness_score=evolver._w_compactness,
                diversity_score=evolver._w_diversity,
                unified_score=g_score,
                sandbox_pass=best_of_gen.validation_result is not None,
                elapsed_s=gen_time,
                kept=decision["keep"],
                trigger_reason=f"gen={gen} score={g_score:.4f}",
                config_path="",
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            self._logger.log(record)

            # 7. 计算进度 — 对标 autoresearch progress.png
            if decision["keep"]:
                kept += 1
                self._best_score = g_score
                self._best_config = best_of_gen
                self._best_modules = g_modules
                self._stagnation = 0

                # 导出当前最佳
                ts = time.strftime("%Y%m%d_%H%M%S")
                best_path = os.path.join(
                    self._config.export_dir,
                    f"best_gen{gen:04d}_{ts}.yaml",
                )
                try:
                    evolver.export_best(best_path)
                    record.config_path = best_path
                except Exception as e:
                    logger.warning("run 执行失败: %s", e)

                logger.info(
                    "[TimeBudget RSI] gen=%d KEEP score=%.4f modules=%d time=%.1fs (rem=%.0fs)",
                    gen, g_score, g_modules, gen_time, budget_s - elapsed,
                )
            else:
                discarded += 1
                self._stagnation += 1
                logger.info(
                    "[TimeBudget RSI] gen=%d DISCARD score=%.4f < best=%.4f (rem=%.0fs)",
                    gen, g_score, self._best_score, budget_s - elapsed,
                )

            # 进度追踪
            self._progress.append({
                "generation": gen,
                "elapsed_s": round(elapsed, 1),
                "score": round(g_score, 4),
                "best_score": round(self._best_score, 4),
                "modules": g_modules,
                "decision": "KEEP" if decision["keep"] else "DISCARD",
            })

            # 停滞检测 → 提前结束
            if self._stagnation >= self._config.early_stop_stagnation:
                logger.info(
                    "[TimeBudget RSI] 连续 %d 代无改进，提前结束",
                    self._stagnation,
                )
                break

        # 最终报告
        total_elapsed = time.time() - t_start
        result = TimeBudgetResult(
            budget_minutes=self._config.budget_minutes,
            experiments_completed=gen,
            best_unified_score=self._best_score,
            best_modules_before=orig_modules,
            best_modules_after=self._best_modules or orig_modules,
            kept_count=kept,
            discarded_count=discarded,
            elapsed_s=total_elapsed,
            progress_over_time=self._progress,
        )

        if self._best_config:
            # 最终最佳导出
            try:
                ts = time.strftime("%Y%m%d_%H%M%S")
                final_path = os.path.join(
                    self._config.export_dir,
                    f"best_final_budget{self._config.budget_minutes:.0f}min_{ts}.yaml",
                )
                evolver.export_best(final_path)
                result.best_config_path = final_path
            except Exception as e:
                logger.warning("[TimeBudget RSI] 最终导出失败: %s", e)

        logger.info(
            "[TimeBudget RSI] ✅ 完成: %d代 %dKEEP/%dDISCARD best=%.4f %d→%d模块 %.0fs",
            gen, kept, discarded,
            self._best_score, orig_modules, self._best_modules or orig_modules,
            total_elapsed,
        )

        return result

    def _keep_or_discard(self, score: float) -> Dict[str, Any]:
        """对标 autoresearch 核心决策: 新生成了 val_bpb，比 best 好吗？

        autoresearch 逻辑:
          if val_bpb_now < best_val_bpb:  # 更低的 bpb = 更好
              keep new model
          else:
              restore previous checkpoint

        Tiandao 逻辑 (统一标量越大越好):
          if score > best * threshold:
              keep
          else:
              discard
        """
        if self._best_score <= 0.0:
            # 第一代无条件保留
            return {"keep": True, "reason": "first_generation"}

        improvement = score - self._best_score

        if improvement > 0.0:
            return {"keep": True, "reason": f"+{improvement:.4f}"}
        elif improvement > -0.01:
            # 允许微小退步 (< 1%) 以防止过度震荡
            return {"keep": True, "reason": f"within_threshold={improvement:.4f}"}
        else:
            return {"keep": False, "reason": f"{improvement:.4f} < -0.01"}

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "config": {
                "budget_min": self._config.budget_minutes,
                "pop_per_gen": self._config.population_per_gen,
            },
            "logger": self._logger.get_statistics(),
        }


__all__ = ["TimeBudgetedRSIRunner", "TimeBudgetConfig", "TimeBudgetResult"]
