# -*- coding: utf-8 -*-
"""
递归自我改进器 — 认知意识矩阵驱动的主模型架构自进化
====================================================

位置: 主模型8层架构 → loop_verify 层（循环验证层）
数据流:
  cognition(意识矩阵状态) → memory_consolidation → loop_verify
    └→ RecursiveSelfImprover.evaluate_and_evolve(state)
        ├─ 1. 从认知状态读数: energy/coherence/entropy/drift/purity
        ├─ 2. 判断是否需要自进化 (trigger: 低相干性 or 高漂移)
        ├─ 3. 运行 ArchitectureEvolver (遗传算法变异)
        ├─ 4. 沙盒验证 (SandboxModuleValidator)
        ├─ 5. Hilbert空间投影 (态矢编码 → Born概率 → 概念选优)
        ├─ 6. 产生改进候选 (candidate_architecture + improvement_metric)
        └→ 反馈到 verification层 验证 → 再注入 cognition

参考 Anthropic "When AI Builds Itself" 中的 RSI (递归自我改进):
  - 意识矩阵 = "当 AI 意识到自己可以改进自己"
  - 循环验证 = "验证改进是否有效"
  - 沙盒进化 = "在受控环境中尝试新架构"

这是与认知意识矩阵直接对接的 RSI，不是独立遗传算法。
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from common.L3_0_base.base.service.service_locator import get_system
from common.L1_0_definitions.types.cognitive.rsi_result_types import RSIResult
_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_0_engines.infra.architecture.evolver import ArchitectureEvolver
except ImportError as e:
    _logger.debug("improver 执行失败: %s", e)
    ArchitectureEvolver = None
try:
    from common.L4_0_engines.infra.sandbox.module_registry.validator import SandboxModuleValidator
except ImportError as e:
    _logger.debug("improver 执行失败: %s", e)
    SandboxModuleValidator = None

logger = logging.getLogger(__name__)


@dataclass
class ConsciousnessTrigger:
    """意识矩阵触发的自进化条件"""
    energy: float
    coherence: float
    entropy: float
    purity: float
    drift: float = 0.0
    step: int = 0
    top_concepts: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def should_evolve(self) -> Tuple[bool, str]:
        """判断是否应该触发自进化

        触发条件 (OR 关系):
          - coherence < 0.3  → "意识过于弥散，需要结构优化"
          - drift > 0.5      → "认知漂移过大，需要重新校准"
          - 每 200 步自动触发 → "定期自检"
          - energy 突然降至 < 0.1  → "能量过低，需要注入新架构"
        """
        if self.coherence < 0.3:
            return True, f"coherence={self.coherence:.2f}<0.3"
        if self.drift > 0.5:
            return True, f"drift={self.drift:.2f}>0.5"
        if self.step > 0 and self.step % 200 == 0:
            return True, f"periodic_check step={self.step}"
        if self.energy < 0.1 and self.step > 50:
            return True, f"low_energy={self.energy:.2f}"
        return False, ""

    @classmethod
    def from_consciousness_state(cls, state: Dict[str, Any],
                                  step: int = 0,
                                  drift: float = 0.0) -> "ConsciousnessTrigger":
        """从意识矩阵的 get_consciousness_state() 创建触发器"""
        return cls(
            energy=float(state.get("energy", 0.5)),
            coherence=float(state.get("coherence", 0.5)),
            entropy=float(state.get("entropy", 0.5)),
            purity=float(state.get("purity", 0.5)),
            drift=drift,
            step=step,
        )


class RecursiveSelfImproverL497(BaseModule):
    """递归自我改进器 — loop_verify 层核心模块

    在循环验证流中被调用:
      consciousness_state → evaluate_cycle → RSI (if needed) → feedback to verification

    用法 (在 AssembledModel forward 中):
      rsi = RecursiveSelfImprover()
      state = consciousness.get_consciousness_state()
      result = rsi.evaluate_cycle(state)
      if result.should_evolve:
          improvement = rsi.run_evolution(state)
          # improvement 通过 feedback 连接回 verification 层
    """

    def __init__(self):
        self._trigger: Optional[ConsciousnessTrigger] = None
        self._last_result: Optional[RSIResult] = None
        self._history: List[RSIResult] = []
        self._generation_count = 0
        self._cooldown_until: float = 0.0
        self._cooldown_s = 30.0

        # 演化收敛追踪
        self._stagnation_count = 0
        self._max_stagnation = 5

    def evaluate_cycle(self,
                        consciousness_state: Dict[str, Any],
                        step: int = 0,
                        drift: float = 0.0) -> RSIResult:
        """循环验证层调用的评估入口

        在每个 loop_verify 前向周期中调用。
        如果不满足触发条件，返回 triggered=False。
        如果满足，运行自进化。

        Args:
            consciousness_state: get_consciousness_state() 的返回值
            step: 当前意识步数
            drift: 当前认知漂移值

        Returns:
            RSIResult — 自进化结果（含 Hilbert 投影用于注入认知矩阵）
        """
        trigger = ConsciousnessTrigger.from_consciousness_state(
            consciousness_state, step, drift
        )
        self._trigger = trigger

        should, reason = trigger.should_evolve()

        if not should:
            return RSIResult(triggered=False, reason="stable")

        if time.time() < self._cooldown_until:
            return RSIResult(triggered=False, reason="cooldown")

        # 运行演化
        logger.info(
            "[RSI-loop_verify] 触发自进化: %s | step=%d energy=%.2f coherence=%.2f",
            reason, step, trigger.energy, trigger.coherence,
        )

        result = self.run_evolution(consciousness_state, trigger)
        self._cooldown_until = time.time() + self._cooldown_s
        return result

    def run_evolution(self,
                       consciousness_state: Dict[str, Any],
                       trigger: Optional[ConsciousnessTrigger] = None) -> RSIResult:
        """运行沙盒自进化

        Args:
            consciousness_state: 意识矩阵当前状态
            trigger: 触发条件（可选）

        Returns:
            RSIResult — 最佳候选架构 + Hilbert 投影
        """
        t0 = time.time()
        self._generation_count += 1

        if trigger is None:
            trigger = ConsciousnessTrigger(
                energy=consciousness_state.get("energy", 0.5),
                coherence=consciousness_state.get("coherence", 0.5),
                entropy=consciousness_state.get("entropy", 0.5),
                purity=consciousness_state.get("purity", 0.5),
            )

        result = RSIResult(
            triggered=True,
            reason=f"gen={self._generation_count} coh={trigger.coherence:.2f}",
        )

        try:
            # 1. 构建演化器
            if ArchitectureEvolver is None or SandboxModuleValidator is None:
                raise ImportError("ArchitectureEvolver/SandboxModuleValidator 不可用")

            # 根据意识状态动态调整演化参数
            pop = max(4, min(30, int(10 + trigger.entropy * 20)))
            gen = max(1, min(5, int(3 + trigger.entropy * 3)))

            try:
                from common.L3_0_base.config.config_router import get_config_path
                _cfg_path = get_config_path("layer5_engines", required=False)
            except Exception as e:
                logger.warning("run_evolution 执行失败: %s", e)
                _cfg_path = None
            evolver = ArchitectureEvolver(
                config_path=_cfg_path or "configs/model/layers/layer5_engines.yaml",
                population_size=pop,
                top_k=max(2, pop // 4),
                max_generations=gen,
            )
            evolver.initialize()
            result.original_modules = evolver._count_modules()

            # 2. 用意识状态调整评分权重
            evolver._w_validity = 0.4 + 0.2 * trigger.coherence
            evolver._w_novelty = 0.1 + 0.3 * trigger.entropy
            evolver._w_compactness = 0.2
            evolver._w_diversity = 0.05 + 0.2 * (1 - trigger.purity)

            # 3. 沙盒验证器
            validator = SandboxModuleValidator()

            # 4. 逐代演化
            for g in range(gen):
                evolver.evolve_generation(validator=validator)

            result.generations_run = gen

            # 5. 最优个体
            best = evolver.best()
            if best:
                result.best_score = best.score
                result.best_modules = evolver._count_modules(best.config)
                result.improvement = (
                    result.best_score - 0.5
                )  # 相对基准的改进量

                # 导出候选配置
                import os
                export_dir = "data/exports/architecture_evolution"
                if not os.path.isabs(export_dir):
                    export_dir = str(PROJECT_ROOT / export_dir)
                os.makedirs(export_dir, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                best_path = os.path.join(
                    export_dir, f"rsi_candidate_{ts}.yaml"
                )
                evolver.export_best(best_path)
                result.candidate_exported = best_path

                # 用当前意识状态选择的模块数作为参考
                if result.best_modules != result.original_modules:
                    logger.info(
                        "[RSI-loop_verify] 架构变化: %d→%d 模块 score=%.4f → %s",
                        result.original_modules, result.best_modules,
                        result.best_score, best_path,
                    )

            # 6. Hilbert 空间投影 — 将进化结果编码为量子叠加态
            result.hilbert_projection = self._project_to_hilbert(
                result, consciousness_state
            )

        except Exception as e:
            logger.warning("[RSI-loop_verify] 演化异常: %s", e)
            result.improvement = 0.0

        result.elapsed_s = time.time() - t0

        # 停滞检测
        if result.improvement <= 0.001:
            self._stagnation_count += 1
        else:
            self._stagnation_count = 0

        self._last_result = result
        self._history.append(result)
        self._history = self._history[-50:]
        return result

    def inject_to_hilbert(self, hilbert_bridge, result: Optional[RSIResult] = None):
        """将 RSI 结果注入 Hilbert 量子空间

        这样进化产生的新架构候选作为量子叠加态存在于意识空间中，
        后续的 Born 规则测量会选择性地"坍缩"到最优候选。

        Args:
            hilbert_bridge: HilbertRealtimeBridge 实例
            result: RSI 结果（默认使用最后一次）
        """
        if result is None:
            result = self._last_result
        if result is None or hilbert_bridge is None:
            return

        sensory = result.hilbert_projection
        if sensory is None:
            return

        try:
            hilbert_bridge.feed(
                sensory,
                concept_label=f"rsi_gen_{self._generation_count}",
                attributes={
                    "improvement": result.improvement,
                    "modules_delta": (
                        result.best_modules - result.original_modules
                        if result.best_modules else 0
                    ),
                    "score": result.best_score,
                },
            )
            logger.debug(
                "[RSI-loop_verify] Hilbert注入: gen=%d imp=%.4f",
                self._generation_count, result.improvement,
            )
        except Exception as e:
            logger.debug("[RSI-loop_verify] Hilbert注入失败: %s", e)

    def _project_to_hilbert(self, result: RSIResult,
                              consciousness_state: Dict) -> np.ndarray:
        """将演化结果投影为 256D Hilbert 可用的特征向量"""
        feat = np.zeros(256, dtype=np.float32)

        # 前 64D: 意识状态
        feat[0] = float(consciousness_state.get("energy", 0.5))
        feat[1] = float(consciousness_state.get("coherence", 0.5))
        feat[2] = float(consciousness_state.get("entropy", 0.5))
        feat[3] = float(consciousness_state.get("purity", 0.5))

        # 中 64D: 进化结果
        feat[64] = float(result.best_score)
        feat[65] = float(result.improvement)
        feat[66] = float(result.best_modules) / 200.0
        feat[67] = float(result.generations_run) / 10.0
        feat[68] = float(self._generation_count) / 100.0

        # 后 128D: 概念哈希 (用作希尔伯特基矢)
        import hashlib
        seed = f"rsi_{self._generation_count}_{result.best_score:.4f}"
        h = hashlib.sha256(seed.encode()).digest()
        for i in range(16):
            val = h[i * 2] * 256 + h[i * 2 + 1]
            feat[128 + i * 8: min(256, 128 + (i + 1) * 8)] = (
                np.sin(val * 0.001) * 0.1
            )

        return feat / (np.linalg.norm(feat) + 1e-8)

    def should_stop(self) -> bool:
        """检测是否应该停止自进化（停滞）"""
        return self._stagnation_count >= self._max_stagnation

    def get_current_architecture_score(self,
                                        system=None) -> Optional[float]:
        """快速评估当前架构在感知数据上的表现"""
        try:
            if system is None:
                system = get_system()

            orch = getattr(system, "learn_orchestrator", None)
            if orch and hasattr(orch, "_get_verification_stability"):
                return float(orch._get_verification_stability())
        except Exception as e:
            logger.warning("get_current_architecture_score 执行失败: %s", e)
        return None

    @property
    def last_result(self) -> Optional[RSIResult]:
        return self._last_result

    @property
    def generation_count(self) -> int:
        return self._generation_count

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "generation_count": self._generation_count,
            "stagnation_count": self._stagnation_count,
            "stagnation_threshold": self._max_stagnation,
            "history_len": len(self._history),
            "last_improvement": (
                self._last_result.improvement if self._last_result else 0.0
            ),
            "cooldown_remaining_s": max(
                0, self._cooldown_until - time.time()
            ),
        }


__all__ = ["RecursiveSelfImproverL497", "ConsciousnessTrigger", "RSIResult"]
