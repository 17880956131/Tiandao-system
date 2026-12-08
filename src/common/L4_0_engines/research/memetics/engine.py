# -*- coding: utf-8 -*-
from __future__ import annotations

from common.L3_0_base import BaseModule
import threading
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.meme_types import Meme, MemeScope
from common.L4_0_engines.research.memetics.variants.pool import MemePool
from common.L4_0_engines.research.memetics.variants.suppression import MemeSuppression
from common.L4_0_engines.research.memetics.variants.drift import MemeDrift
from common.L4_0_engines.research.memetics.variants.propagator import MemePropagator
from common.L4_0_engines.research.memetics.variants.solidifier import MemeSolidifier
from common.L4_0_engines.research.memetics.variants.scheduler import MemeScheduler
from common.L4_0_engines.evolution.engine import (
    MutationCategory, SignalExtractor, AdaptiveMutator, MultiFitnessEvaluator,
)
import logging
_logger = logging.getLogger(__name__)


class MemeEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。MemeEngine是模因引擎，模因池+传播+淘汰+固化，属于研究层模因学模式。注意与ConsciousnessMemeOrchestrator的关系。)"""
    def __init__(self, max_memes: int = 100):
        super().__init__()  # [P494] 补齐 BaseModule 生命周期（_initialized 等），否则订阅管道 start→initialize 崩
        self.pool = MemePool(max_total_memes=max_memes)
        self.suppression = MemeSuppression()
        self.drift = MemeDrift()
        self.propagator = MemePropagator(self.pool, self.suppression, self.drift)
        self.solidifier = MemeSolidifier(self.pool)
        self.scheduler = MemeScheduler(self.propagator, self.pool, self.solidifier)
        self.fitness = MultiFitnessEvaluator()
        self.mutator = AdaptiveMutator()
        self._signal_extractor = SignalExtractor()
        self._lock = threading.Lock()

    def seed(self, seed_memes: List[Meme] = None) -> int:
        if seed_memes is None:
            seed_memes = _create_seed_memes()
        with self._lock:
            for meme in seed_memes:
                self.pool.add(meme)
        return len(seed_memes)

    def cycle(self, module_states: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            signals = self._signal_extractor.extract(module_states)

            fitness = self.fitness.evaluate(module_states)

            for meme in list(self.pool._memes.values())[:10]:
                meme.age_cycles += 1

                signal_keys = set(s.key for s in signals)
                if not set(meme.signals_match) & signal_keys:
                    continue

                env = self.suppression.env_fingerprint("tiandao", meme.scope.value)
                if self.suppression.is_suppressed(meme, env):
                    continue

                score = fitness["total"]
                success = score >= 0.5
                signal_key = ":".join(sorted(signal_keys)) if signal_keys else "default"
                self.suppression.record_outcome(
                    meme, env, success, score, signal_key
                )

            result = self.scheduler.cycle(module_states)

            for niche in list(self.pool._by_niche.keys()):
                self.pool.niche_competition(niche)
            self.pool.cleanup_dormant()

            result["fitness"] = fitness
            result["pool_stats"] = self.pool.stats
            result["signal_count"] = len(signals)

            return result

    def _on_consciousness_state(self, sensor_frame):
        """[P494] 订阅回调：收到 consciousness/state 信号 → 驱动模因↔意识演化。

        原感知订阅配置声明了该回调（perception_subscriptions.yaml）但类未实现
        → 订阅失败 warning（写了≠接上）。真接上：信号数据喂 cycle 做模因演化。
        """
        try:
            data = getattr(sensor_frame, "data", None) or {}
            if isinstance(data, dict):
                self.cycle({"consciousness_state": data})
        except Exception as e:
            _logger.warning("_on_consciousness_state 执行失败: %s", e)

    def _on_cognitive_signals(self, sensor_frame):
        """[P494] 订阅回调：收到 cognitive/signals 信号 → 驱动模因演化（真接上）。"""
        try:
            data = getattr(sensor_frame, "data", None) or {}
            if isinstance(data, dict):
                self.cycle({"cognitive_signals": data})
        except Exception as e:
            _logger.warning("_on_cognitive_signals 执行失败: %s", e)

    def inject(self, meme: Meme, source: str = "external"):
        self.propagator.receive(meme, source)

    def solidify_best(self) -> int:
        count = 0
        for meme in self.pool._memes.values():
            if self.solidifier.verify(meme, meme.best_score):
                if self.solidifier.solidify(meme):
                    count += 1
        return count

    def broadcast_best(self, target_niches: List[str] = None) -> int:
        count = 0
        for meme in self.pool._memes.values():
            if meme.is_solidified:
                count += self.solidifier.broadcast(meme, target_niches)
        return count

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "pool": self.pool.stats,
            "suppression": {"banned": self.suppression.banned_count},
            "propagation": self.propagator.stats,
            "solidifier": self.solidifier.stats,
            "scheduler": self.scheduler.stats,
            "fitness_best": self.fitness.best_score,
            "fitness_trend": round(self.fitness.improvement_trend, 4),
        }


def _create_seed_memes() -> List[Meme]:
    return [
        Meme(
            id="meme_color_repair",
            name="颜色修复模因",
            category=MutationCategory.REPAIR,
            scope=MemeScope.PERCEPTION,
            niche="color_correction",
            signals_match=["painting_error", "high_entropy"],
            strategy_steps=["重新采样画布像素", "颜色聚类分析", "修正域外色值"],
            virulence=0.7, replication_fidelity=0.92,
        ),
        Meme(
            id="meme_stroke_optimize",
            name="笔触优化模因",
            category=MutationCategory.OPTIMIZE,
            scope=MemeScope.WORLD,
            niche="stroke_planning",
            signals_match=["perf_bottleneck", "convergence_stuck"],
            strategy_steps=["分析笔触顺序", "路径最小化", "合并冗余笔触"],
            virulence=0.6, replication_fidelity=0.90,
        ),
        Meme(
            id="meme_cognitive_balance",
            name="认知平衡模因",
            category=MutationCategory.OPTIMIZE,
            scope=MemeScope.COGNITIVE,
            niche="cognitive_tuning",
            signals_match=["high_entropy", "stable_success_plateau"],
            strategy_steps=["诊断四轴状态", "计算梯度", "Fisher矩阵修正"],
            virulence=0.8, replication_fidelity=0.95,
        ),
        Meme(
            id="meme_decompose_innovate",
            name="分解创新模因",
            category=MutationCategory.INNOVATE,
            scope=MemeScope.WORLD,
            niche="decomposition",
            signals_match=["capability_gap", "user_feature_request"],
            strategy_steps=["物体分解为子部件", "构建部件依赖图", "逐部件绘制"],
            virulence=0.5, replication_fidelity=0.85,
        ),
        Meme(
            id="meme_style_explore",
            name="风格探索模因",
            category=MutationCategory.EXPLORE,
            scope=MemeScope.GLOBAL,
            niche="style_exploration",
            signals_match=["idle_window", "evolution_saturation"],
            strategy_steps=["分析当前风格向量", "生成风格变体", "混合应用"],
            virulence=0.4, replication_fidelity=0.80,
        ),
        Meme(
            id="meme_kg_enrich",
            name="知识图谱丰富模因",
            category=MutationCategory.INNOVATE,
            scope=MemeScope.COGNITIVE,
            niche="knowledge_expansion",
            signals_match=["capability_gap", "user_improvement_suggestion"],
            strategy_steps=["查询WorldKG邻域", "发现新关系", "扩展概念图"],
            virulence=0.6, replication_fidelity=0.88,
        ),
        Meme(
            id="meme_safety_harden",
            name="安全加固模因",
            category=MutationCategory.REPAIR,
            scope=MemeScope.SYSTEM,
            niche="safety_enforcement",
            signals_match=["safety_violation", "painting_error"],
            strategy_steps=["审计规则违反", "加固约束", "验证三大公理"],
            virulence=0.9, replication_fidelity=0.98,
            carrying_capacity=3,
        ),
        Meme(
            id="meme_evolution_strategy",
            name="进化策略自适应模因",
            category=MutationCategory.OPTIMIZE,
            scope=MemeScope.SYSTEM,
            niche="strategy_adaptation",
            signals_match=["evolution_saturation", "stable_success_plateau"],
            strategy_steps=["分析当前策略效果", "计算策略切换收益", "执行策略转换"],
            virulence=0.5, replication_fidelity=0.93,
        ),
    ]


_default_meme_engine: Optional[MemeEngine] = None


def get_meme_engine() -> MemeEngine:
    global _default_meme_engine
    if _default_meme_engine is None:
        _default_meme_engine = MemeEngine()
        _default_meme_engine.seed()
    return _default_meme_engine
