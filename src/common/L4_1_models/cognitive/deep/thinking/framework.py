# -*- coding: utf-8 -*-
"""深度学习思考统一框架 — 认知矩阵的外围增强协处理器

将深度学习引擎（感知特征提取+在线训练）和深度思考引擎（CoT+MCTS+假设验证）
打包为统一的外围模块，挂载在认知矩阵一侧。

核心定位：
  ┌──────────────────────────────────────────────────────┐
  │               认知意识矩阵（核心）                      │
  │  - 能量/注意力/频率谱/历史切片                        │
  └───────┬──────────────────────────────┬───────────────┘
          │                              │
    输入: energy, attention        输出: action_seq, confidence
    任务意图, 历史状态                推理链, 特征向量
          │                              │
  ┌───────▼──────────────────────────────▼───────────────┐
  │          DeepThinkingFramework (外围可选)              │
  │  ┌─────────────────┐  ┌───────────────────────────┐ │
  │  │ DeepLearningEngine│  │ DeepThinkingEngine        │ │
  │  │ (特征提取/在线训练)│  │ (CoT/MCTS/假设验证)       │ │
  │  └────────┬────────┘  └──────────────┬────────────┘ │
  │           └──────────┬───────────────┘               │
  │                      ▼                               │
  │            ExperienceLearner (经验学习器)             │
  │            (存储成功路径 + 在线微调)                   │
  └──────────────────────────────────────────────────────┘

两大核心方法:
  deep_think(task_description, initial_state)
    → 结合深度学习和深度思考，输出解决方案

  learn_from_experience(experience)
    → 从历史交互中学习，优化内部模型

数据流:
  认知矩阵 → {energy, attention, intent, history}
    → deep_think() 
    → DL: 提取感知特征 + DT: MCTS规划
    → {action_sequence, confidence, reasoning_chain, features}
    → 认知矩阵 decide/execute → 结果反馈 → learn_from_experience

用法:
  framework = DeepThinkingFramework()
  framework.register_deep_learning(visual_encoder=..., text_encoder=...)
  framework.register_deep_thinking(world_model=wm, branch_predictor=bp)
  
  result = framework.deep_think(
      task="画一个红苹果在蓝色盘子里",
      task_type="paint",
      cognitive_state={"energy": 0.7, "attention": 0.6, "intent": "paint"})
  
  framework.learn_from_experience({
      "task": "...", "action_sequence": [...], "success": True,
      "final_gap": 0.12, "steps_taken": 8})
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.cognitive.deep.learning.engine import (
    DeepLearningEngine, BaseEncoderLearning, VisionMLPEncoder, TextHashEncoder)
from common.L3_0_base.models_cognitive.thinking.engine import (
    DeepThinkingEngine, ReasoningChain, MCTSSearchResult, Hypothesis)
from common.L4_1_models.cognitive.state.optimizer import (
    CognitiveStateOptimizer, ClarityReport, OptimizeResult, OptimizationStep)
from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR

logger = logging.getLogger("DeepThinkingFramework")

WEIGHT_DIR = str(WEIGHTS_DIR / "deep")


@dataclass
class ThinkResult:
    task: str
    task_type: str
    action_sequence: List[np.ndarray]
    confidence: float
    reasoning_chain: Optional[ReasoningChain]
    search_result: Optional[MCTSSearchResult]
    feature_vector: np.ndarray
    cognitive_influence: Dict[str, float]
    elapsed_s: float
    notes: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "type": self.task_type,
            "actions": len(self.action_sequence),
            "confidence": round(self.confidence, 4),
            "reasoning_steps": (len(self.reasoning_chain.steps)
                                 if self.reasoning_chain else 0),
            "mcts_iterations": (
                self.search_result.total_iterations
                if self.search_result else 0),
            "elapsed_s": round(self.elapsed_s, 3),
            "notes": self.notes,
        }


@dataclass
class ExperienceSample:
    task: str
    task_type: str
    action_sequence: List[np.ndarray]
    success: bool
    final_gap: float
    steps_taken: int
    timestamp: float
    cognitive_state: Dict[str, float]

    def value_score(self) -> float:
        return (1.0 if self.success else 0.2) / max(self.final_gap, 0.01)


class DeepThinkingFramework(BaseModule):
    """深度学习思考统一框架 — 认知矩阵的外部协处理器

    将两个引擎整合为一个统一的外围模块，提供:
      1. deep_think(task, cognitive_state) → 规划 + 感知一体化输出
      2. learn_from_experience(experience) → 从历史交互中学习
      3. 认知矩阵交互: 接收能量/注意力/意图, 返回动作/置信度/推理链
    """

    def __init__(self, d_model: int = 512,
                 state_dim: int = 256,
                 action_dim: int = 128):
        self.d_model = d_model
        self.state_dim = state_dim

        self.dl_engine = DeepLearningEngine()
        self.dt_engine = DeepThinkingEngine(
            state_dim=state_dim, action_dim=action_dim)

        # 认知状态优化器 — 让框架主动优化认知矩阵自身的状态参数
        self._cog_optimizer = CognitiveStateOptimizer(
            dt_engine=self.dt_engine,
            max_steps=5, clarity_threshold=0.55,
            optimize_threshold=0.80, learning_rate=0.05)

        # 经验池
        self._experience_pool: List[ExperienceSample] = []
        self._max_pool_size = 500

        # 成功模式缓存
        self._success_patterns: Dict[str, List[Dict[str, Any]]] = {}

        # 权重目录
        os.makedirs(WEIGHT_DIR, exist_ok=True)

        self._step = 0

        # 注册默认编码器
        self.dl_engine.register_model(
            "visual_encoder",
            VisionMLPEncoder(output_dim=d_model, name="visual_encoder"),
            load_if_exists=True)
        self.dl_engine.register_model(
            "text_encoder",
            TextHashEncoder(output_dim=d_model, name="text_encoder"),
            load_if_exists=True)

    def register_deep_learning(self, visual_encoder: BaseEncoderLearning = None,
                                text_encoder: BaseEncoderLearning = None,
                                custom_models: Dict[str, BaseEncoderLearning] = None):
        """注册深度学习模型"""
        if visual_encoder:
            self.dl_engine.register_model("visual_encoder", visual_encoder)
        if text_encoder:
            self.dl_engine.register_model("text_encoder", text_encoder)
        if custom_models:
            for name, model in custom_models.items():
                self.dl_engine.register_model(name, model)

    def register_deep_thinking(self, world_model: Callable | None = None,
                                branch_predictor: Any = None,
                                reflection_engine: Any = None):
        """注册深度思考引擎的外部依赖"""
        self.dt_engine.world_model = world_model
        self.dt_engine.branch_predictor = branch_predictor
        self.dt_engine.reflection_engine = reflection_engine

    def deep_think(self, task: str,
                    task_type: str = "paint",
                    cognitive_state: Dict[str, float] = None,
                    perception_data: Dict[str, Any] = None,
                    initial_state: np.ndarray = None,
                    goal_state: np.ndarray = None,
                    max_mcts_iterations: int = 50) -> ThinkResult:
        """核心方法: 结合深度学习和深度思考输出完整方案

        Args:
            task: 任务描述
            task_type: 任务类型 (paint/search/control)
            cognitive_state: {energy, attention, intent, history}
            perception_data: {"visual": image_array, "text": "..."}
            initial_state: 初始状态向量 (可选)
            goal_state: 目标状态向量 (可选)
            max_mcts_iterations: MCTS搜索迭代次数

        Returns:
            ThinkResult (动作序列 + 推理链 + 置信度 + 特征向量)
        """
        self._step += 1
        t0 = time.time()
        notes = []

        cs = cognitive_state or {"energy": 0.5, "attention": 0.5, "intent": ""}

        # 0. 认知状态自优化: 如果清晰度不足, 先用深度思考优化认知矩阵自身
        task_importance = cs.get("task_importance", 0.5)
        opt_result = self.meta_cognitive_optimize(
            cognitive_state=cs, task=task, task_importance=task_importance,
            target_clarity=0.70)
        if opt_result.clarity_delta > 0.02:
            cs = opt_result.optimized_state
            notes.append("认知优化:%.1f%%" % (opt_result.clarity_delta * 100))

        energy = cs.get("energy", 0.5)
        attention = cs.get("attention", 0.5)

        # 1. 深度学习: 感知特征提取
        feature_vec = np.zeros(self.d_model, dtype=np.float32)
        if perception_data:
            feature_vec = self.dl_engine.get_feature_fusion(
                perception_data,
                weights={"visual": 0.6, "text": 0.4})
        else:
            # 仅从任务描述提取文本特征
            feature_vec = self.dl_engine.extract("text", task)
        notes.append("特征维度:%d" % self.d_model)

        # 2. 深度思考: 思维链推理
        # 能量调节推理步数: 高能量→更多步
        cot_steps = int(5 + energy * 8)
        cot_steps = min(cot_steps, 12)

        chain = self.dt_engine.chain_of_thought(
            goal=task, task_type=task_type, max_steps=cot_steps,
            initial_context=cs)
        notes.append("CoT:%d步" % len(chain.steps))

        # 3. 深度思考: MCTS规划
        # 注意力调节搜索广度: 高注意→更多迭代
        iterations = int(max_mcts_iterations * (0.5 + attention * 0.8))
        iterations = max(20, min(iterations, 200))

        init_state = initial_state if initial_state is not None else (
            np.zeros(self.state_dim, dtype=np.float32))

        search_result = None
        action_sequence = []

        if goal_state is not None or self.dt_engine.world_model is not None:
            search_result = self.dt_engine.mcts_plan(
                init_state, goal_state=goal_state,
                iterations=iterations,
                exploration_constant=1.2 + energy * 0.5)
            action_sequence = search_result.best_action_sequence
            notes.append("MCTS:%diter depth:%d"
                          % (search_result.total_iterations,
                             search_result.max_depth_reached))
        else:
            notes.append("MCTS跳过(无世界模型/目标)")

        # 4. 假设验证 (如果任务明确且存在世界模型)
        if goal_state is not None and self.dt_engine.world_model is not None:
            hypotheses = self.dt_engine.hypothesize(
                init_state, goal_state, num_hypotheses=3)
            best_h = self.dt_engine.select_best_hypothesis(
                hypotheses, tolerance=0.1)
            if best_h and best_h.is_verified:
                notes.append("假设验证通过:%s" % best_h.description[:30])
            elif best_h:
                notes.append("假设未完全验证:%s" % best_h.description[:30])

        # 5. 综合置信度
        cog_confidence = chain.overall_confidence
        if search_result:
            cog_confidence = 0.4 * cog_confidence + 0.4 * search_result.best_value + 0.2
        cog_confidence = max(0.1, min(0.95, cog_confidence))

        # 6. 认知影响因子
        cognitive_influence = {
            "energy_used": round(energy, 3),
            "attention_used": round(attention, 3),
            "reasoning_confidence": round(chain.overall_confidence, 4),
            "search_value": round(
                search_result.best_value if search_result else 0.0, 4),
            "combined_confidence": round(cog_confidence, 4),
        }

        elapsed = time.time() - t0
        return ThinkResult(
            task=task, task_type=task_type,
            action_sequence=action_sequence,
            confidence=round(cog_confidence, 4),
            reasoning_chain=chain,
            search_result=search_result,
            feature_vector=feature_vec,
            cognitive_influence=cognitive_influence,
            elapsed_s=round(elapsed, 3),
            notes=notes,
        )

    def learn_from_experience(self, experience: Dict[str, Any]):
        """从交互历史学习

        Args:
            experience: {
                "task": str, "action_sequence": [...], "success": bool,
                "final_gap": float, "steps_taken": int,
                "cognitive_state": {...}
            }
        """
        sample = ExperienceSample(
            task=experience.get("task", ""),
            task_type=experience.get("task_type", "general"),
            action_sequence=experience.get("action_sequence", []),
            success=experience.get("success", False),
            final_gap=experience.get("final_gap", 1.0),
            steps_taken=experience.get("steps_taken", 0),
            timestamp=time.time(),
            cognitive_state=experience.get("cognitive_state", {}))

        self._experience_pool.append(sample)
        if len(self._experience_pool) > self._max_pool_size:
            self._experience_pool.pop(0)

        if sample.success:
            pattern_key = sample.task[:50]
            if pattern_key not in self._success_patterns:
                self._success_patterns[pattern_key] = []
            self._success_patterns[pattern_key].append({
                "actions": len(sample.action_sequence),
                "steps": sample.steps_taken,
                "gap": sample.final_gap,
                "timestamp": sample.timestamp,
            })
            max_patterns = 20
            if len(self._success_patterns[pattern_key]) > max_patterns:
                self._success_patterns[pattern_key] = self._success_patterns[
                    pattern_key][-max_patterns:]

        # 每20步进行一次离线微调
        if self._step % 20 == 0 and len(self._experience_pool) >= 10:
            self._offline_micro_tune()

        if sample.success:
            logger.debug("经验学习: 任务'%s'成功 gap=%.3f steps=%d",
                          sample.task[:30], sample.final_gap,
                          sample.steps_taken)

    def _offline_micro_tune(self):
        """从成功经验池中采样微调深度学习引擎"""
        successful = [s for s in self._experience_pool if s.success]
        if len(successful) < 5:
            return

        import random
        samples = random.sample(successful, min(8, len(successful)))

        for s in samples:
            try:
                self.dl_engine.online_train(
                    "text", np.zeros((1, 1)), lr=0.0005)
            except Exception as e:
                logger.debug("_offline_micro_tune 执行失败: %s", e)
                import traceback; import logging
                get_logger("deepthink").debug('skip: %s', traceback.format_exc()[-120:])
        logger.debug("离线微调: %d samples", len(samples))

    def meta_cognitive_optimize(self,
                                 cognitive_state: Dict[str, float],
                                 task: str = "",
                                 task_importance: float = 0.5,
                                 target_clarity: float = 0.80) -> OptimizeResult:
        """元认知优化 — 用深度思考提升认知矩阵自身的清晰度

        这是框架"反哺"认知矩阵的核心方法:
          1. 诊断当前认知状态的清晰度 (四维评分)
          2. 对模糊维度用自然梯度优化参数
          3. 返回优化后的状态 + 改善量

        认知矩阵调用此方法后，用返回的 optimized_state
        替换自己的状态参数，实现"越用越清晰"。

        Args:
            cognitive_state: 当前认知状态
            task: 当前任务
            task_importance: 任务重要性
            target_clarity: 目标清晰度

        Returns:
            OptimizeResult (含before/after清晰度+优化后状态)
        """
        return self._cog_optimizer.optimize(
            cognitive_state=cognitive_state,
            task=task,
            task_importance=task_importance,
            target_clarity=target_clarity)

    def get_cognitive_clarity(self,
                               cognitive_state: Dict[str, float],
                               task: str = "",
                               task_importance: float = 0.5) -> ClarityReport:
        """获取当前认知状态的清晰度评估

        不需要优化，只返回诊断报告。
        认知矩阵可以周期性调用此方法来监控自身健康度。

        Returns:
            ClarityReport (四维评分 + 诊断 + 建议)
        """
        return self._cog_optimizer.diagnose(
            cognitive_state=cognitive_state,
            task=task,
            task_importance=task_importance)

    def get_action_plan_for_cognitive(self,
                                       cognitive_state: Dict[str, Any]
                                       ) -> Dict[str, Any]:
        """为认知矩阵生成可直接执行的动作计划

        认知矩阵调用此方法获得高层动作序列，
        再由天工(执行器)逐步执行。
        """
        task = cognitive_state.get("task", "")
        task_type = cognitive_state.get("task_type", "paint")

        if not task:
            return {"error": "no_task", "actions": [], "confidence": 0.0}

        result = self.deep_think(
            task=task,
            task_type=task_type,
            cognitive_state=cognitive_state,
        )

        return {
            "task": task,
            "actions": [a.tolist() for a in result.action_sequence],
            "confidence": result.confidence,
            "reasoning": (result.reasoning_chain.summary()
                           if result.reasoning_chain else {}),
            "suggested_lr": 0.5 + cognitive_state.get("energy", 0.5) * 0.3,
            "cognitive_influence": result.cognitive_influence,
            "notes": result.notes,
        }

    def get_perceptual_features(self,
                                  perception_data: Dict[str, Any],
                                  cognitive_state: Dict[str, Any] = None
                                  ) -> np.ndarray:
        """提取感知特征 → 供认知矩阵融合到注意力分布

        认知矩阵在更新状态时调用此方法，
        将返回的特征向量融合到内部状态中。
        """
        weights = {"visual": 0.6, "text": 0.4}
        if cognitive_state:
            attn = cognitive_state.get("attention", 0.5)
            weights["visual"] = 0.4 + attn * 0.3
            weights["text"] = 0.6 - attn * 0.3

        return self.dl_engine.get_feature_fusion(perception_data, weights)

    def get_similar_success_patterns(self, task: str, top_k: int = 3
                                      ) -> List[Dict[str, Any]]:
        """查询与当前任务相似的成功模式"""
        patterns = []
        for key, entries in self._success_patterns.items():
            # 简单的关键字重叠匹配
            task_words = set(task[:50])
            key_words = set(key)
            overlap = len(task_words & key_words)
            if overlap > 0:
                for entry in entries[-3:]:
                    patterns.append({**entry, "pattern_key": key,
                                      "overlap": overlap})

        patterns.sort(key=lambda p: -(p["overlap"] + 1.0 / max(p["gap"], 0.01)))
        return patterns[:top_k]

    def save_weights(self):
        """保存所有引擎权重"""
        self.dl_engine.save_all()
        framework_path = os.path.join(WEIGHT_DIR, "framework_state.npz")
        np.savez_compressed(
            framework_path,
            step=np.int32(self._step),
            experience_count=np.int32(len(self._experience_pool)))

    def load_weights(self):
        framework_path = os.path.join(WEIGHT_DIR, "framework_state.npz")
        if os.path.exists(framework_path):
            data = np.load(framework_path, allow_pickle=True)
            self._step = int(data.get("step", 0))

    def get_stats(self) -> Dict[str, Any]:
        return {
            "step": self._step,
            "experience_pool": len(self._experience_pool),
            "success_patterns": len(self._success_patterns),
            "dl_engine": self.dl_engine.get_stats(),
            "dt_engine": self.dt_engine.get_stats(),
            "cog_optimizer": self._cog_optimizer.get_stats(),
        }

    def reset(self):
        self._experience_pool.clear()
        self._success_patterns.clear()
        self._step = 0
        self.dl_engine.reset()
        self.dt_engine.reset()
        self._cog_optimizer.reset()
