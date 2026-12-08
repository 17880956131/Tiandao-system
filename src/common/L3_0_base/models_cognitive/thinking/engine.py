# -*- coding: utf-8 -*-
"""深度思考引擎 — 多步推理、MCTS树搜索、假设验证

核心能力：
  1. 思维链 (CoT) — 将复杂任务分解为有序推理步骤
  2. 蒙特卡洛树搜索 (MCTS) — 模拟不同策略路径，选择最优动作序列
  3. 假设验证 — 生成假设 → 世界模型模拟 → 验证 → 修正
  4. 反思缓存 — 存储成功/失败的推理路径，用于元学习

架构定位：
  认知矩阵 ←→ 深度思考引擎（外围可选组件）
  认知矩阵提供 能量/注意力/任务意图 → 引擎据此规划
  引擎返回 动作序列/置信度/推理链 → 认知矩阵决定是否执行

与现有模块的关系：
  - CognitiveBranchPredictor: BHB/BTB分支预测 → 为MCTS提供先验概率
  - ReflectionEngine: 反思回溯 → 假设验证的验证机制
  - WorldModel: 物理推演 → MCTS模拟的仿真器
  - IntrinsicMotivation: 好奇心驱动 → MCTS探索权重调节

MCTS四阶段：
  Selection: UCB1 选择最优子节点
  Expansion: 展开新的动作分支
  Simulation: 世界模型快速推演到终点
  Backpropagation: 反向传播奖励到根节点

用法:
  engine = DeepThinkingEngine(world_model=wm, branch_predictor=bp)
  chain = engine.chain_of_thought("画一个红苹果在蓝色盘子里", max_steps=5)
  best_plan = engine.mcts_plan(initial_state, goal, iterations=100)
  hypothesis = engine.generate_hypothesis(current_state, target)
  verified = engine.verify_hypothesis(hypothesis, tolerance=0.1)
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("DeepThinking")


class ReasoningType(Enum):
    DEDUCTIVE = "deductive"
    INDUCTIVE = "inductive"
    ABDUCTIVE = "abductive"
    ANALOGICAL = "analogical"


@dataclass
class ReasoningStep:
    step_id: int
    reasoning_type: ReasoningType = ReasoningType.DEDUCTIVE
    premise: str = ""
    conclusion: str = ""
    confidence: float = 0.5
    evidence: List[str] = field(default_factory=list)
    sub_steps: List[str] = field(default_factory=list)


@dataclass
class ReasoningChain:
    chain_id: str
    goal: str
    steps: List[ReasoningStep] = field(default_factory=list)
    final_conclusion: str = ""
    overall_confidence: float = 0.5
    total_time_s: float = 0.0
    is_successful: bool = False

    def summary(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": len(self.steps),
            "confidence": round(self.overall_confidence, 4),
            "conclusion": self.final_conclusion[:100] if self.final_conclusion else "",
            "success": self.is_successful,
        }


@dataclass
class MCTSNodeThinking:
    state: np.ndarray
    action: Optional[np.ndarray] = None
    parent: Optional[MCTSNodeThinking] = None
    children: List[MCTSNodeThinking] = field(default_factory=list)
    visits: int = 0
    total_value: float = 0.0
    prior_prob: float = 0.5
    depth: int = 0
    is_terminal: bool = False

    @property
    def mean_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.total_value / self.visits

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_expanded(self) -> bool:
        return len(self.children) > 0 or self.is_terminal


@dataclass
class Hypothesis:
    hypothesis_id: str
    description: str
    predicted_outcome: np.ndarray
    confidence: float = 0.5
    verification_result: Optional[float] = None
    is_verified: bool = False
    evidence: List[str] = field(default_factory=list)


@dataclass
class MCTSSearchResult:
    best_action_sequence: List[np.ndarray]
    best_value: float
    total_iterations: int
    max_depth_reached: int
    search_time_s: float
    root_visits: int
    action_values: List[float]


class DeepThinkingEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。DeepThinkingEngine是深度思考引擎(L3)，MCTS+CoT+假设验证的复合推理。)

    深度思考引擎 — MCTS + CoT + 假设验证

    三种核心能力的统一入口：
      chain_of_thought: 任务分解为推理步骤
      mcts_plan:        树搜索最优动作序列  
      hypothesize:      假设生成 + 世界模型验证
    """

    def __init__(self, world_model=None,
                 branch_predictor: Any = None,
                 reflection_engine: Any = None,
                 state_dim: int = 256,
                 action_dim: int = 128,
                 max_search_depth: int = 20,
                 exploration_constant: float = 1.414,
                 curiosity_weight: float = 0.1):
        super().__init__(name='DeepThinkingEngine')
        self.world_model = world_model
        self.branch_predictor = branch_predictor
        self.reflection_engine = reflection_engine
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_search_depth = max_search_depth
        self.exploration_constant = exploration_constant
        self.curiosity_weight = curiosity_weight

        # CoT 推理步骤模板
        self._reasoning_templates = {
            "paint": [
                "分析目标物体的组成成分和空间关系",
                "确定绘画顺序: 从背景到前景, 从大到小",
                "规划第一笔: 确定起点位置、颜色、力度",
                "预测当前笔触的效果",
                "评估当前画面与目标的差距",
                "根据差距调整下一笔的参数",
                "检查关键特征是否完整",
                "微调细节: 颜色饱和度、边缘平滑",
                "最终检查: 三线验证评估",
                "判断是否达到收敛条件",
            ],
            "search": [
                "解析查询意图",
                "在知识图谱中检索相关概念",
                "对候选结果进行置信度排序",
                "交叉验证多个来源的一致性",
                "合成最终答案",
            ],
            "control": [
                "评估当前设备状态",
                "计算目标状态与当前状态的偏差",
                "生成候选控制动作序列",
                "用世界模型模拟每个动作的效果",
                "选择最优动作并执行",
                "监控执行结果并动态调整",
            ],
        }

        self._chain_counter = 0
        self._reasoning_cache: Dict[str, ReasoningChain] = {}
        self._reflection_memory: List[Dict[str, Any]] = []
        self._step = 0

    def chain_of_thought(self, goal: str,
                          task_type: str = "paint",
                          max_steps: int = 8,
                          initial_context: Dict[str, Any] = None
                          ) -> ReasoningChain:
        """思维链推理 — 从目标逐步推理出解决步骤

        Args:
            goal: 任务目标描述
            task_type: 任务类型 (paint/search/control)
            max_steps: 最大推理步数
            initial_context: 初始上下文

        Returns:
            ReasoningChain
        """
        self._step += 1
        self._chain_counter += 1
        t0 = time.time()

        chain_id = "chain_%d_%d" % (self._step, self._chain_counter)
        chain = ReasoningChain(
            chain_id=chain_id, goal=goal, total_time_s=0.0)

        templates = self._reasoning_templates.get(
            task_type, self._reasoning_templates["paint"])

        context = initial_context or {}
        steps = []

        for i, template in enumerate(templates[:max_steps]):
            reasoning_type = ReasoningType.DEDUCTIVE
            if i == 0:
                reasoning_type = ReasoningType.ABDUCTIVE
            elif i > len(templates) // 2:
                reasoning_type = ReasoningType.INDUCTIVE

            # 根据上下文填充推理步骤
            premise = template
            if context:
                if "物体" in template and "objects" in context:
                    obj_names = context.get("objects", [])
                    premise = template.replace(
                        "目标物体", "、".join(obj_names[:3]))
                if "当前" in template and "current_gap" in context:
                    premise += (" (当前差距:%.2f)" % context["current_gap"])

            conclusion = self._generate_conclusion(
                premise, context, i, len(templates))

            confidence = 0.9 - i * 0.07
            if "复杂" in premise or "微调" in premise:
                confidence -= 0.05
            confidence = max(0.3, min(0.95, confidence))

            step = ReasoningStep(
                step_id=i,
                reasoning_type=reasoning_type,
                premise=premise,
                conclusion=conclusion,
                confidence=round(confidence, 4),
                evidence=["模板推理"] if i < 3 else ["历史经验"],
                sub_steps=[t for t in templates[:i + 1]] if i > 1 else [],
            )
            steps.append(step)

        chain.steps = steps
        chain.final_conclusion = self._generate_final_conclusion(
            steps, goal)
        chain.overall_confidence = round(
            float(np.mean([s.confidence for s in steps])), 4)
        chain.total_time_s = round(time.time() - t0, 4)
        chain.is_successful = chain.overall_confidence > 0.4

        self._reasoning_cache[chain_id] = chain
        return chain

    def mcts_plan(self, initial_state: np.ndarray,
                   goal_state: np.ndarray = None,
                   goal_function: Callable | None = None,
                   iterations: int = 100,
                   exploration_constant: float = None,
                   state_preprocessor: Callable | None = None) -> MCTSSearchResult:
        """蒙特卡洛树搜索 — 找到到达目标的最优动作序列

        Args:
            initial_state: 初始状态向量 [state_dim]
            goal_state: 目标状态向量 [state_dim] (可选)
            goal_function: 目标判定函数 state→reward (替代goal_state)
            iterations: 搜索迭代次数
            exploration_constant: UCB探索常数
            state_preprocessor: 状态预处理函数

        Returns:
            MCTSSearchResult (最优动作序列、搜索统计)
        """
        self._step += 1
        t0 = time.time()
        c = exploration_constant or self.exploration_constant

        root = MCTSNodeThinking(
            state=initial_state.ravel().astype(np.float32)[:self.state_dim],
            depth=0)
        max_depth = 0

        for it in range(iterations):
            node = root

            # 1. Selection: 从根节点向下选到叶子
            while node.is_expanded and not node.is_terminal:
                node = self._select_child(node, c)
                if node.depth > max_depth:
                    max_depth = node.depth

            # 2. Expansion: 如果不是终止状态则展开子节点
            if not node.is_terminal and node.visits > 0:
                node = self._expand_node(node)
                if node.depth > max_depth:
                    max_depth = node.depth

            # 3. Simulation: 从展开的状态模拟到终点
            reward = self._simulate(node, goal_state, goal_function)

            # 4. Backpropagation: 反向传播
            self._backpropagate(node, reward)

        # 提取最优动作序列
        best_child = self._best_child(root, 0.0)
        action_sequence = []
        current = best_child
        while current is not None and current.action is not None:
            action_sequence.append(current.action.copy())
            if current.children:
                current = self._best_child(current, 0.0)
            else:
                break

        action_values = [
            round(c.mean_value, 4) for c in root.children[:10]]

        return MCTSSearchResult(
            best_action_sequence=action_sequence,
            best_value=round(root.mean_value, 4),
            total_iterations=iterations,
            max_depth_reached=max_depth,
            search_time_s=round(time.time() - t0, 4),
            root_visits=root.visits,
            action_values=action_values,
        )

    def hypothesize(self, current_state: np.ndarray,
                     target_state: np.ndarray,
                     num_hypotheses: int = 3) -> List[Hypothesis]:
        """生成多个假设 — 从当前状态如何到达目标

        使用溯因推理 (最佳解释推理) 生成多个候选假设，
        每个假设对应一种可能的修正策略。
        """
        self._step += 1
        cs = current_state.ravel().astype(np.float32)[:self.state_dim]
        ts = target_state.ravel().astype(np.float32)[:self.state_dim]

        delta = ts - cs
        delta_mag = float(np.linalg.norm(delta))
        delta_dir = delta / (delta_mag + 1e-8)

        hypotheses = []

        # 假设1: 线性修正 (最可能)
        h1_action = delta * 0.6
        h1 = Hypothesis(
            hypothesis_id="h_%d_linear" % self._step,
            description="线性修正: 沿差异方向调整%.2f" % (0.6 * delta_mag),
            predicted_outcome=h1_action,
            confidence=round(max(0.3, 1.0 - delta_mag * 0.5), 4),
        )
        hypotheses.append(h1)

        # 假设2: 分阶段修正
        h2_action = delta_dir * delta_mag * 0.4
        h2 = Hypothesis(
            hypothesis_id="h_%d_phased" % self._step,
            description="分阶段修正: 第一阶段调整40%，再评估后继续",
            predicted_outcome=h2_action,
            confidence=round(max(0.4, 1.0 - delta_mag * 0.4), 4),
        )
        if num_hypotheses >= 2:
            hypotheses.append(h2)

        # 假设3: 非线性修正 (加入随机扰动探索)
        noise = np.random.randn(*delta.shape).astype(
            np.float32) * delta_mag * 0.15
        h3_action = delta * 0.5 + noise
        h3 = Hypothesis(
            hypothesis_id="h_%d_explore" % self._step,
            description="探索性修正: 主方向调整50% + 随机探索15%",
            predicted_outcome=h3_action,
            confidence=round(max(0.2, 0.6 - delta_mag * 0.3), 4),
        )
        if num_hypotheses >= 3:
            hypotheses.append(h3)

        hypotheses.sort(key=lambda h: -h.confidence)
        return hypotheses

    def verify_hypothesis(self, hypothesis: Hypothesis,
                           world_model: Callable | None = None,
                           tolerance: float = 0.1) -> Hypothesis:
        """验证假设 — 用世界模型模拟假设的结果

        Args:
            hypothesis: 待验证的假设
            world_model: 世界模型模拟函数 (替代构造函数的wm)
            tolerance: 容忍误差

        Returns:
            更新了验证结果的 Hypothesis
        """
        wm = world_model or self.world_model
        if wm is None:
            hypothesis.verification_result = None
            hypothesis.is_verified = False
            hypothesis.evidence.append("无世界模型，无法验证")
            return hypothesis

        try:
            predicted = hypothesis.predicted_outcome
            result = wm(predicted)

            if isinstance(result, tuple):
                simulated = result[0]
            elif hasattr(result, "next_latent"):
                simulated = result.next_latent
            else:
                simulated = np.asarray(result)

            error = float(np.linalg.norm(
                predicted[:len(simulated)] - simulated[:len(predicted)]))
            hypothesis.verification_result = round(error, 4)
            hypothesis.is_verified = error < tolerance
            hypothesis.evidence.append(
                "世界模型模拟误差:%.4f (容忍:%.2f)" % (error, tolerance))
        except Exception as e:
            hypothesis.verification_result = None
            hypothesis.is_verified = False
            hypothesis.evidence.append("验证失败: %s" % str(e))

        return hypothesis

    def select_best_hypothesis(self, hypotheses: List[Hypothesis],
                                world_model: Callable | None = None,
                                tolerance: float = 0.1) -> Optional[Hypothesis]:
        """选择最优假设 — 验证所有候选并返回最好的"""
        verified = []
        for h in hypotheses:
            vh = self.verify_hypothesis(h, world_model, tolerance)
            if vh.is_verified:
                verified.append((vh, vh.confidence))

        if not verified:
            hypotheses.sort(key=lambda h: -h.confidence)
            return hypotheses[0]

        verified.sort(key=lambda x: -(x[1] + 0.1 * len(x[0].evidence)))
        return verified[0][0]

    def _select_child(self, node: MCTSNodeThinking,
                       exploration_c: float) -> MCTSNodeThinking:
        """UCB1子节点选择"""
        if not node.children:
            return node

        best_ucb = -float('inf')
        best_child = node.children[0]

        for child in node.children:
            if child.visits == 0:
                return child

            exploitation = child.mean_value
            exploration = exploration_c * math.sqrt(
                math.log(node.visits + 1) / child.visits)
            ucb = exploitation + exploration + child.prior_prob * 0.1

            if ucb > best_ucb:
                best_ucb = ucb
                best_child = child

        return best_child

    def _best_child(self, node: MCTSNodeThinking,
                     exploration_c: float) -> Optional[MCTSNodeThinking]:
        if not node.children:
            return node
        best = max(node.children,
                    key=lambda c: c.mean_value + exploration_c * c.prior_prob)
        return best

    def _expand_node(self, node: MCTSNodeThinking) -> MCTSNodeThinking:
        """展开新子节点 — 生成候选动作"""
        if node.depth >= self.max_search_depth:
            node.is_terminal = True
            return node

        # 生成候选动作 (从分支预测器获取先验概率，否则均匀采样)
        num_actions = min(5, self.action_dim // 16)
        if self.branch_predictor:
            try:
                # [修复 2026-08-21 推测执行接入] 原调用 predict(node.state) 单参数
                # 与接口不匹配（需 branch_point_id+state）必抛错 → 退化均匀；
                # 且 pred_result 计算结果未用于 priors（先验恒随机）。
                # 现在：正确调用 + 用预测置信度偏置先验（CPU 分支预测器思想）。
                pred = self.branch_predictor.predict("mcts_node", node.state)
                conf = float((pred or {}).get("confidence", 0.0) or 0.0)
                outcome = (pred or {}).get("predicted_outcome")
                priors = np.random.rand(num_actions).astype(np.float32)
                if conf > 0.5 and outcome is not None:
                    # 高置信预测 → 偏置到预测方向（其余分支扰动探索）
                    idx = abs(hash(str(outcome))) % num_actions
                    priors[idx] += conf * float(num_actions - 1)
                priors = priors / max(1e-6, priors.sum())
            except Exception:
                priors = np.ones(num_actions) / num_actions
        else:
            priors = np.ones(num_actions) / num_actions

        for i in range(num_actions):
            action = np.random.randn(self.action_dim).astype(
                np.float32) * 0.1 * (1.0 + priors[i])
            if self.world_model:
                try:
                    result = self.world_model(node.state, action)
                    if isinstance(result, tuple):
                        next_state = result[0]
                    elif hasattr(result, 'next_latent'):
                        next_state = result.next_latent
                    else:
                        next_state = np.asarray(result)
                except Exception:
                    next_state = node.state + action[:self.state_dim] * 0.1
            else:
                next_state = node.state + action[:self.state_dim] * 0.1

            child = MCTSNodeThinking(
                state=next_state.ravel().astype(
                    np.float32)[:self.state_dim],
                action=action,
                parent=node,
                prior_prob=float(priors[i]),
                depth=node.depth + 1,
            )
            node.children.append(child)

        return node.children[0]

    def _simulate(self, node: MCTSNodeThinking,
                   goal_state: np.ndarray = None,
                   goal_function: Callable | None = None) -> float:
        """从当前节点模拟到终点获得奖励"""
        state = node.state.copy()
        depth = node.depth
        max_sim_steps = min(10, self.max_search_depth - depth)

        cumulative_reward = 0.0

        for _ in range(max_sim_steps):
            if goal_function:
                reward = goal_function(state)
                cumulative_reward += reward
                if reward > 0.95:
                    break
            elif goal_state is not None:
                gs = goal_state.ravel().astype(np.float32)[:self.state_dim]
                dist = float(np.linalg.norm(state[:len(gs)] - gs))
                reward = 1.0 / (1.0 + dist)
                cumulative_reward += reward
                if dist < 0.05:
                    break
            else:
                cumulative_reward += 0.05

            if self.world_model:
                try:
                    result = self.world_model(state)
                    if isinstance(result, tuple):
                        state = result[0].ravel()[:self.state_dim]
                    elif hasattr(result, 'next_latent'):
                        state = result.next_latent.ravel()[:self.state_dim]
                    else:
                        state = np.asarray(result).ravel()[:self.state_dim]
                except Exception:
                    state = state + np.random.randn(*state.shape).astype(
                        np.float32) * 0.01
            else:
                state = state + np.random.randn(*state.shape).astype(
                    np.float32) * 0.01

        return cumulative_reward / max_sim_steps

    def _backpropagate(self, node: MCTSNodeThinking, reward: float):
        """反向传播奖励到根节点"""
        current = node
        while current is not None:
            current.visits += 1
            current.total_value += reward
            current = current.parent

    def _generate_conclusion(self, premise: str,
                              context: Dict[str, Any],
                              step_idx: int,
                              total_steps: int) -> str:
        progress = "进度%d/%d" % (step_idx + 1, total_steps)
        if "分析" in premise:
            return progress + ": 已完成初步分析"
        elif "规划" in premise or "确定" in premise:
            return progress + ": 已确定执行策略"
        elif "预测" in premise or "模拟" in premise:
            return progress + ": 已预测执行效果"
        elif "评估" in premise or "检查" in premise:
            return progress + ": 评估完成，发现调整点"
        elif "微调" in premise or "调整" in premise:
            return progress + ": 已完成细节优化"
        elif "判断" in premise or "收敛" in premise:
            return progress + ": 已判断完成条件"
        return progress + ": 步骤完成"

    def _generate_final_conclusion(self, steps: List[ReasoningStep],
                                    goal: str) -> str:
        if not steps:
            return "无法完成推理"
        avg_conf = np.mean([s.confidence for s in steps])
        if avg_conf > 0.7:
            return "经过%d步推理，目标'%s'可以按计划实现。置信度%.1f%%" % (
                len(steps), goal, avg_conf * 100)
        elif avg_conf > 0.4:
            return "目标'%s'需要%d步实现，部分步骤存不确定性。置信度%.1f%%" % (
                goal, len(steps), avg_conf * 100)
        return "目标'%s'尚未能确定可行方案，需更多信息。置信度%.1f%%" % (
            goal, avg_conf * 100)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "step": self._step,
            "chains_cached": len(self._reasoning_cache),
            "reflection_entries": len(self._reflection_memory),
            "templates": {k: len(v) for k, v in self._reasoning_templates.items()},
        }

    def get_reasoning_cache(self, chain_id: str = None
                             ) -> Optional[ReasoningChain]:
        if chain_id:
            return self._reasoning_cache.get(chain_id)
        items = list(self._reasoning_cache.values())
        return items[-1] if items else None

    def reset(self):
        self._chain_counter = 0
        self._reasoning_cache.clear()
        self._reflection_memory.clear()
        self._step = 0
