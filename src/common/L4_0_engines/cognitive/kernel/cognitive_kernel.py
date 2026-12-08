"""
cognitive_kernel.py — v3.0 组合层 (反向兼容)

职责拆分:
  CognitiveStateBus    → 被动状态容器 (权重/参数/知识/实体槽位)
  ActionPlanner        → STDP 动作推理
  ReinforcementLearner → 奖励驱动学习 + 概念注册
  TargetAligner        → 目标-执行两末端对齐
  ResponseComposer     → 解释生成

CognitiveKernel 保留为组合层，代理到以上 5 个模块。
所有公共 API 签名不变，确保反向兼容。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import numpy as np

from common.L4_0_engines.cognitive.context.cognitive.state.bus import CognitiveStateBus
import logging
_logger = logging.getLogger(__name__)

try:
    from common.L3_0_base.base.service.service_locator import get_service
    _action_planner_cls = get_service("ActionPlanner")
    ActionPlanner = _action_planner_cls if _action_planner_cls else None
except ImportError as e:
    _logger.debug("cognitive_kernel 执行失败: %s", e)
    ActionPlanner = None
try:
    from common.L2_0_tools.training.reinforcement.learner import ReinforcementLearner
except ImportError as e:
    _logger.debug("cognitive_kernel 执行失败: %s", e)
    ReinforcementLearner = None
try:
    from common.L4_0_engines.safety.alignment.target_aligner import TargetAligner
except ImportError as e:
    _logger.debug("cognitive_kernel 执行失败: %s", e)
    TargetAligner = None
try:
    from common.L3_0_base.models_cognitive.response_composer import ResponseComposer
except ImportError as e:
    _logger.debug("cognitive_kernel 执行失败: %s", e)
    ResponseComposer = None


class CognitiveKernel(BaseModule):
    """认知系统内核 — v3.0 组合层

    两种模式:
      - 实体模式 (use_entity_slots=True):  初始 16 槽位 → 按需翻倍
      - 固定模式 (use_entity_slots=False): 使用 cognitive_dim 固定维度

    底层模块:
      bus (CognitiveStateBus) — 纯被动状态容器
      planner (ActionPlanner) — STDP 动作推理
      learner (ReinforcementLearner) — 奖励驱动学习
      aligner (TargetAligner) — 目标-执行对齐
      composer (ResponseComposer) — 解释生成
    """

    def __init__(self, storage_path: str = "./data",
                 use_entity_slots: bool = True,
                 initial_entities: int = 16,
                 max_entities: int = 4096,
                 compute_device: str = "auto"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.params: Dict[str, Any] = {}
        self.weights: Dict[str, np.ndarray] = {}
        self.data: Dict[str, Any] = {}
        self.knowledge: Dict[str, Any] = {}

        self._use_entity_slots = use_entity_slots
        self._entity_slots = None
        self._initial_entities = initial_entities
        self._max_entities = max_entities

        # ── 组合层: 委托给专门模块 ──
        self._bus = CognitiveStateBus(
            str(storage_path),
            use_entity_slots=use_entity_slots,
            initial_entities=initial_entities,
            max_entities=max_entities,
            compute_device=compute_device,
        )
        self._bus.initialize()

        self._planner = ActionPlanner(self._bus)
        self._learner = ReinforcementLearner(self._bus)
        self._aligner = TargetAligner(self._bus)
        self._composer = ResponseComposer(self._bus)

        # ── 反向兼容: 镜像总线引用 ──
        self.params = self._bus.params
        self.weights = self._bus.weights
        self.knowledge = self._bus.knowledge
        self.state = self._bus.state
        self._entity_slots = self._bus._entity_slots

        print("🧠 认知内核初始化完成 (v3.0 组合层)")
        print(f"   参数版本: {self.params.get('version', 'default')}")
        print(f"   权重数量: {len(self.weights)}")
        print(f"   知识条目: {len(self.knowledge)}")
        print("   子模块: StateBus / ActionPlanner / RL-Learner / TargetAligner / ResponseComposer")
        if self._entity_slots:
            print(f"   实体槽位: {self._entity_slots}")
        if self._bus._compute:
            print(f"   计算后端: {self._bus._compute}")

    @property
    def backend(self):
        return self._bus._compute

    @property
    def is_gpu(self) -> bool:
        return self._bus.is_gpu

    # ── 实体槽位 (代理到 bus) ──

    def allocate_entity(self, name: str = "") -> int:
        return self._bus.allocate_entity(name)

    def free_entity(self, slot: int):
        self._bus.free_entity(slot)

    def list_entities(self) -> List[Dict[str, Any]]:
        return self._bus.list_entities()

    def get_entity(self, slot: int) -> Optional[np.ndarray]:
        return self._bus.get_entity(slot)

    # ── 参数管理 (代理到 bus) ──

    def _default_params(self) -> dict:
        return self._bus._default_params()

    def _load_params(self) -> Dict[str, Any]:
        return self._bus._load_params()

    def save_params(self, name: str, params: Dict[str, Any]):
        self._bus.save_params(name, params)

    # ── 权重 (代理到 bus) ──

    def _load_weights(self):
        self._bus._load_weights()

    def _initialize_weights(self):
        self._bus._initialize_weights()

    def _save_weight(self, name: str, weight: np.ndarray):
        self._bus.save_weight(name, weight)

    # ── 知识 (代理到 bus) ──

    def _load_knowledge(self) -> Dict[str, Any]:
        return self._bus._load_knowledge()

    def _save_knowledge(self):
        self._bus.save_knowledge()

    # ── 前向传播 ──

    def forward(self, observation: np.ndarray) -> Tuple[int, dict]:
        encoded = self._encode(observation)
        self.state.cognitive_matrix = self._update_cognitive_matrix(encoded)
        action = self._planner.plan_with_matrix(self.state.cognitive_matrix)
        explanation = self._composer.compose(action)
        self.state.step_count += 1
        return action, explanation

    def _encode(self, observation: np.ndarray) -> np.ndarray:
        return self._bus.encode(observation)

    def _update_cognitive_matrix(self, encoded: np.ndarray) -> np.ndarray:
        latent_dim = self.params.get('latent_dim', 256)

        self.state.cognitive_matrix = (self.state.cognitive_matrix
                                        if self.state.cognitive_matrix is not None
                                        else np.zeros(latent_dim))

        w = self.weights.get('cognitive_matrix')
        if w is not None and w.size > 0:
            if w.ndim > 2:
                w2d = w.reshape(-1, np.prod(w.shape[1:])).T
                vec = (encoded[:w2d.shape[1]]
                       if len(encoded) >= w2d.shape[1]
                       else np.pad(encoded, (0, w2d.shape[1] - len(encoded))))
                cognitive = w2d @ vec
                cognitive = cognitive[:latent_dim]
            else:
                cognitive = (w @ encoded
                             if w.shape[1] == len(encoded) else encoded)
            self.state.cognitive_matrix = (
                0.9 * self.state.cognitive_matrix + 0.1 * cognitive)
        else:
            self.state.cognitive_matrix = encoded

        return self.state.cognitive_matrix

    # ── 学习 (代理到 learner) ──

    def learn(self, reward: float, feedback: dict):
        self._learner.learn(reward, feedback)

    # ── 目标对齐 (代理到 aligner) ──

    def set_target(self, concept: str, sample: np.ndarray = None):
        self._aligner.set_target(concept, sample)
        if sample is None:
            hash(concept) % 10000
            target = self.weights.get('target_state', np.zeros(1))
            print(f"🎯 目标状态已设置: {concept} | 范数: {np.linalg.norm(target):.4f}")

    def update_execution(self, canvas_state: np.ndarray):
        self._aligner.update_execution(canvas_state)

    def compute_gap(self) -> float:
        return self._aligner.compute_gap()

    def adjust_target(self, gap: np.ndarray, cognitive: np.ndarray):
        self._aligner.adjust_target(gap, cognitive)

    # ── 状态导出 ──

    def export_state(self) -> dict:
        return self._bus.export_state()
