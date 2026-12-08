# -*- coding: utf-8 -*-
"""
# ⚠️ [P360] DEPRECATED — 训练孤岛，已废弃
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 组件只需实现 TrainableComponent.train_step() 接口
# 本文件仅保留用于历史参考，将在后续版本删除

形象演化训练器 — 从几何形态向目标形态自主学习
================================================

核心闭环：
  1. 认知状态 → 生成当前形象 (RGBA)
  2. SelfObservationBridge.inject(rgba) → 认知矩阵感知到"自己"
  3. 意识状态变化 (coherence/entropy shift) → 奖励信号
  4. 奖励 → 梯度更新种子向量 → 形象向目标形态漂移
  5. goto 1

演化路径（由 MorphLibrary 定义）：
  纯几何(圆环/碎形) ──→ 有机形态(叶形/水母) ──→ 生物轮廓(猫脸/猫头鹰) ──→ 拟人化(人脸/智者)
      L0                    L1                        L2                      L3

用法:
  trainer = AvatarEvolutionTrainer()
  trainer.set_target("人脸雏形")    # 设定目标形态
  for epoch in range(100):
      trainer.evolve_step()       # 一步演化
  current_img = trainer.render()  # 查看当前形象
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.cognitive.avatar.morph import (
    MorphLevel, MorphLibrary, MorphTarget,
)
from common.L3_0_base.models_cognitive.self.avatar import SelfGeneratedAvatar
from common.L3_0_base.models_cognitive.self.observation_bridge import \
    SelfObservationBridge

logger = logging.getLogger(__name__)


@dataclass
class EvolutionState:
    """一次演化步骤的状态快照"""
    epoch: int = 0
    current_morph: Optional[MorphTarget] = None
    target_morph: Optional[MorphTarget] = None
    morph_distance: float = 1.0
    coherence_shift: float = 0.0
    entropy_shift: float = 0.0
    reward: float = 0.0
    lr: float = 0.01
    progress_to_target: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "current": self.current_morph.name if self.current_morph else "?",
            "target": self.target_morph.name if self.target_morph else "?",
            "morph_distance": round(self.morph_distance, 4),
            "coherence_shift": round(self.coherence_shift, 4),
            "entropy_shift": round(self.entropy_shift, 4),
            "reward": round(self.reward, 4),
            "lr": round(self.lr, 6),
            "progress": round(self.progress_to_target, 4),
        }


class AvatarEvolutionTrainer(BaseTrainableComponent, BaseModule):
    """形象演化训练器（已改造为 TrainableComponent）

    让认知矩阵通过"照镜子→调整→再照镜子"的闭环
    自主将形象从纯几何形态演化到目标形态。

    [P346] 新增 train_step() 统一训练接口
    """

    def get_component_name(self) -> str:
        return "avatar_evolution"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：占位实现，实际演化逻辑在 evolve_step() 中（过渡期）"""
        return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

    def __init__(self, seed_dim: int = 16):
        # [P494] 未调 super().__init__()→BaseModule(nn.Module)未初始化→无 _parameters→DeviceRoleResolver 迁移设备失败
        super().__init__()
        rng = np.random.RandomState(int(time.time_ns() % 100000))
        # 可学习种子向量
        self._seed = rng.randn(seed_dim).astype(np.float32)
        self._seed_grad = np.zeros(seed_dim, dtype=np.float32)

        self._morph = MorphLibrary()
        self._current_target: Optional[MorphTarget] = None
        self._current_morph: Optional[MorphTarget] = None
        self._target_name = ""

        self._lr = 0.01
        self._epoch = 0
        self._history: List[EvolutionState] = []
        self._best_reward = -1e9
        self._best_seed: Optional[np.ndarray] = None

        # 初始化为"圆环" (L0)
        start = self._morph.by_name("圆环")
        if start:
            self._seed = start.seed.copy()
            self._current_morph = start

    # ── 目标设定 ──

    def set_target(self, name: str):
        """设定演化目标形态"""
        target = self._morph.by_name(name)
        if target is None:
            logger.warning("未找到目标形态: %s, 使用默认 人脸雏形", name)
            target = self._morph.by_name("人脸雏形") or self._morph.list_all()[-1]
        self._current_target = target
        self._target_name = target.name
        logger.info("AvatarEvolution: 目标=%s (L%d)", target.name, target.level)

    def set_target_level(self, level: MorphLevel):
        target = self._morph.random_at_level(level)
        self.set_target(target.name)

    # ── 演化步骤 ──

    def evolve_step(self, avatar_instance=None,
                    observation_bridge=None,
                    system=None) -> EvolutionState:
        """执行一步演化

        1. 生成当前形象
        2. 注入自我观察
        3. 计算奖励
        4. 梯度更新种子
        5. 记录状态
        """
        self._epoch += 1

        if self._current_target is None:
            self.set_target("人脸雏形")

        # 0. 获取或创建依赖
        if avatar_instance is None:
            avatar_instance = SelfGeneratedAvatar(size=128)

        if observation_bridge is None:
            observation_bridge = SelfObservationBridge(size=128)

        # 1. 生成当前形态的形象
        current_morph = self._seed_to_morph()
        self._current_morph = current_morph

        state = avatar_instance.read_consciousness(system)
        img = avatar_instance.generate(state)

        # 2. 注入自我观察
        obs_result = observation_bridge.inject(img, system)
        coherence_shift = obs_result.get("coherence_shift", 0.0)
        entropy_shift = obs_result.get("entropy_shift", 0.0)

        # 3. 计算奖励
        reward = self._compute_reward(current_morph, coherence_shift, entropy_shift)

        # 4. 梯度更新种子
        self._update_seed(reward, coherence_shift, entropy_shift)

        # 5. 记录状态
        morph_dist = self._morph_distance(current_morph)
        progress = self._progress_estimate(morph_dist, current_morph.level)

        es = EvolutionState(
            epoch=self._epoch,
            current_morph=current_morph,
            target_morph=self._current_target,
            morph_distance=morph_dist,
            coherence_shift=coherence_shift,
            entropy_shift=entropy_shift,
            reward=reward,
            lr=self._lr,
            progress_to_target=progress,
        )
        self._history.append(es)
        self._history = self._history[-200:]

        # 6. 保存最佳种子
        if reward > self._best_reward:
            self._best_reward = reward
            self._best_seed = self._seed.copy()

        return es

    def _seed_to_morph(self) -> MorphTarget:
        """当前种子 → MorphTarget"""
        seed = self._seed.copy()
        return MorphTarget(
            name=f"evolving:{self._epoch:04d}",
            level=self._estimate_level(),
            seed=seed,
            core_radius_ratio=self._seed_to_scalar(seed, 0, 4, 0.05, 0.40),
            halo_layers=self._seed_to_int(seed, 4, 8, 1, 9),
            ray_count=self._seed_to_int(seed, 8, 12, 2, 40),
            symmetry=self._seed_to_scalar(seed, 12, 14, 0.3, 0.95),
            fractal_depth=self._seed_to_int(seed, 14, 16, 1, 6),
        )

    def _compute_reward(self, morph: MorphTarget,
                        coherence_shift: float,
                        entropy_shift: float) -> float:
        """计算演化奖励

        奖励构成:
          + 向目标形态靠拢 (种子向量距离减小)
          + 自我观察后相干性上升 (形象被认知矩阵"认可")
          + 自我观察后熵下降 (形象更"有序")
          + 形态等级提升奖励
        """
        reward = 0.0

        if self._current_target is not None:
            # 种子距离奖励
            dist = self._morph_distance(morph)
            reward += max(0.0, (1.0 - dist)) * 2.0

            # 等级提升奖励
            if morph.level.value > 0:
                reward += morph.level.value * 0.5

        # 相干性上升奖励 (形象被认知矩阵认可)
        reward += max(0.0, coherence_shift) * 3.0

        # 熵下降奖励 (形象更有序)
        reward += max(0.0, -entropy_shift) * 1.5

        return reward

    def _update_seed(self, reward: float, coherence_shift: float,
                     entropy_shift: float):
        """启发式梯度更新种子向量

        不是真正的反向传播，而是基于奖励的智能扰动:
          - 高奖励 → 小步微调
          - 低奖励 → 大步探索
          - 向目标形态的种子方向偏移
        """
        # 自适应学习率
        if reward > self._best_reward:
            self._lr *= 1.02
        else:
            self._lr *= 0.98
        self._lr = max(1e-4, min(0.1, self._lr))

        # 梯度估计: 扰动 + 奖励差
        noise = np.random.randn(len(self._seed)).astype(np.float32) * self._lr * 0.1
        self._seed_grad = noise * reward

        # 向目标形态的种子方向引力
        if self._current_target is not None:
            attraction = (self._current_target.seed - self._seed) * self._lr * 0.15
            self._seed_grad += attraction

        # 相干性引导: pos coherence shift → 保持方向, neg → 反向
        if abs(coherence_shift) > 0.01:
            direction = np.sign(coherence_shift)
            self._seed_grad += noise * direction * self._lr * 0.5

        # 更新
        self._seed += self._seed_grad
        self._seed = np.clip(self._seed, -3.0, 3.0)

    # ── 工具方法 ──

    def _morph_distance(self, morph: MorphTarget) -> float:
        """当前形态到目标形态的种子向量距离"""
        if self._current_target is None:
            return 1.0
        diff = np.linalg.norm(morph.seed - self._current_target.seed)
        max_possible = np.sqrt(len(morph.seed)) * 6.0
        return float(min(1.0, diff / max(max_possible, 1e-8)))

    def _estimate_level(self) -> MorphLevel:
        """根据种子向量估计当前形态等级"""
        seed_norm = np.linalg.norm(self._seed)
        if self._current_target is None:
            return MorphLevel(0)
        # 与各级别的种子距离
        dists = []
        for level in MorphLevel:
            candidates = self._morph.by_level(level)
            if not candidates:
                dists.append(1e9)
                continue
            best = min(np.linalg.norm(self._seed - t.seed) for t in candidates)
            dists.append(best)
        return MorphLevel(int(np.argmin(dists)))

    def _progress_estimate(self, morph_dist: float, level: MorphLevel) -> float:
        """估计向目标的进展 (0→1)"""
        target_lv = self._current_target.level.value if self._current_target else 3
        lv_progress = level.value / max(target_lv, 1)
        dist_progress = max(0.0, 1.0 - morph_dist)
        return 0.5 * lv_progress + 0.5 * dist_progress

    def _seed_to_scalar(self, seed, start, end, lo, hi) -> float:
        seg = seed[start:end]
        val = float(np.mean(seg))
        normalized = (np.tanh(val) + 1.0) / 2.0
        return lo + (hi - lo) * normalized

    def _seed_to_int(self, seed, start, end, lo, hi) -> int:
        val = self._seed_to_scalar(seed, start, end, float(lo), float(hi) + 1.0)
        return int(np.clip(np.floor(val), lo, hi))

    # ── 渲染和查询 ──

    def render(self, avatar_instance=None, system=None) -> Optional[np.ndarray]:
        """渲染当前演化状态的形象"""
        if avatar_instance is None:
            avatar_instance = SelfGeneratedAvatar(size=128)
        state = avatar_instance.read_consciousness(system)
        return avatar_instance.generate(state)

    def current_level(self) -> MorphLevel:
        return self._estimate_level()

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "epoch": self._epoch,
            "target": self._target_name,
            "current_level": self.current_level().name,
            "lr": round(self._lr, 6),
            "best_reward": round(self._best_reward, 4),
            "history_len": len(self._history),
            "last_state": self._history[-1].to_dict() if self._history else {},
        }


__all__ = ["AvatarEvolutionTrainer", "EvolutionState"]
