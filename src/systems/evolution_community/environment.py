# -*- coding: utf-8 -*-
"""共享环境 (SharedEnvironment) — 刺激源与资源限制

P33-4: 所有 Tiandao 实例共享同一个环境。
环境提供：
  - 刺激源循环（视觉/听觉/触觉）
  - 资源上限（能量恢复速率）
  - 竞争机制（对稀缺资源的争夺）

环境是"进化社区"的生态基础——资源有限才有竞争，有竞争才有演化。
"""
from __future__ import annotations

import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

_logger = logging.getLogger("tianqun.environment")


class SharedEnvironment:
    """共享环境：管理刺激源和资源限制

    环境是"上帝"——决定什么刺激出现、什么资源可用。
    通过控制资源稀缺程度，调节选择压力强度。
    """

    _tiandao_meta = {
        "name": "shared_environment",
        "brain_region": "temporal_pole_env",
        "brain_function": "颞极环境区 — 刺激源循环与资源限制管理",
        "role": "environment",
        "trainable": False,
        "call_method": "tick",
        "description": "共享环境管理，刺激源循环与资源稀缺度调节",
    }

    def __init__(self,
                 energy_max_per_instance: float = 100.0,
                 energy_recovery_rate: float = 0.8,  # 每 tick 恢复量
                 resource_scarcity: float = 0.0,      # 资源稀缺度 [0, 1]，0=充裕，1=极度稀缺
                 stimulus_pool: Optional[List[Dict[str, Any]]] = None,
                 ):
        self.energy_max_per_instance = energy_max_per_instance
        self.energy_recovery_rate = energy_recovery_rate
        self.resource_scarcity = resource_scarcity
        self._stimulus_pool = stimulus_pool or self._default_stimulus_pool()
        self._stimulus_index: int = 0
        self._global_tick: int = 0

    @staticmethod
    def _default_stimulus_pool() -> List[Dict[str, Any]]:
        """默认刺激池：视觉/听觉/触觉/多模态循环"""
        pool = []
        # 视觉刺激（几种不同场景）
        for _ in range(10):
            vision = np.random.rand(1, 3, 224, 224).astype(np.float32) * 0.8
            pool.append({
                "vision": vision,
                "_scene_meta": {"scene": "random_visual", "vision_prompt": "随机视觉", "concepts": ["视觉"]},
            })
        # 听觉刺激
        for _ in range(5):
            audio = np.random.rand(1, 80, 100).astype(np.float32) * 0.8
            pool.append({
                "audio": audio,
                "_scene_meta": {"scene": "random_audio", "audio_prompt": "随机声音", "concepts": ["声音"]},
            })
        # 触觉刺激
        for _ in range(5):
            touch = np.random.rand(1, 64).astype(np.float32) * 0.9
            pool.append({
                "touch": touch,
                "_scene_meta": {"scene": "random_touch", "touch_prompt": "随机触觉", "concepts": ["触摸"]},
            })
        # 多模态
        for _ in range(5):
            pool.append({
                "vision": np.random.rand(1, 3, 224, 224).astype(np.float32) * 0.7,
                "audio": np.random.rand(1, 80, 100).astype(np.float32) * 0.7,
                "touch": np.random.rand(1, 64).astype(np.float32) * 0.7,
                "_scene_meta": {"scene": "multimodal", "vision_prompt": "融合",
                                "audio_prompt": "融合", "touch_prompt": "融合", "concepts": ["多模态"]},
            })
        return pool

    def add_stimulus(self, stimulus: Dict[str, Any]):
        """向刺激池添加新的刺激"""
        self._stimulus_pool.append(stimulus)

    def get_next_stimulus(self) -> Dict[str, Any]:
        """获取下一个刺激（循环）"""
        if not self._stimulus_pool:
            return {}
        stim = dict(self._stimulus_pool[self._stimulus_index % len(self._stimulus_pool)])
        self._stimulus_index += 1
        return stim

    def get_energy_max(self, scarcity_modifier: bool = True) -> float:
        """获取实例的能量上限

        如果 resource_scarcity > 0，可用上限被压低
        """
        if scarcity_modifier and self.resource_scarcity > 0:
            return self.energy_max_per_instance * (1.0 - self.resource_scarcity * 0.5)
        return self.energy_max_per_instance

    def get_energy_recovery(self) -> float:
        """获取每 tick 能量恢复量（资源稀缺时降低）"""
        return self.energy_recovery_rate * (1.0 - self.resource_scarcity * 0.3)

    def tick(self):
        """环境 tick"""
        self._global_tick += 1
        # 资源稀缺度随时间变化（模拟环境变化）
        # 每 500 tick 改变一次资源丰度
        if self._global_tick % 500 == 0:
            self.resource_scarcity = np.random.uniform(0.0, 0.6)
            _logger.info("环境变化(tick=%d): 资源稀缺度=%.2f", self._global_tick, self.resource_scarcity)

    @property
    def global_tick(self) -> int:
        return self._global_tick

    @property
    def stimulus_count(self) -> int:
        return len(self._stimulus_pool)
