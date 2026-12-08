# -*- coding: utf-8 -*-
"""
CognitiveStateBus — 纯被动认知状态总线

职责 (唯一):
  1. 维护权重字典 (weights dict)
  2. 维护运行时状态 (SystemState)
  3. 维护认知参数 (params dict)
  4. 维护知识库 (knowledge dict)
  5. 维护自适应实体槽位 (AdaptiveEntitySlots)
  6. 提供纯读写接口，不做任何推理/学习/对齐/解释

原则:
  - 不调用 forward/learn/set_target/adjust_target/explain
  - 不生成动作、不更新STDP、不计算gap
  - 只负责"存"和"取"
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from common.L4_0_engines.hardware.compute.backend import ComputeBackend
from common.L4_0_engines.cognitive.context.cognitive.state.entity_slots import AdaptiveEntitySlots
from common.L3_0_base.base.stateful.system_state import SystemState
import logging
_logger = logging.getLogger(__name__)


class CognitiveStateBus(BaseModule):
    """纯被动认知状态总线 — 只存不判"""

    def __init__(self, storage_path: str = "./data",
                 use_entity_slots: bool = True,
                 initial_entities: int = 16,
                 max_entities: int = 4096,
                 compute_device: str = "auto"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.params = self._load_params()
        self.weights: Dict[str, np.ndarray] = {}
        self.data: Dict[str, Any] = {}
        self.knowledge: Dict[str, Any] = {}

        self._use_entity_slots = use_entity_slots
        self._entity_slots = None
        self._initial_entities = initial_entities
        self._max_entities = max_entities

        self._compute = None
        self._compute_device_str = compute_device
        self._initial_entities = initial_entities
        self._max_entities = max_entities

        self.state = SystemState()

    # ── 初始化 ──────────────────────────────────────────────

    def initialize(self) -> "CognitiveStateBus":
        self._init_backend()
        if self._use_entity_slots:
            self._init_entity_slots()
        self._load_weights()
        self._initialize_weights()
        self.knowledge = self._load_knowledge()
        return self

    def _init_backend(self):
        self._compute = ComputeBackend.probe(self._compute_device_str)

    @property
    def backend(self):
        return self._compute

    @property
    def is_gpu(self) -> bool:
        return self._compute.is_gpu if self._compute else False

    def _init_entity_slots(self):
        slot_path = str(self.storage_path / "weights" / "cognitive_matrix.npy")
        loaded = AdaptiveEntitySlots.load(slot_path)
        if loaded is not None:
            self._entity_slots = loaded
        else:
            dims = self.params.get("cognitive_dim", [64, 128, 64, 240])
            self._entity_slots = AdaptiveEntitySlots(
                spatial_dim=dims[1], relation_dim=dims[2],
                state_dim=dims[3],
                initial_entities=self._initial_entities,
                max_entities=self._max_entities,
            )

    # ── 实体槽位 API ─────────────────────────────────────────

    def allocate_entity(self, name: str = "") -> int:
        if not self._entity_slots:
            raise RuntimeError("实体槽位未启用")
        return self._entity_slots.allocate(name)

    def free_entity(self, slot: int):
        if self._entity_slots:
            self._entity_slots.free(slot)

    def list_entities(self) -> List[Dict[str, Any]]:
        if self._entity_slots:
            return self._entity_slots.list_entities()
        return []

    def get_entity(self, slot: int) -> Optional[np.ndarray]:
        if self._entity_slots:
            return self._entity_slots.get(slot)
        return None

    @property
    def entity_slots(self):
        return self._entity_slots

    # ── 参数管理 ─────────────────────────────────────────────

    def _default_params(self) -> dict:
        return {
            'version': '2.0.0',
            'cognitive_dim': [64, 128, 64, 240],
            'learning_rate': 0.001,
            'tau': 20.0,
            'stdp_a_plus': 0.1,
            'stdp_a_minus': 0.12,
            'latent_dim': 256,
            'two_ends_alignment': {
                'gap_threshold': 0.05,
                'max_steps': 100,
                'cognitive_weight': 0.3,
                'execution_weight': 0.4,
            },
        }

    def _load_params(self) -> Dict[str, Any]:
        params_file = self.storage_path / "params" / "cognitive_config.json"
        if params_file.exists():
            with open(params_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return self._default_params()

    def save_params(self, name: str, params: Dict[str, Any]):
        params_dir = self.storage_path / "params"
        params_dir.mkdir(parents=True, exist_ok=True)
        with open(params_dir / f"{name}.json", 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)

    # ── 权重管理 ─────────────────────────────────────────────

    def _load_weights(self):
        weight_names = ['association_network', 'stdp_weights',
                        'target_state', 'execution_state', 'cognitive_state']
        weights_dir = self.storage_path / "weights"

        if self._entity_slots:
            self.weights['cognitive_matrix'] = self._entity_slots.kernel
        else:
            weight_names.insert(0, 'cognitive_matrix')

        for name in weight_names:
            weight_file = weights_dir / f"{name}.npy"
            if weight_file.exists():
                try:
                    self.weights[name] = np.load(weight_file, allow_pickle=True)
                except Exception as e:
                    _logger.error("_load_weights 执行失败: %s", e)
                    import traceback; import logging
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])
    def _initialize_weights(self):
        latent_dim = self.params.get('latent_dim', 256)
        weights_dir = self.storage_path / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)

        weight_defaults = {
            'stdp_weights': np.random.randn(latent_dim, 10) * 0.1,
            'target_state': np.zeros(latent_dim),
            'execution_state': np.zeros(latent_dim),
            'cognitive_state': np.zeros(latent_dim),
        }
        if not self._entity_slots and 'cognitive_matrix' not in self.weights:
            weight_defaults['cognitive_matrix'] = (
                np.random.randn(latent_dim, latent_dim) * 0.1)

        for name, default_weight in weight_defaults.items():
            if name not in self.weights:
                self.weights[name] = default_weight
                self.save_weight(name, default_weight)

    def save_weight(self, name: str, weight: np.ndarray):
        weights_dir = self.storage_path / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        weight_file = weights_dir / f"{name}.npy"
        if name == "cognitive_matrix" and self._entity_slots:
            self._entity_slots.save(str(weight_file))
        else:
            np.save(weight_file, weight)

    # ── 知识库 ───────────────────────────────────────────────

    def _load_knowledge(self) -> Dict[str, Any]:
        knowledge_file = self.storage_path / "data" / "knowledge_base.json"
        if knowledge_file.exists():
            with open(knowledge_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def save_knowledge(self):
        data_dir = self.storage_path / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "knowledge_base.json", 'w', encoding='utf-8') as f:
            json.dump(self.knowledge, f, indent=2, ensure_ascii=False)

    # ── 状态查询 (纯读) ──────────────────────────────────────

    def get_energy(self) -> float:
        cm = self.state.cognitive_matrix
        if cm is None or cm.size == 0:
            return 0.0
        if self._compute:
            return self._compute.energy(cm)
        return float(np.linalg.norm(cm) / max(np.sqrt(cm.size), 1.0))

    def get_attention(self) -> Optional[np.ndarray]:
        return self.state.cognitive_matrix

    def get_cognitive_state(self) -> Optional[np.ndarray]:
        return self.state.cognitive_matrix

    def export_state(self) -> dict:
        cm = self.state.cognitive_matrix
        if cm is None:
            cm = np.array([])
        return {
            'params': self.params,
            'weights_info': {
                k: (v.shape if hasattr(v, 'shape') else 'unknown')
                for k, v in self.weights.items()},
            'knowledge_count': len(self.knowledge),
            'steps': self.state.step_count,
            'cognitive_norm': float(np.linalg.norm(cm)),
        }

    def encode(self, observation: np.ndarray) -> np.ndarray:
        if isinstance(observation, np.ndarray):
            return observation.flatten()[:self.params.get('latent_dim', 256)]
        return np.zeros(self.params.get('latent_dim', 256))

    def summary(self) -> Dict[str, Any]:
        return {
            "weights_count": len(self.weights),
            "knowledge_entries": len(self.knowledge),
            "steps": self.state.step_count,
            "energy": self.get_energy(),
            "entity_slots": (str(self._entity_slots) if self._entity_slots else "disabled"),
        }


__all__ = ["CognitiveStateBus", "SystemState"]
