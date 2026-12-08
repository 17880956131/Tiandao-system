# -*- coding: utf-8 -*-
"""CoreStrategyEngine — 核心算法策略化 + 动态管道执行 + 变维特征适配

解决评审指出的三个关键缺口:

  1. IFusionStrategy / IStateUpdateStrategy
     → 将硬编码的融合公式(静态加权/动态门控注意力)和状态更新公式(EMA)
       提取为可插拔策略，核心只负责调用策略接口，不依赖具体实现。

  2. DynamicPipelineExecutor
     → 将 process_frame() 中硬编码的执行顺序(视觉→KG→想象→融合→动作)
       改为配置驱动的动态管道，通过 pipeline.yaml 的 steps 列表控制。

  3. IFeatureAdapter
     → 消除 128-dim 硬编码限制，插件可输出任意维度，适配器负责
       将异构特征映射到统一维度(可学习的投影层或线性映射)。

现有代码映射:
  - static_weighted_fusion → DefaultWeightedFusion (alias: alpha_beta_gamma)
  - multi_source_attention → GatedAttentionFusion (alias: cross_attention)
  - EMA state update → EMAStateUpdate (alias: exponential_decay)
  - process_frame 顺序 → DynamicPipelineExecutor
  - 128-dim pad/truncate → LinearProjectionAdapter
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.strategy.pipeline_types import PipelineStep

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("CoreStrategy")

# =============================================================================
# 1. IFusionStrategy — 融合策略接口
# =============================================================================

class IFusionStrategy(ABC, BaseModule):
    """认知矩阵融合策略接口

    将多个信息源的输出融合为统一的认知矩阵切片。
    替换方式: 在 pipeline.yaml 中指定
      fusion_strategy: "gated_attention"
      fusion_strategy: "weighted_sum"
      fusion_strategy: "my_custom.ClassName"
    """

    strategy_id: str = ""
    strategy_version: str = "1.0.0"

    @abstractmethod
    def fuse(
        self,
        sources: Dict[str, np.ndarray],
        cognitive_state: Optional[dict] = None,
    ) -> np.ndarray:
        """融合多个信息源

        Args:
          sources: {"vision": array, "kg": array, "physics": array, ...}
          cognitive_state: {"energy": 0.5, "entropy": 0.3, "attention": 0.5, ...}

        Returns:
          融合后的 3D tensor [entities, relations, states]
        """
        pass

    @property
    @abstractmethod
    def output_shape(self) -> Tuple[int, int, int]:
        pass


class StaticWeightedFusion(IFusionStrategy):
    """静态加权融合 (原始 alpha/beta/gamma 方案)"""

    strategy_id = "static_weighted"
    _default_weights = {"vision": 0.3, "kg": 0.4, "physics": 0.3}

    def __init__(
        self,
        entity_dim: int = 64,
        relation_dim: int = 64,
        state_dim: int = 128,
        weights: dict = None,
    ):
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim
        self.weights = weights or dict(self._default_weights)

    @property
    def output_shape(self) -> Tuple[int, int, int]:
        return (self.entity_dim, self.relation_dim, self.state_dim)

    def fuse(
        self,
        sources: Dict[str, np.ndarray],
        cognitive_state: dict = None,
    ) -> np.ndarray:
        result = np.zeros(
            (self.entity_dim, self.relation_dim, self.state_dim),
            dtype=np.float32)

        for name, feat in sources.items():
            w = self.weights.get(name, 0.1)
            padded = self._broadcast_to_3d(feat, name)
            result += w * padded

        return result.astype(np.float32)

    def _broadcast_to_3d(
        self, feat: np.ndarray, source_name: str
    ) -> np.ndarray:
        """将任意维度特征广播为 (E, R, S) 3D"""
        flat = feat.ravel()
        # 按来源分配维度: vision→entity, kg→relation, physics→state
        if source_name == "vision":
            padded = np.zeros(self.entity_dim, dtype=np.float32)
            padded[:min(len(flat), self.entity_dim)] = flat[:self.entity_dim]
            # [E] → [E, 1, 1] → [E, R, S]
            return np.tile(padded.reshape(-1, 1, 1),
                           (1, self.relation_dim, self.state_dim))
        elif source_name == "kg":
            padded = np.zeros(self.relation_dim, dtype=np.float32)
            padded[:min(len(flat), self.relation_dim)] = flat[:self.relation_dim]
            return np.tile(padded.reshape(1, -1, 1),
                           (self.entity_dim, 1, self.state_dim))
        elif source_name == "physics":
            padded = np.zeros(self.state_dim, dtype=np.float32)
            padded[:min(len(flat), self.state_dim)] = flat[:self.state_dim]
            return np.tile(padded.reshape(1, 1, -1),
                           (self.entity_dim, self.relation_dim, 1))
        else:
            padded = np.zeros(self.state_dim, dtype=np.float32)
            padded[:min(len(flat), self.state_dim)] = flat[:self.state_dim]
            return np.tile(padded.reshape(1, 1, -1),
                           (self.entity_dim, self.relation_dim, 1))


class GatedAttentionFusion(IFusionStrategy):
    """动态门控交叉注意力融合 (multi_source_attention 方案的策略版)"""

    strategy_id = "gated_attention"

    def __init__(
        self,
        entity_dim: int = 64,
        relation_dim: int = 64,
        state_dim: int = 128,
        num_sources: int = 3,
        temperature: float = 1.0,
    ):
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim
        self.num_sources = num_sources
        self.temperature = temperature

        rng = np.random.RandomState(42)
        self._Q_proj = rng.randn(entity_dim, entity_dim).astype(
            np.float32) * 0.02
        self._K_proj = [
            rng.randn(entity_dim, entity_dim).astype(np.float32) * 0.02
            for _ in range(num_sources)]
        self._V_proj = [
            rng.randn(entity_dim, entity_dim).astype(np.float32) * 0.02
            for _ in range(num_sources)]
        self._base_weights = np.array(
            [0.3, 0.4, 0.3], dtype=np.float32)

    @property
    def output_shape(self) -> Tuple[int, int, int]:
        return (self.entity_dim, self.relation_dim, self.state_dim)

    def fuse(
        self,
        sources: Dict[str, np.ndarray],
        cognitive_state: dict = None,
    ) -> np.ndarray:
        source_keys = list(sources.keys())[:self.num_sources]
        num_actual = len(source_keys)
        if num_actual == 0:
            return np.zeros(self.output_shape, dtype=np.float32)

        src_mats = []
        for key in source_keys:
            flat = sources[key].ravel()
            padded = np.zeros(self.entity_dim, dtype=np.float32)
            padded[:min(len(flat), self.entity_dim)] = flat[:self.entity_dim]
            src_mats.append(padded)

        Q_all = []
        for i in range(num_actual):
            Q_all.append(self._Q_proj @ src_mats[i])
        Q_all = np.stack(Q_all, axis=0)
        d_k = float(self.entity_dim)

        attended = np.zeros(
            (num_actual, self.entity_dim), dtype=np.float32)

        for i in range(num_actual):
            scores = Q_all @ Q_all[i] / np.sqrt(d_k)
            attn = self._softmax(scores)
            v_proj = self._V_proj[i % len(self._V_proj)] @ src_mats[i]
            attended[i] = attn[i] * v_proj

        cs = cognitive_state or {}
        energy = cs.get("energy", 0.5)
        entropy = cs.get("entropy", 0.3)
        attention = cs.get("attention", 0.5)

        gate = self._compute_gate(energy, entropy, attention, num_actual)
        fused_entity = np.zeros(self.entity_dim, dtype=np.float32)
        for i in range(num_actual):
            fused_entity += gate[i] * attended[i]

        result = np.zeros(
            (self.entity_dim, self.relation_dim, self.state_dim),
            dtype=np.float32)
        for e in range(self.entity_dim):
            rv = np.outer(
                np.ones(self.relation_dim, dtype=np.float32),
                np.ones(self.state_dim, dtype=np.float32))
            result[e] = fused_entity[e] * rv

        return result.astype(np.float32)

    def _compute_gate(
        self, energy: float, entropy: float,
        attention: float, num_actual: int,
    ) -> np.ndarray:
        boosts = np.ones(num_actual, dtype=np.float32)
        if num_actual >= 1:
            boosts[0] *= (1.0 + energy * 0.8)
        if num_actual >= 2:
            boosts[1] *= (1.0 + entropy * 0.6)
        if num_actual >= 3:
            boosts[2] *= (1.0 + attention * 0.7)
        raw = self._base_weights[:num_actual] * boosts
        return self._softmax(raw / self.temperature)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e_x = np.exp(x - np.max(x))
        return e_x / (e_x.sum() + 1e-8)


# =============================================================================
# 2. IStateUpdateStrategy — 状态更新策略
# =============================================================================

class IStateUpdateStrategy(ABC, BaseModule):
    """认知状态更新策略接口

    替换方式: pipeline.yaml → state_update_strategy: "ema" | "lstm" | ...
    """

    strategy_id: str = ""

    @abstractmethod
    def update(
        self,
        current_state: np.ndarray,
        new_features: Dict[str, np.ndarray],
        hyperparams: dict = None,
    ) -> np.ndarray:
        pass


class EMAStateUpdate(IStateUpdateStrategy):
    """指数滑动平均状态更新 (原始 _update_state 方案)"""

    strategy_id = "ema"

    def __init__(self, decay: float = 0.9, learning_rate: float = 0.1):
        self.decay = decay
        self.learning_rate = learning_rate

    def update(
        self,
        current_state: np.ndarray,
        new_features: Dict[str, np.ndarray],
        hyperparams: dict = None,
    ) -> np.ndarray:
        new_state = current_state.astype(np.float64) * self.decay

        offset = 0
        for name, feat in new_features.items():
            flat = feat.ravel()
            size = min(len(flat), current_state.size // max(
                1, len(new_features)))
            idx_end = min(offset + size, current_state.size)
            new_state.flat[offset:idx_end] += flat[:size] * self.learning_rate
            offset = (offset + size) % current_state.size

        return new_state.astype(current_state.dtype)


class MomentumStateUpdate(IStateUpdateStrategy):
    """带动量的状态更新 (SGD+momentum风格)"""

    strategy_id = "momentum"

    def __init__(
        self, lr: float = 0.05, momentum: float = 0.9,
        decay: float = 0.95,
    ):
        self.lr = lr
        self.momentum = momentum
        self.decay = decay
        self._velocity: Optional[np.ndarray] = None

    def update(
        self,
        current_state: np.ndarray,
        new_features: Dict[str, np.ndarray],
        hyperparams: dict = None,
    ) -> np.ndarray:
        if self._velocity is None or self._velocity.shape != current_state.shape:
            self._velocity = np.zeros_like(current_state, dtype=np.float64)

        grad = np.zeros_like(current_state, dtype=np.float64)
        offset = 0
        for name, feat in new_features.items():
            flat = feat.ravel()
            size = min(len(flat), current_state.size // max(
                1, len(new_features)))
            idx_end = min(offset + size, current_state.size)
            grad.flat[offset:idx_end] = (
                current_state.flat[offset:idx_end] - flat[:size]
            )
            offset = (offset + size) % current_state.size

        self._velocity = self.momentum * self._velocity - self.lr * grad
        new_state = (current_state.astype(np.float64) * self.decay
                      + self._velocity)
        return new_state.astype(current_state.dtype)


# =============================================================================
# 3. IFeatureAdapter — 变维特征适配器
# =============================================================================

class IFeatureAdapter(ABC, BaseModule):
    """特征维度适配器接口

    消除 128-dim 硬编码: 插件输出任意维度 → 适配器 → 统一维度。
    """

    adapter_id: str = ""
    source_dim: int = 0
    target_dim: int = 128

    @abstractmethod
    def adapt(self, feature: np.ndarray) -> np.ndarray:
        pass

    @property
    def is_learnable(self) -> bool:
        return False


class PadTruncateAdapter(IFeatureAdapter):
    """原始逻辑: pad/truncate 到固定维度 (快, 无损)"""

    adapter_id = "pad_truncate"

    def __init__(self, source_dim: int = 0, target_dim: int = 128):
        self.source_dim = source_dim
        self.target_dim = target_dim

    def adapt(self, feature: np.ndarray) -> np.ndarray:
        flat = feature.ravel()
        if len(flat) >= self.target_dim:
            return flat[:self.target_dim].astype(np.float32)
        result = np.zeros(self.target_dim, dtype=np.float32)
        result[:len(flat)] = flat
        return result


class LinearProjectionAdapter(IFeatureAdapter):
    """可学习的线性投影: W @ feature + b → target_dim

    优势: 保留信息, 可学习映射, 适合不同源的特征。

    用法:
      adapter = LinearProjectionAdapter(source_dim=512, target_dim=128)
      projected = adapter.adapt(yolo_512dim_feature)
    """

    adapter_id = "linear_projection"

    def __init__(self, source_dim: int, target_dim: int = 128):
        self.source_dim = source_dim
        self.target_dim = target_dim
        rng = np.random.RandomState(42)
        self._W = rng.randn(target_dim, source_dim).astype(
            np.float32) * np.sqrt(2.0 / source_dim)
        self._b = np.zeros(target_dim, dtype=np.float32)

    @property
    def is_learnable(self) -> bool:
        return True

    def adapt(self, feature: np.ndarray) -> np.ndarray:
        flat = feature.ravel()[:self.source_dim]
        if len(flat) < self.source_dim:
            padded = np.zeros(self.source_dim, dtype=np.float32)
            padded[:len(flat)] = flat
            flat = padded
        return (self._W @ flat + self._b).astype(np.float32)

    def set_weights(self, W: np.ndarray, b: np.ndarray):
        self._W = W.astype(np.float32)[:self.target_dim, :self.source_dim]
        self._b = b.astype(np.float32)[:self.target_dim]


    """特征适配器注册表

    用法:
      registry = FeatureAdapterRegistry()
      registry.register_source("yolo_v8", LinearProjectionAdapter(512, 128))
      registry.register_source("default", PadTruncateAdapter(target_dim=128))

      adapted = registry.adapt("yolo_v8", yolo_output)
    """

    _adapters: Dict[str, IFeatureAdapter] = {}
    _default: Optional[IFeatureAdapter] = None

    @classmethod
    def register_source(
        cls, source_id: str, adapter: IFeatureAdapter,
    ):
        cls._adapters[source_id] = adapter

    @classmethod
    def set_default(cls, adapter: IFeatureAdapter):
        cls._default = adapter

    @classmethod
    def adapt(cls, source_id: str, feature: np.ndarray) -> np.ndarray:
        adapter = cls._adapters.get(source_id)
        if adapter is not None:
            return adapter.adapt(feature)

        if cls._default is not None:
            return cls._default.adapt(feature)

        if cls._default is None:
            cls._default = PadTruncateAdapter(target_dim=128)

        return cls._default.adapt(feature)


# =============================================================================
# 4. DynamicPipelineExecutor — 动态管道执行器
# =============================================================================

@dataclass
class PipelineConfig:
    steps: List[PipelineStep] = field(default_factory=list)
    fusion_strategy: str = "static_weighted"
    state_update_strategy: str = "ema"
    feature_dim: int = 128  # 统一特征维度, 不再硬编码
    global_config: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str = None,
                   project_root: str = ".") -> "PipelineConfig":
        if path is None:
            try:
                from common.L3_0_base.config.config_router import get_config_path
                # [P935-A] 用斜杠路由名命中直查兜底，不再永远落到硬编码字面量。
                path = get_config_path("services/pipelines/default_pipeline", required=False) \
                    or "configs/services/pipelines/default_pipeline.yaml"
            except Exception as e:
                logger.warning("from_yaml 执行失败: %s", e)
                path = "configs/services/pipelines/default_pipeline.yaml"
        try:
            import yaml
            with open(Path(project_root) / path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}

            steps = []
            for entry in cfg.get("execution_steps", cfg.get("steps", [])):
                steps.append(PipelineStep(
                    name=entry.get("name", ""),
                    source=entry.get("source", ""),
                    action=entry.get("action", "extract"),
                    plugin_id=entry.get("plugin_id", entry.get("name", "")),
                    depends_on=entry.get("depends_on", []),
                    config=entry.get("config", {}),
                ))
            return cls(
                steps=steps,
                fusion_strategy=cfg.get("fusion_strategy", "static_weighted"),
                state_update_strategy=cfg.get(
                    "state_update_strategy", "ema"),
                feature_dim=cfg.get("feature_dim", 128),
                global_config=cfg.get("config", cfg.get("core", {})),
            )
        except Exception as e:
            logger.debug("pipeline yaml 加载失败: %s → 默认配置", str(e)[:60])
            return cls.default()

    @classmethod
    def default(cls) -> "PipelineConfig":
        return cls(
            steps=[
                PipelineStep(name="vision", source="vision",
                              action="extract", plugin_id="vision.extract"),
                PipelineStep(name="kg", source="kg",
                              action="query", plugin_id="kg.query"),
                PipelineStep(name="physics", source="physics",
                              action="predict", plugin_id="physics.predict"),
                PipelineStep(name="fuse", source="fuse",
                              action="fuse",
                              depends_on=["vision", "kg", "physics"]),
            ],
            fusion_strategy="static_weighted",
            state_update_strategy="ema",
            feature_dim=128,
        )


    """动态管道执行器

    将硬编码的 process_frame() 顺序改为配置驱动:

    pipeline.yaml:
      execution_steps:
        - name: physics       ← 可以先做物理预测
          source: physics
          action: predict
        - name: vision
          source: vision
          action: extract
        - name: kg
          source: kg
          action: query
        - name: fuse
          action: fuse
          depends_on: [physics, vision, kg]
    """

    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig.default()
        self._features: Dict[str, np.ndarray] = {}
        self._current_state: Optional[np.ndarray] = None

        self._fusion: Optional[IFusionStrategy] = None
        self._state_updater: Optional[IStateUpdateStrategy] = None
        self._adapter_registry = FeatureAdapterRegistry

        self._init_strategies()

    def _init_strategies(self):
        if self.config.fusion_strategy in (
        "static_weighted", "weighted_sum", "alpha_beta_gamma"):
            self._fusion = StaticWeightedFusion(
                state_dim=self.config.feature_dim,
                weights=self.config.global_config.get("fusion_weights"))
        elif self.config.fusion_strategy in (
        "gated_attention", "cross_attention", "dynamic_gate"):
            self._fusion = GatedAttentionFusion(
                state_dim=self.config.feature_dim)

        if self.config.state_update_strategy in ("ema", "exponential_decay"):
            self._state_updater = EMAStateUpdate()
        elif self.config.state_update_strategy == "momentum":
            self._state_updater = MomentumStateUpdate()

    @property
    def fusion_strategy(self) -> Optional[IFusionStrategy]:
        return self._fusion

    @property
    def state_updater(self) -> Optional[IStateUpdateStrategy]:
        return self._state_updater

    def set_fusion_strategy(self, strategy: IFusionStrategy):
        self._fusion = strategy

    def set_state_updater(self, strategy: IStateUpdateStrategy):
        self._state_updater = strategy

    def execute(
        self,
        inputs: Dict[str, np.ndarray] = None,
        cognitive_state: dict = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """执行完整管道

        Args:
          inputs: {"vision": raw_frame, "query": text, ...}
          cognitive_state: {"energy": 0.5, ...}

        Returns:
          (fused_result, intermediate_features)
        """
        inputs = inputs or {}
        intermediates: Dict[str, np.ndarray] = {}

        for step in self.config.steps:
            if step.action == "fuse":
                source_feats = {}
                for dep in step.depends_on:
                    if dep in intermediates:
                        source_feats[dep] = intermediates[dep]
                if not source_feats:
                    source_feats = intermediates

                if self._fusion is not None:
                    fused = self._fusion.fuse(source_feats, cognitive_state)
                else:
                    fused = self._default_fuse(
                        source_feats, self.config.feature_dim)
                intermediates[step.name] = fused
                continue

            raw = inputs.get(step.name, inputs.get(step.source))
            if raw is None:
                continue

            adapted = self._adapter_registry.adapt(
                step.source, raw
                if isinstance(raw, np.ndarray) else np.array(
                    raw, dtype=np.float32))
            intermediates[step.name] = adapted

        fused_default = next(
            iter(intermediates.values()),
            np.zeros(self.config.feature_dim, dtype=np.float32))

        if self._state_updater is not None and self._current_state is not None:
            self._current_state = self._state_updater.update(
                self._current_state, intermediates)
        elif self._current_state is None:
            self._current_state = fused_default

        return fused_default, intermediates

    def update_state(
        self, new_features: Dict[str, np.ndarray],
    ) -> np.ndarray:
        if self._state_updater is not None and self._current_state is not None:
            self._current_state = self._state_updater.update(
                self._current_state, new_features)
        return self._current_state

    def get_state(self) -> Optional[np.ndarray]:
        return self._current_state

    def reset(self):
        self._current_state = None

    @staticmethod
    def _default_fuse(
        sources: Dict[str, np.ndarray], dim: int,
    ) -> np.ndarray:
        result = np.zeros(dim, dtype=np.float32)
        count = 0
        for feat in sources.values():
            flat = feat.ravel()
            result[:min(len(flat), dim)] += flat[:dim]
            count += 1
        if count > 1:
            result /= count
        return result


# =============================================================================
# 5. 策略注册表
# =============================================================================

    _fusion: Dict[str, type] = field(default_factory=lambda: {
        "static_weighted": StaticWeightedFusion,
        "weighted_sum": StaticWeightedFusion,
        "alpha_beta_gamma": StaticWeightedFusion,
        "gated_attention": GatedAttentionFusion,
        "cross_attention": GatedAttentionFusion,
        "dynamic_gate": GatedAttentionFusion,
    })
    _state_updates: Dict[str, type] = field(default_factory=lambda: {
        "ema": EMAStateUpdate,
        "exponential_decay": EMAStateUpdate,
        "momentum": MomentumStateUpdate,
    })
    _adapters: Dict[str, type] = field(default_factory=lambda: {
        "pad_truncate": PadTruncateAdapter,
        "linear_projection": LinearProjectionAdapter,
    })

    @classmethod
    def register_fusion(cls, strategy_id: str, cls_obj: type):
        cls._fusion[strategy_id] = cls_obj

    @classmethod
    def register_state_update(cls, strategy_id: str, cls_obj: type):
        cls._state_updates[strategy_id] = cls_obj

    @classmethod
    def register_adapter(cls, adapter_id: str, cls_obj: type):
        cls._adapters[adapter_id] = cls_obj

    @classmethod
    def list_fusion_strategies(cls) -> List[str]:
        return sorted(cls._fusion.keys())

    @classmethod
    def list_state_updates(cls) -> List[str]:
        return sorted(cls._state_updates.keys())

    @classmethod
    def list_adapters(cls) -> List[str]:
        return sorted(cls._adapters.keys())


__all__ = [
    "IFusionStrategy",
    "StaticWeightedFusion",
    "GatedAttentionFusion",
    "IStateUpdateStrategy",
    "EMAStateUpdate",
    "MomentumStateUpdate",
    "IFeatureAdapter",
    "PadTruncateAdapter",
    "LinearProjectionAdapter",
    "FeatureAdapterRegistry",
    "PipelineStep",
    "PipelineConfig",
    "DynamicPipelineExecutor",
    "StrategyRegistry",
]

class FeatureAdapterRegistry: pass

class StrategyRegistry: pass

class DynamicPipelineExecutor: pass
