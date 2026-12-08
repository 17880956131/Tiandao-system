# -*- coding: utf-8 -*-
"""
世界模型基类

提炼自多个世界模型实现的共同架构：
- 卷积编码器 (encoder)
- 动态预测器 (dynamics_predictor)
- 编码 (encode)
- 步进预测 (step)
- 训练 (train_step)

同时提供统一的类型定义和算法枚举，避免重复定义。
"""

import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.module.module import BaseModule


class AlgorithmType(Enum):
    """世界模型算法类型枚举"""
    OPTICAL_FLOW = "optical_flow"
    TRANSFORMER = "transformer"
    RECURRENT = "recurrent"
    GRAPH = "graph"
    HYBRID = "hybrid"
    DIFFUSION = "diffusion"


@dataclass
class WorldModelConfig:
    """世界模型配置（合并自 engines 版，字段超集）"""
    # foundation 原有
    latent_dim: int = 256
    hidden_dim: int = 512
    device: str = "auto"
    learning_rate: float = 1e-4
    # engines 扩展字段
    model_type: str = "basic"
    action_dim: int = 64
    prediction_horizon: int = 10
    enable_visual: bool = True
    enable_physics: bool = True
    enable_cognitive: bool = True
    enable_alignment: bool = False
    physics_engine: str = "newtonian"
    optical_flow_method: str = "farneback"
    diffusion_steps: int = 10
    recurrent_hidden_size: int = 256
    config_path: Optional[str] = None
    weights_path: Optional[str] = None
    simulator_type: 'Any' = None
    world_config: 'Any' = None
    params: 'Any' = None
    representation: 'Any' = None
    features: 'Any' = None
    INITIALIZING: 'Any' = None
    PAUSED: 'Any' = None
    RUNNING: 'Any' = None
    STOPPED: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WorldModelConfig':
        valid = {k: v for k, v in data.items() if k in cls().__dict__}
        return cls(**valid)


@dataclass
class WorldModelState:
    """世界模型状态（合并自 engines 版）

    P2-7: L1 层已有定义，此处保留 copy() 扩展方法。
    运行时优先使用 L1 版本: from common.L1_0_definitions.types.world.model.types import WorldModelState
    """
    latent: np.ndarray
    confidence: float = 1.0
    timestamp: float = 0.0
    is_terminal: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_numpy(self) -> np.ndarray:
        return self.latent

    def copy(self) -> 'WorldModelState':
        return WorldModelState(
            latent=self.latent.copy(),
            confidence=self.confidence,
            timestamp=self.timestamp,
            is_terminal=self.is_terminal,
            metadata=self.metadata.copy()
        )


@dataclass
class WorldModelObservation:
    """世界模型观测（合并自 engines 版，字段超集）"""
    observation: np.ndarray
    timestamp: float = 0.0
    sensor_type: str = "visual"
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.observation.shape


@dataclass
class WorldModelPrediction:
    """世界模型预测（合并自 engines 版，字段超集）

    保留 foundation 原有字段（latent_state/next_latent_prediction/processing_time）
    与 engines 扩展字段（next_state/uncertainty/trajectory 等）。
    所有字段均可选，兼容两套调用方式。
    """
    # foundation 原有
    latent_state: Optional[np.ndarray] = None
    next_latent_prediction: Optional[np.ndarray] = None
    processing_time: float = 0.0
    confidence: float = 1.0
    # engines 扩展字段
    next_state: Optional[np.ndarray] = None
    uncertainty: float = 0.0
    trajectory: Optional[List['WorldModelState']] = None
    action_probabilities: Optional[np.ndarray] = None
    reward_prediction: Optional[float] = None
    predicted_state: 'Any' = None

    @property
    def has_trajectory(self) -> bool:
        return self.trajectory is not None and len(self.trajectory) > 0


@dataclass
class ModelPerformance:
    """模型性能指标（合并自 engines 版）"""
    inference_time: float = 0.0
    prediction_accuracy: float = 0.0
    memory_usage: float = 0.0
    energy_consumption: float = 0.0
    steps_completed: int = 0


@dataclass
class ModelStateAlignment:
    """多模型对齐结果（合并自 engines 版）"""
    aligned_state: np.ndarray
    alignment_score: float = 0.0
    individual_predictions: Dict[str, np.ndarray] = field(default_factory=dict)
    consistency: float = 0.0


@dataclass
class WorldModelTrainingResult:
    """世界模型训练结果"""
    loss: float
    epoch: int
    timestamp: float
    metrics: Dict[str, float]


class AbstractWorldModel(ABC):
    """[DEPRECATED #69 2026-12-01] 世界模型抽象协议（遗留）。

    概念归一化后，世界模型唯一权威具体基类为 :class:`BaseWorldModel`。
    本类仅保留为最小协议标记（predict/learn/get_state/set_state/get_status），
    供历史代码类型检查与向后兼容；新代码应直接继承 :class:`BaseWorldModel`，
    不要再从本类派生。子类化本类时会发出 ``DeprecationWarning``。

    说明：本协议中的 ``learn/get_state/set_state`` 属于有状态服务模型语义，
    权威基类 :class:`BaseWorldModel` 未实现这三个方法；如需该状态面，应在
    具体变体上组合实现，而非另立平行抽象基类。
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        warnings.warn(
            "AbstractWorldModel is deprecated; subclass the authoritative "
            "BaseWorldModel (common.L3_0_base.base.world.model) instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    @abstractmethod
    def predict(self, current_state: Any, action: Any) -> Any:
        """预测下一个状态"""
        ...

    @abstractmethod
    def learn(self, data: Any) -> Any:
        """从数据中学习"""
        ...

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """获取当前状态"""
        ...

    @abstractmethod
    def set_state(self, state: Dict[str, Any]):
        """设置状态"""
        ...

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """获取状态信息"""
        ...


class BaseWorldModel(nn.Module):
    """世界模型基类 — 统一 encoder + dynamics 架构

    提供标准世界模型的核心组件和方法：
    - 卷积编码器 (image -> latent)
    - 动态预测器 (latent_t -> latent_{t+1})
    - encode / step / train_step 标准接口
    - 设备管理、优化器、损失函数

    子类可扩展：decoder、历史记录、推理模式等。
    """

    def __init__(
        self,
        config: Optional[WorldModelConfig] = None,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        device: str = "auto",
        learning_rate: float = 1e-4,
        dynamics_hidden_layers: int = 2,
    ):
        super().__init__()

        if config is not None:
            latent_dim = config.latent_dim
            hidden_dim = config.hidden_dim
            device = config.device
            learning_rate = config.learning_rate

        if device == "auto":
            # [DeviceRole-P1 2026-08-18] 硬编码设备收口
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            self.device = torch.device(resolve_device_default(None, "training"))
        else:
            self.device = torch.device(device)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.encoder = self._build_encoder(latent_dim)

        dyn_layers = [nn.Linear(latent_dim, hidden_dim), nn.ReLU()]
        for _ in range(dynamics_hidden_layers - 1):
            dyn_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        dyn_layers.append(nn.Linear(hidden_dim, latent_dim))
        self.dynamics_predictor = nn.Sequential(*dyn_layers)

        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.mse_loss = nn.MSELoss()
        self._config = config if config is not None else WorldModelConfig(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            device=str(device),
            learning_rate=learning_rate,
        )
        self._performance = ModelPerformance()
        self.to(self.device)

    def _build_encoder(self, latent_dim: int) -> nn.Module:
        """构建标准卷积编码器

        子类可覆盖以使用不同的编码器结构。
        使用 AdaptiveAvgPool2d 以适应任意输入尺寸。
        """
        return nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, latent_dim)
        )

    def encode(self, observation: np.ndarray) -> torch.Tensor:
        """将观测编码为潜在状态

        Args:
            observation: 观测数组 (H, W, C) 或 (B, H, W, C)

        Returns:
            latent: 潜在状态张量
        """
        tensor = torch.from_numpy(observation).float().to(self.device)
        if tensor.dim() == 3:
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        elif tensor.dim() == 4:
            tensor = tensor.permute(0, 3, 1, 2)
        return self.encoder(tensor)

    def predict_dynamics(self, latent: torch.Tensor) -> torch.Tensor:
        """预测下一步潜在状态

        Args:
            latent: 当前潜在状态

        Returns:
            predicted_next_latent: 预测的下一步潜在状态
        """
        return self.dynamics_predictor(latent)

    def step(self, observation: np.ndarray, **kwargs) -> Dict:
        """执行一步世界模型更新 — 子类必须覆盖

        Args:
            observation: 当前观测
            **kwargs: 额外参数（如 training 等）

        Returns:
            result dict: 包含 latent_state, next_latent_prediction, processing_time 等
        """
        raise NotImplementedError("子类必须实现 step() 方法")

    def train_step(self, observation_sequence: List[np.ndarray]) -> float:
        """执行一步训练（旧版接口，返回float）

        Args:
            observation_sequence: 观测序列

        Returns:
            average_loss: 平均损失
        """
        self.train()
        self.optimizer.zero_grad()
        if len(observation_sequence) < 2:
            return 0.0

        losses = []
        for i in range(len(observation_sequence) - 1):
            current_latent = self.encode(observation_sequence[i])
            next_latent = self.encode(observation_sequence[i + 1])
            predicted_next = self.predict_dynamics(current_latent)
            dynamics_loss = self.mse_loss(predicted_next, next_latent)
            loss = self._compute_train_loss(
                dynamics_loss, current_latent, observation_sequence[i]
            )
            loss.backward()
            losses.append(loss.item())

        self.optimizer.step()
        return sum(losses) / len(losses) if losses else 0.0

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def train_step_standard(self, batch: dict, global_step: int):
        """[P0-1.5] 标准训练接口（batch, global_step）-> TrainStepResult

        绕过旧版签名包装器，直接返回有grad_fn的loss。
        从batch中提取latent_state/brain_state，计算动力学预测损失。

        Args:
            batch: 包含latent_state/brain_state/hidden_state的字典
            global_step: 全局步数

        Returns:
            TrainStepResult with loss having grad_fn
        """
        from common.L3_0_base.base.trainer.trainable_component import TrainStepResult
        import torch

        latent = batch.get("latent_state")
        if latent is None:
            latent = batch.get("brain_state") or batch.get("hidden_state")
        if latent is None or not isinstance(latent, torch.Tensor):
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )

        if latent.dim() == 1:
            latent = latent.unsqueeze(0)

        # 确保维度匹配
        if latent.size(-1) != self.latent_dim:
            if not hasattr(self, '_wm_input_proj') or                self._wm_input_proj.in_features != latent.size(-1):
                self._wm_input_proj = torch.nn.Linear(
                    latent.size(-1), self.latent_dim, device=latent.device)
            latent = self._wm_input_proj(latent)

        # 动力学预测：latent_t -> latent_{t+1}
        predicted_next = self.predict_dynamics(latent)

        # 自监督目标：平稳性假设
        target = latent.detach() * 0.9 + predicted_next.detach() * 0.1
        dynamics_loss = torch.nn.functional.mse_loss(predicted_next, target)

        # 预测一致性：多次预测应稳定
        predicted_next2 = self.predict_dynamics(predicted_next.detach())
        consistency_loss = torch.nn.functional.mse_loss(
            predicted_next2, predicted_next.detach())

        total_loss = dynamics_loss + 0.1 * consistency_loss

        return TrainStepResult(
            loss=total_loss,
            metrics={
                "dynamics_loss": float(dynamics_loss.item()),
                "consistency_loss": float(consistency_loss.item()),
                "step": float(global_step),
            },
            auxiliary_losses={
                "dynamics": dynamics_loss,
                "consistency": consistency_loss,
            },
        )

    def _compute_train_loss(
        self,
        dynamics_loss: torch.Tensor,
        current_latent: torch.Tensor,
        current_observation: np.ndarray,
    ) -> torch.Tensor:
        """计算训练总损失 — 子类可覆盖以添加重构损失等

        默认只返回 dynamics_loss。
        """
        return dynamics_loss

    def initialize(self, config=None) -> bool:
        """初始化模型"""
        self.eval()
        return True

    def save_checkpoint(self, path: str, extra: Optional[Dict] = None):
        """保存模型检查点"""
        state = {
            'encoder_state_dict': self.encoder.state_dict(),
            'dynamics_predictor_state_dict': self.dynamics_predictor.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load_checkpoint(self, path: str):
        """加载模型检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.dynamics_predictor.load_state_dict(
            checkpoint['dynamics_predictor_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # === 通用便捷方法（向下兼容别名 + 统一状态接口） ===

    def save(self, path: str) -> None:
        """保存模型（save_checkpoint 的简写别名）"""
        self.save_checkpoint(path)

    def load(self, path: str) -> None:
        """加载模型（load_checkpoint 的简写别名）"""
        self.load_checkpoint(path)

    def get_status(self) -> Dict[str, Any]:
        """获取模型状态信息"""
        return {
            'model_type': self.__class__.__name__,
            'latent_dim': self.latent_dim,
            'hidden_dim': self.hidden_dim,
            'device': str(self.device),
            'training': self.training,
        }

    def predict(
        self,
        state: Any,
        action: Any = None,
        horizon: int = 1,
    ) -> 'WorldModelPrediction':
        """预测未来状态（通用接口）

        基于 predict_dynamics 进行多步预测，子类可覆盖以定制行为。

        Args:
            state: 当前状态（np.ndarray 或 WorldModelState）
            action: 动作（可选，当前实现未使用）
            horizon: 预测步数

        Returns:
            WorldModelPrediction: 预测结果
        """
        if isinstance(state, WorldModelState):
            state_vector = state.latent
        else:
            # [P608] 引擎消费时传入的可能是 torch 张量（含 requires_grad），
            # np.asarray 不容 requires_grad → 显式 detach().cpu().numpy()，保持输出语义不变
            if isinstance(state, torch.Tensor):
                state_vector = state.detach().cpu().numpy()
            else:
                state_vector = np.asarray(state)

        # [P608] 引擎路由喂入可能是 (B, D) 2D 张量 → 统一 flatten 成 1D 特征向量，
        # 再由后续 unsqueeze(0) 恢复 batch 维；避免 2D 输入导致 predict_dynamics 维度错配。
        state_vector = np.asarray(state_vector, dtype=np.float32).flatten()
        latent = torch.from_numpy(state_vector).float().to(self.device)
        if latent.dim() == 1:
            latent = latent.unsqueeze(0)

        if horizon == 1:
            predicted_next = self.predict_dynamics(latent)
            next_state = predicted_next.cpu().detach().numpy().squeeze()
            trajectory = None
        else:
            trajectory = []
            current_latent = latent
            for _ in range(horizon):
                current_latent = self.predict_dynamics(current_latent)
                trajectory.append(WorldModelState(
                    latent=current_latent.cpu().detach().numpy().squeeze(),
                ))
            next_state = trajectory[-1].latent

        return WorldModelPrediction(
            next_state=next_state,
            uncertainty=0.1,
            trajectory=trajectory,
        )

    def get_prediction_horizon(self) -> int:
        """[IWorldModel 协议面] 获取预测时间范围（步长）。

        取自配置 ``prediction_horizon``，默认 10。
        """
        return int(getattr(self._config, "prediction_horizon", 10))

    def simulate(self, initial_state: Any, actions: Optional[List[Any]] = None) -> 'WorldModelPrediction':
        """[IWorldModel 协议面] 按动作序列从初始状态推演。

        Args:
            initial_state: 初始状态（np.ndarray / WorldModelState / torch.Tensor）
            actions: 动作序列（可选；当前动力学实现未逐动作消费，逐步预测）

        Returns:
            WorldModelPrediction: 含 trajectory 与末态 next_state
        """
        horizon = len(actions) if actions else self.get_prediction_horizon()
        horizon = max(1, horizon)
        return self.predict(initial_state, horizon=horizon)

    def reset(self) -> None:
        """重置模型状态（基类默认实现）

        重置性能跟踪器。具备额外内部状态（如能量历史、轨迹缓存、
        认知组件状态）的子类应覆盖此方法并在末尾调用 super().reset()。
        """
        self._performance = ModelPerformance()

    @property
    def config(self) -> 'WorldModelConfig':
        """获取模型配置"""
        return self._config

    @property
    def performance(self) -> 'ModelPerformance':
        """获取性能指标"""
        return self._performance


# ═══════════════════════════════════════════════════════
# 世界模型组件接口（2026-08-14 自 L4 world_model/core/interface.py 下沉）
# 原 L4 注释自认"后续可考虑提炼到 foundation"——现按规则 C 统一到 L3。
# L4 interface.py 保留 re-export 桥接壳向后兼容。
# ═══════════════════════════════════════════════════════
    # ==================================================================
    # P179 标准TrainableComponent接口适配
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "world_model_core"

    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception:
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self) -> bool:
        """是否可训练"""
        return True

    def _zero_grad_loss(self) -> torch.Tensor:
        """构造一个带 grad_fn 的零损失（P0-2 无输入兜底路径用）。

        叶子 ``torch.tensor(0.0, requires_grad=True)`` 的 grad_fn 为 None，
        不合规；这里取首个浮点参数构造 ``sum()*0.0``，数值为零但保留计算图，
        引擎 ``total_loss()/backward`` 链路可安全消费。
        """
        for p in self.parameters():
            if p.dtype.is_floating_point:
                return p.sum() * 0.0
        return torch.zeros((), requires_grad=True)

    def train_step(self, batch: dict, global_step: int):
        """标准训练步：动力学预测损失 + 预测一致性损失

        [P0-2/P373] 返回 ``TrainStepResult``（loss 带 grad_fn，含 metrics/
        auxiliary_losses），不再返回 ``(loss, metrics)`` 元组——引擎以
        ``result.total_loss()`` 消费（whole_brain_component_mixin.py:817 /
        brain_buffer_mixin.py:194），元组会触发
        ``'tuple' object has no attribute 'total_loss'`` 被 ERROR 吞掉，
        探针表现为 none_result 计数。

        Args:
            batch: 包含latent_state或brain_state
            global_step: 全局步数

        Returns:
            TrainStepResult
        """
        from common.L1_0_definitions.trainer_types import TrainStepResult
        latent = batch.get("latent_state")
        if latent is None:
            latent = batch.get("brain_state")
        if latent is None:
            latent = batch.get("hidden_state")
        if latent is None:
            return TrainStepResult(
                loss=self._zero_grad_loss(),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )
        if latent.dim() == 1:
            latent = latent.unsqueeze(0)
        # 维度匹配
        if latent.size(-1) != self.latent_dim:
            if not hasattr(self, '_wm_input_proj') or self._wm_input_proj.in_features != latent.size(-1):
                self._wm_input_proj = torch.nn.Linear(latent.size(-1), self.latent_dim, device=latent.device)
            latent = self._wm_input_proj(latent)
        # 动力学预测
        predicted_next = self.predict_dynamics(latent)
        # 自监督目标：平稳性假设
        target = latent.detach() * 0.9 + predicted_next.detach() * 0.1
        dynamics_loss = torch.nn.functional.mse_loss(predicted_next, target)
        # 多步预测一致性
        predicted_next2 = self.predict_dynamics(predicted_next.detach())
        consistency_loss = torch.nn.functional.mse_loss(predicted_next2, predicted_next.detach())
        total_loss = dynamics_loss + 0.1 * consistency_loss
        metrics = {
            "dynamics_loss": float(dynamics_loss.item()),
            "consistency_loss": float(consistency_loss.item()),
            "latent_dim": float(self.latent_dim),
            "status": "trained",
        }
        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "dynamics": dynamics_loss,
                "consistency": consistency_loss,
            },
        )

class IPerceptionComponent(ABC, BaseModule):
    """感知组件接口"""

    @abstractmethod
    def process(self, observation: np.ndarray) -> np.ndarray:
        """处理观测数据"""

    @abstractmethod
    def reset(self) -> None:
        """重置组件状态"""


class IPhysicsComponent(ABC, BaseModule):
    """物理组件接口"""

    @abstractmethod
    def step(self, state: np.ndarray, action: Optional[np.ndarray] = None) -> np.ndarray:
        """执行物理模拟步进"""

    @abstractmethod
    def reset(self) -> None:
        """重置物理状态"""

    @abstractmethod
    def get_state_dim(self) -> int:
        """获取状态维度"""


class ICognitiveComponent(ABC, BaseModule):
    """认知组件接口"""

    @abstractmethod
    def predict(self, state: np.ndarray, horizon: int = 1) -> np.ndarray:
        """预测未来状态"""

    @abstractmethod
    def update(self, state: np.ndarray) -> None:
        """更新认知状态"""

    @abstractmethod
    def reset(self) -> None:
        """重置认知状态"""


class IAlignmentComponent(ABC, BaseModule):
    """对齐组件接口"""

    @abstractmethod
    def align(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """对齐多个模型的预测"""

    @abstractmethod
    def compute_consistency(self, predictions: Dict[str, np.ndarray]) -> float:
        """计算预测的一致性分数"""

    @abstractmethod
    def reset(self) -> None:
        """重置对齐状态"""


__all__ = [
    'AlgorithmType',
    'WorldModelConfig',
    'WorldModelState',
    'WorldModelObservation',
    'WorldModelPrediction',
    'WorldModelTrainingResult',
    'ModelPerformance',
    'ModelStateAlignment',
    'AbstractWorldModel',
    'BaseWorldModel',
    'IPerceptionComponent',
    'IPhysicsComponent',
    'ICognitiveComponent',
    'IAlignmentComponent',
]
