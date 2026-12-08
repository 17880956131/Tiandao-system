"""
[P344] 训练相关纯数据结构

从L4层的训练策略Mixin中提炼出来的纯数据结构，
下沉到L1层定义层，供所有层共享使用。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


@dataclass
class TrainingStepResult:
    """训练步结果（纯数据结构）"""
    loss: float = 0.0
    phase: str = ""
    step: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    components: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class ReplayBufferStats:
    """回放缓冲区统计（纯数据结构）"""
    buffer_size: int = 0
    buffer_capacity: int = 0
    visual_samples: int = 0
    audio_samples: int = 0
    tactile_samples: int = 0
    language_samples: int = 0


@dataclass
class GenerationalStats:
    """世代训练统计（纯数据结构）"""
    current_generation: int = 0
    stack_size: int = 0
    task_loss: float = 0.0
    consistency_loss: float = 0.0
    diversity_loss: float = 0.0
    ewc_loss: float = 0.0


@dataclass
class QuantizationStats:
    """量化压缩统计（纯数据结构）"""
    quantization_level: int = 0
    sparsity_ratio: float = 0.0
    prune_ratio: float = 0.0
    compression_ratio: float = 1.0
    inference_mode: bool = False


@dataclass
class TrainInferLoopStats:
    """训练推理循环统计（纯数据结构）"""
    cycles_completed: int = 0
    total_frames_collected: int = 0
    total_train_steps: int = 0
    losses: List[float] = field(default_factory=list)
    final_loss: Optional[float] = None
    initial_loss: Optional[float] = None
    loss_change_pct: Optional[float] = None
    buffer_stats: Optional[ReplayBufferStats] = None
    error: Optional[str] = None


@dataclass
class MTPLossStats:
    """MTP损失统计（纯数据结构）"""
    loss_weight: float = 0.0
    num_draft_tokens: int = 0
    head_registered: bool = False
    total_loss: float = 0.0
