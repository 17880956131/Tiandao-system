# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from typing import Dict, List


_DEFAULT_MODALITIES = ["vision", "language", "audio", "sensor"]


@dataclass
class FusionWeightConfig:
    modalities: List[str] = field(default_factory=lambda: _DEFAULT_MODALITIES.copy())
    fusion_method: str = "weighted_sum"
    feature_dim: int = 256
    hidden_dim: int = 128
    trainable_fusion: bool = True
    use_learnable_weights: bool = True
    use_temperature_scaling: bool = True
    init_temperature: float = 1.0
    use_confidence_gating: bool = False
    use_batch_norm: bool = False
    residual_connection: bool = True
    layer_norm_after_fusion: bool = True
    dropout: float = 0.1
    init_scale: float = 1.0
    gating: str = "sigmoid"
    extra: Dict = field(default_factory=dict)


@dataclass
class AlignFCConfig:
    input_dim: int = 256
    hidden_dim: int = 128
    output_dim: int = 256
    dropout: float = 0.1
    use_layer_norm: bool = True
    use_residual: bool = True
    activation: str = "gelu"
