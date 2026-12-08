# -*- coding: utf-8 -*-
"""
模型配置类型定义
"""
from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass
class ModelConfig:
    model_id: str
    module_path: str
    class_name: str
    version: str
    description: str
    architecture: Dict[str, Any]
    parameters: Dict[str, Any]
    weights: Dict[str, Any]
    dependencies: list
    metadata: Dict[str, Any] = None
    d_k: 'Any' = None
    d_model: 'Any' = None
    lambda_intent: 'Any' = None
    model_type: 'Any' = None
    num_heads: 'Any' = None
    use_entropy: 'Any' = None
    weight_strategy: 'Any' = None
    name: 'Any' = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelConfig':
        return cls(
            model_id=data.get('model_id', ''),
            module_path=data.get('module_path', ''),
            class_name=data.get('class_name', ''),
            version=data.get('version', '1.0.0'),
            description=data.get('description', ''),
            architecture=data.get('architecture', {}),
            parameters=data.get('parameters', {}),
            weights=data.get('weights', {}),
            dependencies=data.get('dependencies', []),
            metadata=data.get('metadata', {})
        )
