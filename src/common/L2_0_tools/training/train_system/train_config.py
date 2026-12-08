# -*- coding: utf-8 -*-
"""
训练配置模块

支持配置化训练参数，无需修改代码即可调整训练行为
"""

import os
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


@dataclass
class DatasetConfig:
    """数据集配置"""
    name: str = ""
    path: str = ""
    file_patterns: List[str] = field(default_factory=lambda: ["*.jsonl", "*.parquet"])
    batch_size: int = 32
    max_samples: Optional[int] = None
    enabled: bool = True


from common.L3_0_base.models_base.model._types import ModelConfig


@dataclass
class TrainingParams:
    """训练参数"""
    epochs: int = 10
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5
    batch_size: int = 32
    validation_split: float = 0.1
    shuffle: bool = True
    device: str = "auto"  # auto, cpu, cuda


@dataclass
class SaveConfig:
    """保存配置"""
    checkpoint_dir: str = path_canon.canonicalize("data/checkpoints")
    model_dir: str = path_canon.canonicalize("data/weights")
    stats_dir: str = "data/training_stats"
    save_interval: int = 1  # 每N个epoch保存一次
    keep_checkpoints: int = 5  # 保留最近N个检查点
    save_best_only: bool = True


@dataclass
class MonitorConfig:
    """监控配置"""
    enable_logging: bool = True
    enable_metrics: bool = True
    log_interval: int = 10  # 每N个batch打印一次日志
    tensorboard_enabled: bool = False
    wandb_enabled: bool = False


@dataclass
class TrainConfig:
    """完整训练配置"""
    name: str = "default_training"
    description: str = ""
    datasets: List[DatasetConfig] = field(default_factory=list)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingParams = field(default_factory=TrainingParams)
    save: SaveConfig = field(default_factory=SaveConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    
    @classmethod
    def from_file(cls, config_path: str) -> 'TrainConfig':
        """从JSON文件加载配置"""
        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return cls(
            name=data.get('name', 'default_training'),
            description=data.get('description', ''),
            datasets=[DatasetConfig(**ds) for ds in data.get('datasets', [])],
            model=ModelConfig(**data.get('model', {})),
            training=TrainingParams(**data.get('training', {})),
            save=SaveConfig(**data.get('save', {})),
            monitor=MonitorConfig(**data.get('monitor', {}))
        )
    
    def to_file(self, config_path: str):
        """保存配置到JSON文件"""
        data = {
            'name': self.name,
            'description': self.description,
            'datasets': [{'name': ds.name, 'path': ds.path, 'file_patterns': ds.file_patterns,
                         'batch_size': ds.batch_size, 'max_samples': ds.max_samples,
                         'enabled': ds.enabled} for ds in self.datasets],
            'model': {
                'model_type': self.model.model_type,
                'd_model': self.model.d_model,
                'd_k': self.model.d_k,
                'num_heads': self.model.num_heads,
                'lambda_intent': self.model.lambda_intent,
                'use_entropy': self.model.use_entropy,
                'weight_strategy': self.model.weight_strategy
            },
            'training': {
                'epochs': self.training.epochs,
                'learning_rate': self.training.learning_rate,
                'weight_decay': self.training.weight_decay,
                'batch_size': self.training.batch_size,
                'validation_split': self.training.validation_split,
                'shuffle': self.training.shuffle,
                'device': self.training.device
            },
            'save': {
                'checkpoint_dir': self.save.checkpoint_dir,
                'model_dir': self.save.model_dir,
                'stats_dir': self.save.stats_dir,
                'save_interval': self.save.save_interval,
                'keep_checkpoints': self.save.keep_checkpoints,
                'save_best_only': self.save.save_best_only
            },
            'monitor': {
                'enable_logging': self.monitor.enable_logging,
                'enable_metrics': self.monitor.enable_metrics,
                'log_interval': self.monitor.log_interval,
                'tensorboard_enabled': self.monitor.tensorboard_enabled,
                'wandb_enabled': self.monitor.wandb_enabled
            }
        }
        
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def add_dataset(self, name: str, path: str, **kwargs):
        """添加数据集配置"""
        self.datasets.append(DatasetConfig(name=name, path=path, **kwargs))
    
    def validate(self) -> List[str]:
        """验证配置"""
        errors = []
        
        if not self.datasets:
            errors.append("至少需要配置一个数据集")
        
        for ds in self.datasets:
            if not ds.path or not os.path.exists(ds.path):
                errors.append(f"数据集 {ds.name} 的路径不存在: {ds.path}")
        
        if self.training.epochs <= 0:
            errors.append("训练周期必须大于0")
        
        if self.training.learning_rate <= 0:
            errors.append("学习率必须大于0")
        
        return errors
