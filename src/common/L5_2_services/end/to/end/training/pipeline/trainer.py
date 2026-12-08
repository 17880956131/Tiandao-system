# -*- coding: utf-8 -*-
"""
端到端训练管道 — 训练器/配置加载器子模块

职责:
  - 从 YAML 配置文件加载 end_to_end_training 管道
  - 动态 import 组件类并注册到 EndToEndTrainingPipeline 实例
  - 提供 load_e2e_pipeline 便捷函数

依赖:
  - end_to_end_training_pipeline_core: EndToEndTrainingPipeline 主类
  - end_to_end_training_pipeline_types: 类型定义
  - PyYAML (可选)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import importlib
import logging
import os
from typing import Any, Dict

from common.L4_0_engines.infra.training.end_to_end.pipeline import (
    EndToEndTrainingPipeline,
)

logger = logging.getLogger("EndToEndTrainingPipeline.Trainer")

__all__ = [
    "EndToEndTrainingPipelineConfigLoader",
    "load_e2e_pipeline",
]


def _dynamic_import_class(python_path: str, class_name: str):
    """动态导入指定 python_path.class_name,失败返回 None"""
    try:
        module = importlib.import_module(python_path)
        cls = getattr(module, class_name, None)
        if cls is None:
            logger.warning("[动态导入] %s.%s 存在但无该属性", python_path, class_name)
        return cls
    except Exception as exc:
        logger.warning("[动态导入] %s.%s 失败: %s (%s)", python_path, class_name,
                       type(exc).__name__, exc)
        return None


def _get_default_pipeline_config_path() -> str:
    """获取默认的管道配置文件路径,按优先级查找"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("layer5_engines", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        logger.warning("_get_default_pipeline_config_path 操作失败: %s", e)
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..",
                     "configs", "model", "layers", "layer5_engines.yaml"),
        "configs/model/layers/layer5_engines.yaml",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return possible_paths[0]


from common.L4_0_engines.infra.training.end_to_end.pipeline import EndToEndTrainingPipelineConfigLoader


def load_e2e_pipeline(config_path: str = None) -> EndToEndTrainingPipeline:
    """便捷函数: 从 configs/model/layers/layer5_engines.yaml 加载 end_to_end_training 管道"""
    return EndToEndTrainingPipelineConfigLoader.load(config_path)
