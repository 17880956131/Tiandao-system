# -*- coding: utf-8 -*-
"""EndToEndTrainingPipeline 配置加载器 — A类接线型（配置驱动注册）

接线元数据来源: configs/model/layers/layer5_engines.yaml
执行逻辑: common.L2_0_tools.training.e2e.pipeline.loader.load_e2e_pipeline

A类降解记录：
  - 2026-07-15: 标记为配置驱动注册，接线逻辑已配置化
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict

import yaml


logger = logging.getLogger("E2EPipelineConfig")
_log = logging.getLogger(__name__)


def _dynamic_import_class(python_path: str, class_name: str):
    try:
        module = importlib.import_module(python_path)
        cls = getattr(module, class_name, None)
        if cls is None:
            logger.warning("[动态导入] %s.%s 存在但无该属性",
                           python_path, class_name)
        return cls
    except Exception as exc:
        logger.warning("[动态导入] %s.%s 失败: %s",
                       python_path, class_name, exc)
        return None


def _get_default_pipeline_config_path() -> str:
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("layer5_engines", required=False)
        if routed and os.path.exists(routed):
            return os.path.normpath(routed)
    except Exception as e:
        logger.warning("_get_default_pipeline_config_path 操作失败: %s", e)
    base = os.path.dirname(__file__)
    candidates = [
        os.path.join(base, "..", "..", "..", "..", "..", "..",
                     "configs", "model", "layers", "layer5_engines.yaml"),
        "configs/model/layers/layer5_engines.yaml",
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.normpath(path)
    return candidates[0]


def load_e2e_pipeline(config_path: str = None,
                      pipeline_name: str = "end_to_end_training",
                      device: str = "cpu") -> "EndToEndTrainingPipeline":
    """
    从配置文件加载端到端训练管道

    参数:
        config_path: 配置文件路径，默认 configs/model/layers/layer5_engines.yaml
        pipeline_name: 管道名称，默认 end_to_end_training
        device: 运行设备

    返回:
        已配置好的 EndToEndTrainingPipeline 实例
    """
    try:
        from common.L4_0_engines.infra.training.end_to_end.pipeline import (
            EndToEndTrainingPipeline,
        )
    except ImportError:
        logger.error("EndToEndTrainingPipeline 不可用，无法加载管道")
        return None

    if config_path is None:
        config_path = _get_default_pipeline_config_path()

    with open(config_path, "r", encoding="utf-8") as f:
        full_config = yaml.safe_load(f) or {}

    pipelines = full_config.get("pipelines", {})
    pipeline_config = pipelines.get(pipeline_name)

    if not pipeline_config:
        logger.error("[配置加载] 未找到管道: %s", pipeline_name)
        return EndToEndTrainingPipeline(device=device)

    return _build_from_config(pipeline_config, device)


def _build_from_config(pipeline_config: Dict[str, Any],
                       device: str = "cpu") -> "EndToEndTrainingPipeline":
    import torch

    try:
        from common.L4_0_engines.infra.training.end_to_end.pipeline import (
            EndToEndTrainingPipeline,
        )
    except ImportError:
        logger.error("EndToEndTrainingPipeline 不可用，无法构建管道")
        return None

    pipeline = EndToEndTrainingPipeline(device=device)
    stages = pipeline_config.get("stages", [])
    connections = pipeline_config.get("connections", [])
    training_config = pipeline_config.get("training_config", {})

    for stage in stages:
        stage_type = stage.get("stage_type", "middle_ware")
        for comp in stage.get("components", []):
            module_id = comp.get("module", "")
            python_path = comp.get("python_path", "")
            class_name = comp.get("class_name", "")
            args = comp.get("args", {})
            trainable = comp.get("trainable", True)
            lr_scale = comp.get("lr_scale", 1.0)
            is_main_model = comp.get("is_main_model", False)
            enabled = comp.get("enabled", True)

            if not module_id:
                continue

            if not python_path or not class_name:
                logger.warning("[配置加载] %s 缺少 python_path/class_name",
                               module_id)
                continue

            cls = _dynamic_import_class(python_path, class_name)
            if cls is None:
                logger.warning("[配置加载] 无法导入 %s.%s，跳过 %s",
                               python_path, class_name, module_id)
                continue

            try:
                instance = cls(**args) if args else cls()
            except Exception as exc:
                logger.warning("[配置加载] 实例化 %s 失败: %s，跳过",
                               module_id, exc)
                continue

            register = {
                "front_end": pipeline.register_front_end,
                "middle_ware": pipeline.register_middle_ware,
                "back_end": lambda mid, inst, t=trainable, s=lr_scale,
                    m=is_main_model: pipeline.register_back_end(
                        mid, inst, trainable=t, lr_scale=s,
                        is_main_model=m),
            }.get(stage_type)

            if register:
                register(module_id, instance)

            pm = pipeline.get_module(module_id)
            if pm:
                pm.enabled = enabled

    opt_kind = training_config.get("optimizer", "AdamW")
    base_lr = training_config.get("base_lr", 0.001)
    weight_decay = training_config.get("weight_decay", 0.0001)
    betas = training_config.get("betas", (0.9, 0.999))

    pipeline.build_optimizer(
        lr=base_lr, weight_decay=weight_decay,
        betas=tuple(betas) if isinstance(betas, list) else betas)

    logger.info("[配置加载] front=%d middle=%d back=%d",
                len(pipeline.front_end), len(pipeline.middle_ware),
                len(pipeline.back_end))
    return pipeline
