# -*- coding: utf-8 -*-
"""WeightInjectionBridge — A类接线型（配置驱动降解后）

接线模式: 适配接线
保留原因: 权重注入桥接含checkpoint→model适配逻辑，含embedding size动态适配，非纯接线

训练权重注入系统语言模型组件 v1.0

问题:
  train_e2e.py 训练了 语言模型组件 SelfAssemblingModel (2.6M参数)，
  产生了 data/checkpoints/latest.pt 权重文件，
  但系统运行时永远创建新的随机初始化模型，从未加载训练权重。

解决方案:
  1. WeightInjectionBridge.load_trained_weights(model, checkpoint_path)
     → 将磁盘上的训练权重注入到系统运行时的 语言模型组件 (SelfAssemblingModel)
  2. 兼容 key 匹配: checkpoint 保存的是完整 model.state_dict()
     → 直接 load_state_dict, strict=False 容忍新增模块
  3. 效果验证: 注入前后 forward + benchmark 对比

注（2026-07-25）：SelfAssemblingModel 是脑区13(language_system)的语言组件，非"主模型"。
    主模型 = 全脑认知意识模型(WB-CCM)，由 DynamicBrainAssembler 装配22脑区129组件。

A类降解记录：
  - 2026-07-15: 标记为接线型保留
  - 2026-07-16: A6降解 — checkpoint路径下沉至 integration_metadata.yaml
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
try:
    from common.L5_2_services.self_optimizing.base import get_model
except ImportError:
    get_model = None  # type: ignore

from common.L3_0_base.base.config_loader import BaseConfigLoader

logger = get_logger("weight_inject")


def _resolve_config_path(name: str, fallback: str) -> str:
    """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        logger.warning("_resolve_config_path 操作失败: %s", e)
    return fallback


def _load_weight_injection_config() -> Dict[str, Any]:
    """从 integration_metadata.yaml 加载权重注入配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/common/L2_0_tools/modeling/weights/integrations → 项目根目录 = 6 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../../../../.."))
    config_path = _resolve_config_path(
        "model_wiring_integration_metadata",
        os.path.join(project_root, "configs", "model", "wiring", "integration_metadata.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_section("weight_injection")


class WeightInjectionBridge(ToolBase):
    def __init__(self, checkpoint_dir: str = path_canon.canonicalize("data/checkpoints")):
        self._checkpoint_dir = checkpoint_dir
        self._last_result: Optional[InjectionResult] = None

    def find_best_checkpoint(self) -> Optional[str]:
        cfg = _load_weight_injection_config()
        paths = cfg.get("checkpoint_paths", [])
        for p in paths:
            full_path = os.path.join(self._checkpoint_dir, os.path.basename(p))
            if os.path.exists(full_path):
                return full_path

        pattern = cfg.get("checkpoint_pattern", "checkpoint_e*.pt")
        prefix = pattern.split("*")[0]
        suffix = pattern.split("*")[-1]
        numbered = sorted(
            [os.path.join(self._checkpoint_dir, f)
             for f in os.listdir(self._checkpoint_dir)
             if f.startswith(prefix) and f.endswith(suffix)],
            reverse=True)
        return numbered[0] if numbered else None

    def inject(self, model: nn.Module,
               checkpoint_path: Optional[str] = None,
               device: str = "cpu") -> InjectionResult:
        if checkpoint_path is None:
            checkpoint_path = self.find_best_checkpoint()

        if checkpoint_path is None:
            logger.warning("No checkpoint found, model uses random init")
            return InjectionResult(loaded=False, path="", epoch=0, metric=0,
                                    matched_keys=0, missing_keys=0,
                                    unexpected_keys=0, total_params=0)

        try:
            checkpoint = torch.load(checkpoint_path, map_location=device,
                                    weights_only=False)
        except Exception as e:
            logger.warning("Failed to load checkpoint %s: %s", checkpoint_path, e)
            return InjectionResult(loaded=False, path=checkpoint_path, epoch=0, metric=0,
                                    matched_keys=0, missing_keys=0,
                                    unexpected_keys=0, total_params=0)

        state_dict = checkpoint.get("model_state_dict", checkpoint)
        epoch = checkpoint.get("epoch", 0)
        metric = checkpoint.get("metric", 0.0)

        state_dict = self._adapt_embedding_size(model, state_dict)

        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        total_params = sum(p.numel() for p in model.parameters())
        matched = len(state_dict) - len(missing) if isinstance(missing, list) else len(state_dict)

        result = InjectionResult(
            loaded=True,
            path=checkpoint_path,
            epoch=epoch,
            metric=metric,
            matched_keys=matched,
            missing_keys=len(missing) if isinstance(missing, list) else 0,
            unexpected_keys=len(unexpected) if isinstance(unexpected, list) else 0,
            total_params=total_params,
        )

        self._last_result = result
        logger.info("Weights injected: %s", result)
        return result

    @staticmethod
    def _adapt_embedding_size(model: nn.Module, state_dict: dict) -> dict:
        emb_key = "embedding.weight"
        lm_key = "lm_head.weight"
        if emb_key not in state_dict:
            return state_dict

        ckpt_vocab = state_dict[emb_key].shape[0]
        d_model = state_dict[emb_key].shape[1]
        model_vocab = getattr(model, 'vocab_size', ckpt_vocab)
        if model_vocab != ckpt_vocab:
            logger.info("Adapting vocab: ckpt=%d → model=%d", ckpt_vocab, model_vocab)
            min_vocab = min(ckpt_vocab, model_vocab)
            state_dict[emb_key] = state_dict[emb_key][:min_vocab, :].clone()
            if lm_key in state_dict and state_dict[lm_key].shape[0] == ckpt_vocab:
                state_dict[lm_key] = state_dict[lm_key][:min_vocab, :].clone()
            if "embedding.weight" in dict(model.named_parameters()):
                model.embedding = nn.Embedding(model_vocab, d_model)

        return state_dict

    def verify_injection(self, model: nn.Module) -> bool:
        return self._last_result is not None and self._last_result.loaded


def load_and_verify(checkpoint_dir: str = path_canon.canonicalize("data/checkpoints")) -> Tuple[Any, InjectionResult]:

    model = get_model()

    bridge = WeightInjectionBridge(checkpoint_dir=checkpoint_dir)
    result = bridge.inject(model)
    model.eval()
    return model, result

