# -*- coding: utf-8 -*-
"""杨立昆 JEPA 世界模型 — lecun.world.model（config-first 适配器）

定位（P443 修复）：`world_model/models/__init__.py` 引用本模块
（`from .lecun.world.model import LecunWorldModel, JEPAWorldModel`），但本文件
此前缺失，导致 `WorldModelFactoryWorldModel` 注册 "lecun"/"jepa" 时导入失败，
打印"世界模型默认注册失败"，factory 无法创建这两类模型。

修复方案（P326 查重，复用现有实现，不重复造轮子）：
  项目实际的杨立昆 JEPA 实现是 `HierarchicalJEPAWorldModel`
  （`common.L4_1_models.cognitive.jepa.world_model.hierarchical.world.model`），
  已含 JEPA 编码器/分层预测器/能量模型/认知矩阵集成，且已接入统一训练。
  本模块将其作为 `LecunWorldModel`/`JEPAWorldModel` 的**config-first 适配器**
  （同一思想两种命名：杨立昆/LeCun = JEPA）。

适配：factory 以 `model_class(config)` 调用（config 为 WorldModelConfig）。
  `HierarchicalJEPAWorldModel.__init__` 期望 `JEPAConfig`，故适配器将
  WorldModelConfig 的 `latent_dim` → JEPAConfig.visual_dim、
  `action_dim` → JEPAConfig.action_dim，再构造 JEPA 模型。

约束：P145 合规（薄壳适配器，非独立模块/训练器）；config-first 调用约定。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L4_1_models.cognitive.jepa.world_model.hierarchical.world.model import (
    HierarchicalJEPAWorldModel,
)
from common.L4_1_models.cognitive.jepa.world_model.jepa_config import JEPAConfig

logger = logging.getLogger("LecunWorldModel")


def _build_jepa_config(config: Optional[Any] = None,
                       kwargs: Optional[Dict[str, Any]] = None) -> JEPAConfig:
    """把 WorldModelConfig（或 kwargs）映射为 JEPAConfig

    WorldModelConfig.latent_dim → JEPAConfig.visual_dim
    WorldModelConfig.action_dim → JEPAConfig.action_dim
    kwargs 直接透传覆盖 JEPAConfig 字段。
    """
    kw = dict(kwargs or {})
    if config is not None:
        # 统一读字段（兼容 dataclass / dict）
        fields = {}
        if isinstance(config, dict):
            fields = dict(config)
        elif hasattr(config, "__dict__"):
            fields = {k: v for k, v in vars(config).items()
                      if not k.startswith("_")}
        # 维度映射：WorldModelConfig 的 latent_dim → visual_dim
        if "visual_dim" not in kw:
            vd = fields.get("visual_dim", fields.get("latent_dim"))
            if vd is not None:
                kw.setdefault("visual_dim", int(vd))
        if "action_dim" not in kw and fields.get("action_dim") is not None:
            kw.setdefault("action_dim", int(fields["action_dim"]))
    # 其余显式 kwargs 透传
    return JEPAConfig(**kw)


def LecunWorldModel(config: Optional[Any] = None, **kwargs):
    """杨立昆世界模型 config-first 适配器 → HierarchicalJEPAWorldModel"""
    jc = _build_jepa_config(config, kwargs)
    return HierarchicalJEPAWorldModel(config=jc)


def JEPAWorldModel(config: Optional[Any] = None, **kwargs):
    """JEPA 世界模型 config-first 适配器 → HierarchicalJEPAWorldModel"""
    return LecunWorldModel(config, **kwargs)


__all__ = ["LecunWorldModel", "JEPAWorldModel", "HierarchicalJEPAWorldModel",
           "JEPAConfig"]
