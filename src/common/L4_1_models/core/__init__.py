# -*- coding: utf-8 -*-
"""
models.core - 天道核心训练栈（核心训练栈由三个组件组成:

  1. SelfAssemblingModel - 语言模型组件（脑区13 language_system，硬件自适应动态装配）
  2. AlignFC - 特征对齐全连接层（维度标准化）
  3. FusionWeight - 动态多模态融合权重计算器

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity

  ⚠ TiandaoCoreModel 已删除（文件不存在）。此处的 __getattr__ 仅做兼容重定向:
     TiandaoCoreModel → SelfAssemblingModel（来自 common.L4_0_engines.modeling）

  正确导入方式:
    - SelfAssemblingModel: from common.L4_0_engines.modeling import SelfAssemblingModel
    - 全脑模型(WB-CCM):  from whole_brain import BrainSoul  →  BrainSoul.think()
    - 主系统(TiandaoSystem): from common.L5_1_system.tiandao_system import TiandaoSystem

  主模型 = WB-CCM（全脑认知意识模型），上述组件都是全脑的组成部分。
  所有组件通过配置驱动方式挂载: _system_mount.yaml 注册。
"""

import logging
from common.L1_0_definitions.brand import get_logger

_logger = logging.getLogger("systems.common.L5_0_core")

# 对齐全连接层（多模态特征维度对齐）
from common.L4_1_models.core.align_fc import (
    AlignFC, AlignFCConfig, get_align_fc, reset_align_fc,
)

# 融合权重计算器（动态权重计算）
from common.L4_1_models.core.fusion_weight import (
    FusionWeight, FusionWeightConfig,
    get_fusion_weight, reset_fusion_weight,
)

__all__ = [
    "TiandaoCoreModel", "get_tiandao_core_model", "reset_tiandao_core_model",
    "AlignFC", "AlignFCConfig", "get_align_fc", "reset_align_fc",
    "FusionWeight", "FusionWeightConfig", "get_fusion_weight", "reset_fusion_weight",
]


def __getattr__(name):
    if name == "TiandaoCoreModel":
        from common.L4_0_engines.modeling import (
            SelfAssemblingModel,
        )
        _logger.debug("TiandaoCoreModel 已重定向到 SelfAssemblingModel")
        return SelfAssemblingModel
    if name == "get_tiandao_core_model":
        try:
            from common.L5_2_services.self_optimizing.base import get_model
        except ImportError as e:
            _logger.debug("__getattr__ 执行失败: %s", e)
            get_model = None
        return get_model
    if name == "reset_tiandao_core_model":
        def _reset():
            import logging
            logger = get_logger("core")
            logger.info("重置 Tiandao 核心模型状态")
            import sys
            mod = sys.modules.get("common.L4_1_models.core")
            if mod is not None:
                for attr in list(getattr(mod, "__dict__", {})):
                    if attr.startswith("_cached_"):
                        setattr(mod, attr, None)
                        logger.debug("已清除缓存: %s", attr)
        return _reset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
