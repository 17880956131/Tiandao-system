# -*- coding: utf-8 -*-
"""
⚠ DEPRECATED — TiandaoCoreModel 兼容导入层（仅供历史脚本使用）

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity
  TiandaoCoreModel 是已废弃的历史名称。历史上指代语言区组件（脑区13），
  文件 tiandao_core_model.py 已从项目中删除。

  本文件仅作为兼容层存在，防止 16 个历史脚本（scripts/、scripts/archive/）
  导入崩溃。所有导入重定向到 SelfAssemblingModel。

  正确用法:
    - 新代码: from whole_brain import BrainSoul  →  BrainSoul.think()
    - 需要 SelfAssemblingModel: from common.L4_0_engines.modeling import SelfAssemblingModel
    - 历史兼容: from common.L4_1_models.transformer.tiandao_core_model import TiandaoCoreModel（已弃用）

  主模型 = WB-CCM（全脑认知意识模型），入口 BrainSoul.think()。
  TiandaoCoreModel ≠ WB-CCM，前者仅是后者的一个子组件（语言区）。
"""
import logging
from common.L1_0_definitions.brand import get_logger
import warnings

_logger = get_logger("deprecated")

warnings.warn(
    "TiandaoCoreModel is DEPRECATED. Use BrainSoul.think() (from whole_brain) instead. "
    "See configs/common/registries/alias_registry.yaml §system_identity",
    DeprecationWarning,
    stacklevel=2,
)

# ── 重定向到正确位置 ──
from common.L4_0_engines.modeling import SelfAssemblingModel as TiandaoCoreModel  # noqa: F401

__all__ = ["TiandaoCoreModel"]
