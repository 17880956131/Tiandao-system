# -*- coding: utf-8 -*-
"""天道高效扩散推理引擎 — Sana (NVlabs/MIT HAN Lab)

参考 Sana (ICLR 2025 Oral, ICCV 2025 Highlight) 核心架构:
  1. LiteLA 线性注意力 (O(N) 替代 O(N²))
  2. Flow Matching 采样 (predict_flow_v + linear_flow schedule)
  3. GLUMBConv FFN (门控线性单元 + 深度可分离卷积)
  4. adaLN-Single 调制 (单表共享调制参数)
  5. CHI Prompt 增强 (上下文感知分层指令)
  6. 3D RoPE (Flux风格多轴旋转)

目录结构 (金字塔沉积):
  engine_core.py    核心模式整合引擎 (SanaPatternsEngine)
  optimizer.py      自检与辅助函数 (run_self_test)
  integration.py    Sana 模式集成 (工具注册)
  world/            光流体世界模型 Sana 优化引擎
    opt/
      world.py      五大优化组件 (FlowMatchingPredictor 等)
      optimizer.py  世界模型终极优化集成器 (SanaWorldModelOptimizer)

类型定义位于 L1 层:
  foundation.L1_0_definitions.types.sana.engine_types
  (LinearAttentionLite / FlowMatchSampler / GLUMBConvBlock /
   AdaLNSingleModulator / PromptEnhancer / MultiAxisRoPE)
"""

from __future__ import annotations

__all__ = [
    # 核心引擎
    "SanaPatternsEngine",
    "get_sana_engine",
    # 自检
    "run_self_test",
]

# 懒加载注册表 — 按需导入，避免启动时全量加载
_LAZY_MAP = {
    "SanaPatternsEngine": ".engine_core",
    "get_sana_engine":    ".engine_core",
    "run_self_test":      ".optimizer",
}


def __getattr__(name: str):
    """懒加载子模块公开符号 — 首次访问时动态导入并缓存"""
    if name in _LAZY_MAP:
        import importlib
        mod = importlib.import_module(_LAZY_MAP[name], __name__)
        if hasattr(mod, name):
            globals()[name] = getattr(mod, name)
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_MAP.keys()))
