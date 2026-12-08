# -*- coding: utf-8 -*-
"""扩散模型子包 — diffusion_model_bridge + local_diffusion_engine。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "DiffusionModelBridge": ".diffusion_model_bridge:DiffusionModelBridge",
    "DiffusionModelConfig": ".diffusion_model_bridge:DiffusionModelConfig",
    "DiffusionModelType": ".diffusion_model_bridge:DiffusionModelType",
    "download_model": ".diffusion_model_bridge:download_model",
    "create_diffusion_bridge": ".diffusion_model_bridge:create_diffusion_bridge",
    "list_available_models": ".diffusion_model_bridge:list_available_models",
    "LocalDiffusionEngine": ".local_diffusion_engine:LocalDiffusionEngine",
    "FlowGuidedDenoiser": ".local_diffusion_engine:FlowGuidedDenoiser",
    "OscillatorDenoiser": ".local_diffusion_engine:OscillatorDenoiser",
    "NoiseSchedule": ".local_diffusion_engine:NoiseSchedule",
    "DDIMSampler": ".local_diffusion_engine:DDIMSampler",
    "create_local_engine": ".local_diffusion_engine:create_local_engine",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L2_0_tools.engines_toolkit.diffusion' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
