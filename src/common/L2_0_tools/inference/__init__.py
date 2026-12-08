# -*- coding: utf-8 -*-
"""推理子包 — 配置 / 结果 / 管道 / 缓存 / 运行时

子模块:
  config.py    InferenceConfig dataclass
  result.py    InferenceResult dataclass
  pipeline.py  InferencePipeline 轻量推理管道
  cache.py     推理缓存（Bypass 冗余前向计算）
  runtime.py   推理运行时
"""

_LAZY_MAP = {
    "InferenceConfig":  ".config",
    "InferenceResult":  ".result",
    "InferencePipeline": ".pipeline",
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        import importlib
        mod = importlib.import_module(_LAZY_MAP[name], __name__)
        if hasattr(mod, name):
            globals()[name] = getattr(mod, name)
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
