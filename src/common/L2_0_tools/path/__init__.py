# -*- coding: utf-8 -*-
"""路径管理子包 — 常量 + 规范 + 注册表 + 解析器 + 扫描器

子模块:
  canon.py      PathCanon — 路径规范器（唯一入口，合并 spec+registry）
  manager.py    PathManager — 路径管理器（单例+线程锁）
  registry.py   PathRegistry — 从 path_registry.yaml 加载路径映射
  resolver.py   PathResolver — 路径解析器（含别名）
  scanner.py    PathScanner — 模块/测试文件自动扫描

常量从 L1_0_definitions 重导出（权威源）。
"""

# ── 常量重导出（权威源：L1_0_definitions.constants.path_constants）──
from common.L1_0_definitions.constants.path_constants import (
    SRC_DIR,
    DATA_DIR,
    WEIGHTS_DIR,
    EXPORTS_DIR,
    KNOWLEDGE_DIR,
    CHECKPOINTS_DIR,
    CACHE_DIR,
    FEATURE_SLICES_DIR,
    LOGS_DIR,
    REFLECTIONS_DIR,
    OUTPUT_DIR,
    CONFIG_DIR,
    PATH_MAPPINGS_FILE,
    resolve,
    resolve_rel
)

# ── 类懒加载 ──
_LAZY_MAP = {
    "PathCanon":     ".canon",
    "PathManager":   ".manager",
    "PathRegistry":  ".registry",
    "PathResolver":  ".resolver",
    "PathScanner":   ".scanner",
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        import importlib
        mod = importlib.import_module(_LAZY_MAP[name], __name__)
        if hasattr(mod, name):
            globals()[name] = getattr(mod, name)
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
