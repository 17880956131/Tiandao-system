# -*- coding: utf-8 -*-
"""天道安全导入工具 — 统一替代 except ImportError: pass 模式

使用示例:
    # 旧模式 (静默失败)
    try: from common.L5_0_core.xxx import Something
    except ImportError: Something = None

    # 新模式 (有日志)
    Something = safe_import("tiandao.L5_0_core.xxx", "Something")

    # 可选第三方依赖
    torch = safe_import_third_party("torch", fallback=None)

    # 批量导入
    a, b, c = safe_import_many("tiandao.L5_0_core.xxx", ["A", "B", "C"])
"""
from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger

_logger = get_logger("safe_import")

# ── 已知可选第三方库 (失败不报警) ──
_OPTIONAL_THIRD_PARTY = {
    "torch", "torchvision", "torchaudio",
    "cv2", "openvino",
    "scipy", "scipy.stats",
    "psutil",
    "PIL", "PIL.Image",
    "safetensors",
    "numba", "cupy",
    "matplotlib",
    "sklearn",
    "sklearn.decomposition",
    "sentencepiece",
    "tqdm",
    "requests",
    "cryptography",
    "yaml", "PyYAML",
    "flask_cors", "flask_sock",
    "openai", "langchain",
    "sqlalchemy",
    "faiss",
    "soundfile", "pydub",
    "onnx", "onnxruntime",
    "huggingface_hub",
}


def safe_import(module_path: str, *names: str, fallback=None, logger=None):
    """导入 tiandao 核心模块 — 失败时记录 warning 并返回 fallback

    Args:
        module_path: 完整模块路径, 如 "tiandao.L5_0_core.sana_engine"
        *names: 要导入的符号名
        fallback: 导入失败时的默认值
        logger: 自定义 logger (默认用 tiandao.safe_import)

    Returns:
        如果只import一个符号 → 返回该符号或 fallback
        如果import多个符号 → 返回 tuple
    """
    log = logger or _logger
    try:
        mod = __import__(module_path, fromlist=list(names))
        results = tuple(getattr(mod, name) for name in names)
        return results[0] if len(results) == 1 else results
    except (ImportError, AttributeError) as e:
        # 检查是否为第三方可选依赖
        for pkg in _OPTIONAL_THIRD_PARTY:
            if module_path.startswith(pkg) or module_path == pkg:
                log.debug(f"[可选依赖] {module_path} 不可用: {e}")
                break
        else:
            log.warning(f"[核心模块降级] {module_path} 导入失败: {type(e).__name__}: {e}")

        if len(names) == 1:
            return fallback
        return (fallback,) * len(names)


def safe_import_third_party(package: str, fallback=None, logger=None):
    """导入第三方可选依赖 — 失败时仅 debug 日志

    Args:
        package: 第三方包名, 如 "torch"
        fallback: 失败时的默认值
    """
    log = logger or _logger
    try:
        return __import__(package)
    except ImportError as e:
        log.debug(f"[可选依赖] {package} 不可用: {e}")
        return fallback


def safe_import_many(module_path: str, names: list, fallback=None, logger=None):
    """批量导入 — 返回与 names 等长的 list"""
    log = logger or _logger
    try:
        mod = __import__(module_path, fromlist=names)
        return [getattr(mod, name) for name in names]
    except (ImportError, AttributeError) as e:
        log.warning(f"[核心模块降级] {module_path} 导入失败 ({len(names)} 个符号): {type(e).__name__}: {e}")
        return [fallback] * len(names)


def import_status() -> dict:
    """返回当前已导入的核心模块及其版本信息"""
    import sys
    status = {}
    for mod_name, mod in sorted(sys.modules.items()):
        if mod_name.startswith("common.L5_0_core") and mod is not None:
            ver = getattr(mod, '__version__', '')
            status[mod_name] = {"version": ver, "file": getattr(mod, '__file__', '')}
    return status
