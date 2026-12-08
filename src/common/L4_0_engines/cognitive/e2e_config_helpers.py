# -*- coding: utf-8 -*-
"""
E2E 语言桥配置辅助函数 — P168 代码长度治理提取

从 e2e_language_bridge.py 提取的模块级纯函数：
  - _load_p71_config / _load_p109_config / _load_p87_config
  - _load_percept_autonomy_config
  - _elastic_generate_params
  - _load_quality_gate_config / _quality_gate_check

这些函数只依赖 yaml 读取和 typing，无 self 状态，纯函数，
提取后原文件通过 from .e2e_config_helpers import * 使用。
"""
from __future__ import annotations

from typing import Any, Dict

from common.L1_0_definitions.brand import get_logger

logger = get_logger("e2e_config_helpers")


def _load_p71_config() -> Dict[str, Any]:
    """[P71] T1/T2 配置驱动：unified_training.yaml p71 段（L8 缺失 → 空，默认关零回归）"""
    try:
        import os as _os
        import yaml as _yaml
        _cfg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))),
            "configs", "unified_training.yaml")
        if _os.path.exists(_cfg):
            with open(_cfg, "r", encoding="utf-8") as _f:
                _data = _yaml.safe_load(_f) or {}
            return (_data.get("p71", {}) or {})
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("P71 配置加载失败(用默认关): %s", str(_e)[:100])
    return {}


def _load_p109_config() -> Dict[str, Any]:
    """[P109] 推理期算力弹性配置驱动：unified_training.yaml p109 段"""
    try:
        import os as _os
        import yaml as _yaml
        _cfg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))),
            "configs", "unified_training.yaml")
        if _os.path.exists(_cfg):
            with open(_cfg, "r", encoding="utf-8") as _f:
                _data = _yaml.safe_load(_f) or {}
            return (_data.get("p109", {}) or {})
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("P109 配置加载失败(用默认关): %s", str(_e)[:100])
    return {}


def _load_p87_config() -> Dict[str, Any]:
    """[P87-生成侧] 条件化推理配置驱动：unified_training.yaml p87 段"""
    try:
        import os as _os
        import yaml as _yaml
        _cfg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))),
            "configs", "unified_training.yaml")
        if _os.path.exists(_cfg):
            with open(_cfg, "r", encoding="utf-8") as _f:
                _data = _yaml.safe_load(_f) or {}
            return (_data.get("p87", {}) or {})
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("P87 条件化配置加载失败(用默认关): %s", str(_e)[:100])
    return {}


def _load_percept_autonomy_config() -> Dict[str, Any]:
    """[感知子空间自治] 感知侧信息保真配置驱动：unified_training.yaml percept_autonomy 段"""
    try:
        import os as _os
        import yaml as _yaml
        _cfg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))),
            "configs", "unified_training.yaml")
        if _os.path.exists(_cfg):
            with open(_cfg, "r", encoding="utf-8") as _f:
                _data = _yaml.safe_load(_f) or {}
            return (_data.get("percept_autonomy", {}) or {})
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("感知子空间自治配置加载失败(用默认关): %s", str(_e)[:100])
    return {}


def _elastic_generate_params(cfg: Dict[str, Any], text: str,
                             max_len: int, temperature: float,
                             top_k: int) -> tuple:
    """[P109] 推理期算力弹性：按输入复杂度弹性分配生成算力。"""
    if not cfg or not cfg.get("enabled", False):
        return max_len, temperature, top_k
    try:
        simple_th = int(cfg.get("simple_len_threshold", 8))
        complex_th = int(cfg.get("complex_len_threshold", 24))
        n = len(text or "")
        if n <= simple_th:
            if cfg.get("simple_max_len"):
                max_len = min(max_len, int(cfg["simple_max_len"]))
            temperature = float(cfg.get("simple_temperature", temperature))
            if cfg.get("simple_top_k"):
                top_k = int(cfg["simple_top_k"])
        elif n >= complex_th:
            if cfg.get("complex_max_len"):
                max_len = max(max_len, int(cfg["complex_max_len"]))
            temperature = float(cfg.get("complex_temperature", temperature))
            if cfg.get("complex_top_k"):
                top_k = int(cfg["complex_top_k"])
        return max_len, temperature, top_k
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("P109 弹性参数计算失败(降级原参数): %s", str(_e)[:100])
        return max_len, temperature, top_k


def _load_quality_gate_config() -> Dict[str, Any]:
    """[P111] 生成端解码质量闸配置驱动：unified_training.yaml quality_gate 段"""
    try:
        import os as _os
        import yaml as _yaml
        _cfg = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))),
            "configs", "unified_training.yaml")
        if _os.path.exists(_cfg):
            with open(_cfg, "r", encoding="utf-8") as _f:
                _data = _yaml.safe_load(_f) or {}
            return (_data.get("quality_gate", {}) or {})
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("P111 质量闸配置加载失败(用默认关): %s", str(_e)[:100])
    return {}


def _quality_gate_check(text: str, cfg: Dict[str, Any]) -> tuple:
    """[P111] 生成质量校验：cjk_ratio / max_char_ratio / len 三档"""
    try:
        import re as _re
        n = len(text or "")
        if n <= 0:
            return False, {"len": 0, "cjk_ratio": 0.0, "max_char_ratio": 1.0}
        _cjk = len(_re.findall(r"[\u4e00-\u9fff]", text))
        _cjk_ratio = round(_cjk / n, 3)
        _max_char_ratio = round(max(text.count(c) for c in set(text)) / n, 3)
        _min_len = max(1, int(cfg.get("min_len", 1)))
        _ok = (_cjk_ratio >= float(cfg.get("cjk_min", 0.5))
               and _max_char_ratio <= float(cfg.get("max_char_ratio", 0.6))
               and n >= _min_len)
        return bool(_ok), {"len": n, "cjk_ratio": _cjk_ratio,
                           "max_char_ratio": _max_char_ratio}
    except Exception as _e:  # noqa: BLE001 — L8
        logger.warning("P111 质量校验异常(视为不达标): %s", str(_e)[:80])
        return False, {"len": len(text or ""), "error": str(_e)[:60]}
