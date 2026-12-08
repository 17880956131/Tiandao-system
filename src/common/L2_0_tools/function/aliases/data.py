# -*- coding: utf-8 -*-
"""功能别名映射数据 — 从 YAML 配置加载

用途：check_function_mapping.py 查重时读取此字典，
判断新功能是否已有实现或别名。

数据来源：configs/systems/architecture/foundation_baseclasses.yaml
配置驱动，消除硬编码。
"""

from __future__ import annotations
from typing import Dict, List
import yaml
from pathlib import Path

from common.L1_0_definitions.strict_init import handle_init_error

# 配置文件路径（优先走统一路径系统，回退到相对层级）
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("foundation_baseclasses", required=False)
except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
    _routed = None

if _routed:
    _CONFIG_PATH = Path(_routed)
else:
    try:
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        _CONFIG_PATH = PROJECT_ROOT / "configs" / "foundation_baseclasses.yaml"
    except Exception as e:  # noqa: BLE001
        handle_init_error("aliases_config_path", e)
        _CONFIG_PATH = Path(__file__).resolve().parents[5] / "configs" / "foundation_baseclasses.yaml"


import logging
_logger = logging.getLogger(__name__)
def _load_from_yaml() -> Dict[str, List[str]]:
    """从 YAML 配置加载别名映射
    
    Returns:
        FUNCTION_ALIASES 字典
    """
    aliases: Dict[str, List[str]] = {}
    
    if not _CONFIG_PATH.exists():
        return aliases
    
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        
        if not config:
            return aliases
        
        # 从 baseclasses 部分提取
        baseclasses = config.get("baseclasses", {})
        for category, cat_data in baseclasses.items():
            items = cat_data.get("items", {})
            for base_name, base_info in items.items():
                # key = 功能标准名（小写），value = 别名列表
                aliases[base_name.lower()] = base_info.get("aliases", [])
                # 把基类名本身也加入别名
                aliases[base_name.lower()].insert(0, base_name)
        
        # 从 concept_aliases 部分提取
        concept_aliases = config.get("concept_aliases", {})
        for concept_name, concept_data in concept_aliases.items():
            aliases[concept_name] = concept_data.get("aliases", [])
        
        return aliases
    
    except Exception as e:  # noqa: BLE001
        handle_init_error("aliases_yaml_load", e, logger=_logger)
        print(f"⚠️ 加载 foundation_baseclasses.yaml 失败: {e}")
        return aliases


# 懒加载：首次访问时从 YAML 加载
_FUNCTION_ALIASES_CACHE: Dict[str, List[str]] | None = None


def get_function_aliases() -> Dict[str, List[str]]:
    """获取功能别名映射（懒加载）"""
    global _FUNCTION_ALIASES_CACHE
    if _FUNCTION_ALIASES_CACHE is None:
        _FUNCTION_ALIASES_CACHE = _load_from_yaml()
    return _FUNCTION_ALIASES_CACHE


# 导出符号（兼容旧代码）
FUNCTION_ALIASES: Dict[str, List[str]] = {}

# 模块导入时自动加载
try:
    FUNCTION_ALIASES = get_function_aliases()
except Exception as e:  # noqa: BLE001
    handle_init_error("aliases_module_load", e, logger=_logger)
    _logger.debug("模块操作失败: %s", e)


__all__ = ["FUNCTION_ALIASES", "get_function_aliases", "_CONFIG_PATH"]