# -*- coding: utf-8 -*-
"""
配置安全验证模块
验证配置文件中的敏感字段，确保安全最佳实践
"""

import os
import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.numerics import (
        exact,
        verify_ratio,
        cross_validate_values,
        percentage_deviation,
    )
    _NUMERICS_AVAILABLE = True
except ImportError:
    _NUMERICS_AVAILABLE = False
    exact = None
    verify_ratio = None
    cross_validate_values = None
    percentage_deviation = None


SENSITIVE_FIELD_PATTERNS = (
    'password',
    'secret',
    'api_key',
    'apikey',
    'token',
    'credential',
    'private_key',
    'access_key',
)


class ConfigSecurityError(Exception):
    """配置安全验证异常"""


def validate_sensitive_config(config: Dict[str, Any], path: str = "unknown") -> List[Tuple[str, str]]:
    """
    验证配置中的敏感字段

    Args:
        config: 配置字典
        path: 配置路径（用于日志）

    Returns:
        警告列表 [(字段路径, 警告消息)]
    """
    warnings = []

    def check_dict(d: Dict[str, Any], current_path: str = ""):
        for key, value in d.items():
            field_path = f"{current_path}.{key}" if current_path else key

            key_lower = key.lower()

            if any(pattern in key_lower for pattern in SENSITIVE_FIELD_PATTERNS):
                if value is None or value == "":
                    warnings.append((
                        field_path,
                        f"敏感字段 '{key}' 为空"
                    ))
                elif isinstance(value, str) and value.lower() in ['null', 'none', 'undefined']:
                    warnings.append((
                        field_path,
                        f"敏感字段 '{key}' 设置为无效值: {value}"
                    ))
                elif isinstance(value, str) and len(value) < 8:
                    warnings.append((
                        field_path,
                        f"敏感字段 '{key}' 值过短 (< 8字符)"
                    ))

            if isinstance(value, dict):
                check_dict(value, field_path)

    check_dict(config)
    return warnings


def require_sensitive_config(config: Dict[str, Any], fields: List[str], path: str = "unknown") -> None:
    """
    要求配置中必须包含指定的敏感字段且不能为空

    Args:
        config: 配置字典
        fields: 必需的敏感字段列表
        path: 配置路径

    Raises:
        ConfigSecurityError: 当必需字段缺失或为空时
    """
    missing = []
    empty = []

    for field in fields:
        value = config.get(field)

        if value is None:
            missing.append(field)
        elif isinstance(value, str) and (not value.strip() or value.lower() == 'null'):
            empty.append(field)

    if missing:
        raise ConfigSecurityError(
            f"配置缺少必需字段 ({path}): {', '.join(missing)}"
        )

    if empty:
        raise ConfigSecurityError(
            f"配置中必需字段为空 ({path}): {', '.join(empty)}"
        )


def mask_sensitive_value(value: str, visible_chars: int = 4) -> str:
    """
    遮蔽敏感值用于日志输出

    Args:
        value: 原始值
        visible_chars: 保留末尾可见字符数

    Returns:
        遮蔽后的值
    """
    if not value or len(value) <= visible_chars:
        return "****"

    return "*" * (len(value) - visible_chars) + value[-visible_chars:]


def safe_log_config(config: Dict[str, Any], sensitive_fields: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    生成安全的配置日志（遮蔽敏感字段）

    Args:
        config: 配置字典
        sensitive_fields: 敏感字段列表（默认使用 SENSITIVE_FIELD_PATTERNS）

    Returns:
        安全的配置字典（敏感字段已遮蔽）
    """
    if sensitive_fields is None:
        sensitive_fields = SENSITIVE_FIELD_PATTERNS

    def mask_dict(d: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        for key, value in d.items():
            if any(pattern in key.lower() for pattern in sensitive_fields):
                if isinstance(value, str) and value:
                    result[key] = mask_sensitive_value(value)
                else:
                    result[key] = "****"
            elif isinstance(value, dict):
                result[key] = mask_dict(value)
            else:
                result[key] = value
        return result

    return mask_dict(config)


def validate_yaml_config_file(file_path: str, required_sensitive: Optional[List[str]] = None) -> List[Tuple[str, str]]:
    """
    验证YAML配置文件的安全性

    Args:
        file_path: 配置文件路径
        required_sensitive: 必需的敏感字段列表

    Returns:
        警告列表
    """
    warnings = []

    try:
        import yaml

        with open(file_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        if not config:
            warnings.append((file_path, "配置文件为空"))
            return warnings

        validation_warnings = validate_sensitive_config(config, file_path)
        warnings.extend(validation_warnings)

        if required_sensitive:
            try:
                require_sensitive_config(config, required_sensitive, file_path)
            except ConfigSecurityError as e:
                warnings.append((file_path, str(e)))

    except FileNotFoundError:
        warnings.append((file_path, "配置文件不存在"))
    except yaml.YAMLError as e:
        warnings.append((file_path, f"YAML解析错误: {e}"))
    except Exception as e:
        warnings.append((file_path, f"读取配置错误: {e}"))

    return warnings


def scan_config_directory(directory: str) -> Dict[str, List[Tuple[str, str]]]:
    """
    扫描目录中的所有配置文件

    Args:
        directory: 目录路径

    Returns:
        文件路径到警告列表的映射
    """
    results = {}

    config_extensions = ['.yaml', '.yml', '.json', '.toml', '.ini', '.conf']

    for root, _, files in os.walk(directory):
        for file in files:
            if any(file.endswith(ext) for ext in config_extensions):
                file_path = os.path.join(root, file)

                if file.endswith(('.yaml', '.yml')):
                    warnings = validate_yaml_config_file(file_path)
                else:
                    warnings = []

                if warnings:
                    results[file_path] = warnings

    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        target = sys.argv[1]

        if os.path.isfile(target):
            warnings = validate_yaml_config_file(target)
            if warnings:
                print(f"\n配置文件安全警告: {target}")
                for path, msg in warnings:
                    print(f"  - {msg}")
            else:
                print(f"\n配置文件 {target} 安全检查通过")
        elif os.path.isdir(target):
            results = scan_config_directory(target)
            if results:
                print(f"\n目录 {target} 配置文件安全检查结果:")
                for file_path, warnings in results.items():
                    print(f"\n{file_path}:")
                    for _, msg in warnings:
                        print(f"  - {msg}")
            else:
                print(f"\n目录 {target} 中所有配置文件安全检查通过")
    else:
        print("用法: python config_validator.py <配置文件或目录>")


# ===========================================================================
# 精确数值验证（从 ai-berkshire 提取的工具集成）
# ===========================================================================

def validate_numeric_ratio(
    config: Dict[str, Any],
    factor_a_key: str,
    factor_b_key: str,
    product_key: str,
    tolerance_pct: float = 5.0,
) -> Tuple[bool, float]:
    """验证配置中的数值比例关系：product ≈ factor_a × factor_b

    使用精确 Decimal 运算，避免浮点数漂移。

    Args:
        config: 配置字典
        factor_a_key: 因子 A 的键名
        factor_b_key: 因子 B 的键名
        product_key: 乘积的键名
        tolerance_pct: 容差百分比

    Returns:
        (是否通过, 偏差百分比)
    """
    if not _NUMERICS_AVAILABLE:
        return True, 0.0

    a = config.get(factor_a_key)
    b = config.get(factor_b_key)
    p = config.get(product_key)

    if a is None or b is None or p is None:
        return True, 0.0

    try:
        passed, dev, _ = verify_ratio(
            float(a), float(b), float(p),
            label_a=factor_a_key,
            label_b=factor_b_key,
            label_product=product_key,
            tolerance_pct=tolerance_pct,
        )
        return passed, dev
    except (ValueError, TypeError):
        return True, 0.0


def validate_cross_source(
    values: Dict[str, Any],
    field_name: str = "value",
    tolerance_pct: float = 3.0,
) -> Dict[str, Any]:
    """多源数据交叉验证

    Args:
        values: {来源名: 数值} 字典
        field_name: 字段名
        tolerance_pct: 容差百分比

    Returns:
        验证结果字典
    """
    if not _NUMERICS_AVAILABLE:
        return {"passed": True, "error": "numerics module not available"}

    numeric_values = {}
    for k, v in values.items():
        try:
            numeric_values[k] = float(v)
        except (ValueError, TypeError) as e:
            logger.debug("validate_cross_source 操作失败: %s", e)

    if len(numeric_values) < 2:
        return {"passed": True, "error": "not enough numeric values"}

    return cross_validate_values(
        numeric_values,
        field_name=field_name,
        tolerance_pct=tolerance_pct,
    )


def safe_percentage_deviation(a: Any, b: Any) -> float:
    """安全计算两个值的百分比偏差

    Args:
        a: 值 A
        b: 值 B

    Returns:
        偏差百分比（b 为 0 时返回 inf）
    """
    if not _NUMERICS_AVAILABLE:
        try:
            fa, fb = float(a), float(b)
            if fb == 0:
                return float("inf") if fa != 0 else 0.0
            return abs(fa - fb) / abs(fb) * 100
        except (ValueError, TypeError):
            return 0.0

    try:
        return percentage_deviation(a, b)
    except Exception:
        return 0.0


def numerics_available() -> bool:
    """检查精确数值计算工具是否可用"""
    return _NUMERICS_AVAILABLE
