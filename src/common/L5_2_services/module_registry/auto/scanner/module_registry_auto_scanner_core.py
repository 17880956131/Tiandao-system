# -*- coding: utf-8 -*-
"""module_registry 自动扫描器 — YAML 格式化工具（实现）

原为 stub（yaml_quote/yaml_list 为 pass 类、normalize_python_path 返回 None），
消费者 detector.py 从本模块导入后把 pass 类当函数调用，导致生成的 YAML 格式错误。
2026-10-04 补齐：对齐 auto_scanner/core.py 的真实实现（函数版本）。
"""


def yaml_quote(s) -> str:
    """YAML 安全引用：repr 转义字符串，保证特殊字符不破坏 YAML 结构。"""
    return repr(s)


def yaml_list(s) -> list:
    """转换为列表（None/空 → 空列表）。"""
    return list(s) if s else []


def normalize_python_path(s) -> str:
    """路径规范化：原样返回（调用方负责格式校验）。"""
    return s


__all__ = ["yaml_quote", "yaml_list", "normalize_python_path"]
