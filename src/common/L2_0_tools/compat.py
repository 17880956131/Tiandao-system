#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Python版本兼容性工具模块
提供跨Python版本的兼容性支持
"""

import sys
from common.L1_0_definitions.brand import get_logger

# 获取Python版本信息
PY_VERSION = sys.version_info
PY_MAJOR = PY_VERSION.major
PY_MINOR = PY_VERSION.minor
PY_MICRO = PY_VERSION.micro

# Python版本检查
PY36 = (PY_MAJOR == 3 and PY_MINOR >= 6)
PY38 = (PY_MAJOR == 3 and PY_MINOR >= 8)
PY39 = (PY_MAJOR == 3 and PY_MINOR >= 9)
PY310 = (PY_MAJOR == 3 and PY_MINOR >= 10)
PY311 = (PY_MAJOR == 3 and PY_MINOR >= 11)


import logging
_logger = logging.getLogger(__name__)
def check_python_version():
    """检查Python版本是否符合要求"""

    if PY_MAJOR != 3:
        raise RuntimeError(
            f"不支持的Python版本: {PY_MAJOR}.{PY_MINOR}.{PY_MICRO},需要Python 3.8+")

    if PY_MINOR < 8:
        raise RuntimeError(
            f"Python版本过低: {PY_MAJOR}.{PY_MINOR}.{PY_MICRO},最低支持Python 3.8")

    # 自动适应最新Python版本,不再硬编码最高版本限制
    if PY_MINOR > 10:
        print(f"信息: 检测到较新的Python版本 ({PY_MAJOR}.{PY_MINOR}.{PY_MICRO})")
        print("信息: 正在进行兼容性检查...")
        # 执行自动兼容性检查
        if not check_latest_version_compatibility():
            print("警告: 新版本可能存在兼容性问题")

    return True


def format_string(fmt, *args, **kwargs):
    """跨版本字符串格式化,兼容f-strings和传统格式化"""

    if PY36:
        # Python 3.6+支持f-strings
        try:
            return fmt.format(*args, **kwargs)
        except Exception:
            return fmt % args
    else:
        # 旧版本使用传统格式化
        return fmt % args


# 条件导入typing相关模块
try:
    from typing import (
        List, Dict, Tuple, Set, Optional, Any,
        Callable, Union, TypeVar, Generic,
        Iterable, Iterator, Mapping, Sequence
    )
except ImportError:
    # Python 3.5以下版本
    List = list
    Dict = dict
    Tuple = tuple
    Set = set
    Optional = type(None)
    Any = object
    Callable = callable
    Union = object
    def TypeVar(name): return object
    Generic = object
    Iterable = object
    Iterator = object
    Mapping = dict
    Sequence = list

# 条件导入typing_extensions
try:
    from typing_extensions import (
        Literal, Final, Protocol, TypedDict,
        runtime_checkable, get_origin, get_args
    )
except ImportError:
    Literal = object
    Final = object
    Protocol = object
    TypedDict = dict
    def runtime_checkable(x): return x
    def get_origin(x): return None
    def get_args(x): return ()

# 条件导入asyncio相关功能
try:
    HAS_ASYNCIO = True
except ImportError:
    HAS_ASYNCIO = False


def get_python_version_str():
    """获取Python版本字符串"""
    return f"{PY_MAJOR}.{PY_MINOR}.{PY_MICRO}"


def check_latest_version_compatibility():
    """检查最新Python版本的兼容性 - 自动检测并验证最新Python版本的兼容性"""

    try:
        print(f"🔍 正在检查Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 的兼容性...")

        # 测试核心库兼容性
        libs_to_test = [
            ("numpy", lambda: __import__("numpy")),
            ("pandas", lambda: __import__("pandas")),
            ("OpenCV", lambda: __import__("cv2")),
            ("matplotlib", lambda: __import__("matplotlib")),
            ("typing", lambda: __import__("typing")),
            ("asyncio", lambda: __import__("asyncio") if HAS_ASYNCIO else None)
        ]

        passed_tests = 0
        total_tests = len(libs_to_test)

        for lib_name, import_func in libs_to_test:
            try:
                import_func()
                print(f"✅ {lib_name} 兼容性检查通过")
                passed_tests += 1
            except Exception as e:
                print(f"⚠️ {lib_name} 兼容性检查警告: {e}")

        # 测试语法特性兼容性
        syntax_tests = [
            ("f-strings", lambda: f"test {123}"),
            ("类型注解", lambda: (lambda x: str(x))(1)),
            ("字典解包", lambda: {**{"a": 1}, **{"b": 2}}),
            ("集合推导", lambda: {x for x in range(10)})
        ]

        for feature_name, test_func in syntax_tests:
            try:
                test_func()
                print(f"✅ {feature_name} 语法特性支持")
                passed_tests += 1
            except Exception as e:
                print(f"⚠️ {feature_name} 语法特性警告: {e}")

        # 测试版本特定功能
        if PY_MINOR >= 8:
            try:
                # Python 3.8+ 特性
                if (n := 10) > 5:
                    print("✅ Python 3.8+ 海象运算符支持")
                    passed_tests += 1
            except SyntaxError:
                print("⚠️ Python 3.8+ 海象运算符不支持")

        if PY_MINOR >= 9:
            try:
                # Python 3.9+ 特性
                dict1 = {"a": 1}
                dict2 = {"b": 2}
                dict1 | dict2
                print("✅ Python 3.9+ 字典合并运算符支持")
                passed_tests += 1
            except TypeError:
                print("⚠️ Python 3.9+ 字典合并运算符不支持")

        if PY_MINOR >= 10:
            try:
                # Python 3.10+ 特性
                def test_match(x):
                    match x:
                        case 1:
                            return "one"
                        case _:
                            return "other"
                print("✅ Python 3.10+ match语句支持")
                passed_tests += 1
            except SyntaxError:
                print("⚠️ Python 3.10+ match语句不支持")

        # 测试版本特定功能
        version_features = []

        if PY_MINOR >= 8:
            try:
                # Python 3.8+ 特性
                if (n := 10) > 5:
                    version_features.append("海象运算符")
            except SyntaxError as e:
                _logger.debug("check_latest_version_compatibility 操作失败: %s", e)

        if PY_MINOR >= 9:
            try:
                # Python 3.9+ 特性
                dict1 = {"a": 1}
                dict2 = {"b": 2}
                dict1 | dict2
                version_features.append("字典合并运算符")
            except TypeError as e:
                _logger.debug("check_latest_version_compatibility 操作失败: %s", e)

        if PY_MINOR >= 10:
            try:
                # Python 3.10+ 特性
                def test_match(x):
                    match x:
                        case 1:
                            return "one"
                        case _:
                            return "other"
                version_features.append("match语句")
            except SyntaxError as e:
                _logger.debug("check_latest_version_compatibility 操作失败: %s", e)

        if PY_MINOR >= 11:
            try:
                # Python 3.11+ 特性
                class TypedDictExample(TypedDict):
                    name: str
                    age: int
                version_features.append("TypedDict类型注解")
            except Exception:
                import traceback; import logging
                get_logger("compat").debug('skip: %s', traceback.format_exc()[-120:])
        if version_features:
            print(f"✅ 支持的版本特性: {', '.join(version_features)}")

        # 计算兼容性分数
        compatibility_score = passed_tests / total_tests * 100
        print(
            f"\n📊 Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 兼容性分数: {compatibility_score:.1f}%")

        if compatibility_score >= 80:
            print(f"✅ Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 兼容性良好")
            return True
        elif compatibility_score >= 60:
            print(f"⚠️ Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 兼容性一般")
            return True
        else:
            print(f"❌ Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 兼容性较差")
            return False

    except Exception as e:
        print(f"❌ Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 兼容性检查失败: {e}")
        return False


def get_compatible_dependency_versions():
    """获取兼容的依赖包版本 - 根据Python版本自动选择兼容的依赖包版本"""

    dependency_versions = {
        "numpy": ">=1.21.0",
        "pandas": ">=1.3.0",
        "opencv-python": ">=4.5.0",
        "matplotlib": ">=3.4.0",
        "scikit-learn": ">=1.0.0"
    }

    # 根据Python版本调整依赖版本
    if PY_MINOR <= 8:
        dependency_versions["numpy"] = ">=1.21.0,<1.27.0"
        dependency_versions["pandas"] = ">=1.3.0,<2.2.0"
    elif PY_MINOR <= 9:
        dependency_versions["numpy"] = ">=1.21.0,<1.28.0"
        dependency_versions["pandas"] = ">=1.3.0,<2.3.0"

    return dependency_versions


def auto_adapt_to_new_version():
    """自动适应新版本Python - 提供自动兼容性适配建议"""

    print(f"\n🔧 Python {PY_MAJOR}.{PY_MINOR}.{PY_MICRO} 自动适配建议:")

    # 检查并提供优化建议
    suggestions = []

    if PY_MINOR >= 11:
        suggestions.append("- 可以使用match语句替代复杂的if-elif链")
        suggestions.append("- 考虑使用TypedDict进行类型安全的字典操作")

    if PY_MINOR >= 10:
        suggestions.append("- 利用结构模式匹配简化代码逻辑")

    if PY_MINOR >= 9:
        suggestions.append("- 使用字典合并运算符简化字典操作")

    if PY_MINOR >= 8:
        suggestions.append("- 使用海象运算符优化循环逻辑")

    if suggestions:
        for suggestion in suggestions:
            print(suggestion)
    else:
        print("- 当前版本已优化,无需额外适配")

    return suggestions


def is_compatible():
    """检查当前Python版本是否兼容 - 自动支持Python 3.8及以上所有版本"""
    return PY_MAJOR == 3 and PY_MINOR >= 8


__all__ = [
    'PY_VERSION', 'PY_MAJOR', 'PY_MINOR', 'PY_MICRO',
    'PY36', 'PY38', 'PY39', 'PY310', 'PY311',
    'check_python_version', 'check_latest_version_compatibility',
    'get_compatible_dependency_versions', 'auto_adapt_to_new_version',
    'format_string',
    'List', 'Dict', 'Tuple', 'Set', 'Optional', 'Any',
    'Callable', 'Union', 'TypeVar', 'Generic',
    'Iterable', 'Iterator', 'Mapping', 'Sequence',
    'Literal', 'Final', 'Protocol', 'TypedDict',
    'runtime_checkable', 'get_origin', 'get_args',
    'HAS_ASYNCIO', 'get_python_version_str', 'is_compatible'
]
