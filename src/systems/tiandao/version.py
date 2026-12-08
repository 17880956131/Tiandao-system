"""
Tiandao 版本管理 — 薄壳重导出

正本已下沉到 common/L1_0_definitions/version.py。
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 100% 重复，改为重导出
"""
from common.L1_0_definitions.version import (
    VERSION,
    VERSION_MAJOR,
    VERSION_MINOR,
    VERSION_PATCH,
    VERSION_TUPLE,
    VERSION_LABEL,
    CODENAME,
    BUILD_DATE,
    SHORT_VERSION,
    HAS_PYTORCH,
    HAS_NUMPY,
    CAPABILITY_TAGS,
    BREAKTHROUGH_FEATURES,
    get_version_info,
    check_compatibility,
    print_banner,
)

__all__ = [
    "VERSION",
    "VERSION_MAJOR",
    "VERSION_MINOR",
    "VERSION_PATCH",
    "VERSION_TUPLE",
    "VERSION_LABEL",
    "CODENAME",
    "BUILD_DATE",
    "SHORT_VERSION",
    "HAS_PYTORCH",
    "HAS_NUMPY",
    "CAPABILITY_TAGS",
    "BREAKTHROUGH_FEATURES",
    "get_version_info",
    "check_compatibility",
    "print_banner",
]
