# -*- coding: utf-8 -*-
"""备份编排器类型定义 — re-export 桥接
类型已下沉到 L1_0_definitions.types.backup.manifest_types。
本文件保留向后兼容，禁止添加新逻辑。
"""
from common.L1_0_definitions.types.backup.manifest_types import VersionManifest

__all__ = ["VersionManifest"]
