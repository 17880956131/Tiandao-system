# -*- coding: utf-8 -*-
"""权限核心引擎 — L4 引擎层

包含：权限等级、组织架构、物理密钥、用户身份、用户管理、权限验证
系统编排层见 L5_0_core.permissions（纯桥接，向后兼容）
"""
from __future__ import annotations

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel, PermissionFlags
from .organization import OrganizationPosition, OrganizationStructure
from .physical_key import PhysicalKey, PhysicalKeyManager
from .user.identity import UserIdentity, UserIdentityL410
from .user.manager import UserManager
from .validator import PermissionValidator

__all__ = [
    "PermissionLevel", "PermissionFlags",
    "OrganizationPosition", "OrganizationStructure",
    "PhysicalKey", "PhysicalKeyManager",
    "UserIdentity",
    "UserIdentityL410",
    "UserManager",
    "PermissionValidator",
]
