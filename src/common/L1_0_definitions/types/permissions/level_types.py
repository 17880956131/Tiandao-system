# -*- coding: utf-8 -*-
"""权限级别定义 — L1 定义层版本"""
from __future__ import annotations

from enum import Enum


class PermissionLevel(Enum):
    USER = 1
    MAINTAINER = 2
    DEVELOPER = 3
    OWNER = 4
    FORBIDDEN = 'FORBIDDEN'
    FULL_ACCESS = 'FULL_ACCESS'
    READ_ONLY = 'READ_ONLY'
    WORKSPACE = 'WORKSPACE'


class PermissionFlags:
    USER_BASIC = 0x0001
    USER_QUERY = 0x0002
    USER_DRAW = 0x0004

    MAINTAIN_BACKUP = 0x0010
    MAINTAIN_RESTORE = 0x0020
    MAINTAIN_MONITOR = 0x0040
    MAINTAIN_CLEANUP = 0x0080

    DEVELOP_TRAIN = 0x0100
    DEVELOP_DEPLOY = 0x0200
    DEVELOP_DEBUG = 0x0400
    DEVELOP_MODIFY = 0x0800

    OWNER_GRANT = 0x1000
    OWNER_REVOKE = 0x2000
    OWNER_DELETE = 0x4000
    OWNER_ALL = 0x8000


__all__ = ["PermissionLevel", "PermissionFlags"]
