# -*- coding: utf-8 -*-
"""统一存储抽象层 — 本地/U盘/云盘 一体化访问

三层架构:
  StorageMount       — 统一挂载点抽象（本地磁盘 / USB / WebDAV / rclone）
  DriveScanner       — 驱动器发现（psutil）+ USB 热插拔检测 + 健康监控
  CloudStorageAdapter — rclone + WebDAV 云盘包装器（可选依赖）
  WorkspaceManager   — 安全工作目录切换 + 断点续传 + 增量同步
  UnifiedStorageHub  — 统一存储中枢，整合所有组件

本模块为 re-export 壳，真实实现在 core.py 和 manager.py。
类型定义已回归 L1：common.L1_0_definitions.types.unified.storage.types
"""
from __future__ import annotations

from common.L1_0_definitions.types.unified.storage.types import (
    MountType,
    MountStatus,
    SyncStrategy,
    MountInfo,
    UploadTask,
)

from .core import (
    StorageMount,
    DriveScanner,
    HAS_PSUTIL,
)

from .manager import (
    CloudStorageAdapter,
    WorkspaceManager,
    UnifiedStorageHub,
)

__all__ = [
    "MountType",
    "MountStatus",
    "SyncStrategy",
    "MountInfo",
    "UploadTask",
    "StorageMount",
    "DriveScanner",
    "CloudStorageAdapter",
    "WorkspaceManager",
    "UnifiedStorageHub",
    "HAS_PSUTIL",
]
