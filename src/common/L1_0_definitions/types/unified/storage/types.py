# -*- coding: utf-8 -*-
"""
统一存储抽象层 - 类型定义

包含枚举类型和数据类
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any


class MountType(Enum):
    LOCAL = "local"
    USB = "usb"
    NETWORK_SHARE = "network_share"
    CLOUD_WEBDAV = "cloud_webdav"
    CLOUD_RCLONE = "cloud_rclone"
    VIRTUAL = "virtual"


class MountStatus(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    UNAVAILABLE = "unavailable"
    MOUNTING = "mounting"
    ERROR = "error"


class SyncStrategy(Enum):
    FULL = "full"
    INCREMENTAL = "incremental"
    MIRROR = "mirror"
    WATCH = "watch"
    CHECKPOINT_UPLOAD = 'CHECKPOINT_UPLOAD'
    HYBRID_CACHE = 'HYBRID_CACHE'
    THIN_CLIENT = 'THIN_CLIENT'


@dataclass
class MountInfo:
    """挂载点元数据"""
    mount_id: str
    mount_type: MountType
    path: Path
    device: str = ""
    label: str = ""
    fstype: str = ""
    total_gb: float = 0.0
    used_gb: float = 0.0
    free_gb: float = 0.0
    status: MountStatus = MountStatus.ACTIVE
    removable: bool = False
    read_only: bool = False
    cloud_provider: str = ""
    cloud_config: Dict[str, Any] = field(default_factory=dict)
    last_seen: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def usage_percent(self) -> float:
        return (self.used_gb / self.total_gb * 100) if self.total_gb > 0 else 0.0

    @property
    def is_healthy(self) -> bool:
        return self.status == MountStatus.ACTIVE and self.free_gb > 0.1

    @property
    def display_name(self) -> str:
        if self.label:
            return f"{self.label} ({self.mount_type.value})"
        if self.cloud_provider:
            return f"{self.cloud_provider} ({self.mount_type.value})"
        return str(self.path)


@dataclass
class UploadTask:
    task_id: str
    source: Path
    destination: Path
    total_bytes: int = 0
    uploaded_bytes: int = 0
    status: str = "pending"
    checksum: str = ""
    started_at: float = 0.0
    completed_at: float = 0.0
    retries: int = 0

    @property
    def progress(self) -> float:
        return (self.uploaded_bytes / self.total_bytes) if self.total_bytes > 0 else 0.0


__all__ = [
    "MountType",
    "MountStatus",
    "SyncStrategy",
    "MountInfo",
    "UploadTask",
]
