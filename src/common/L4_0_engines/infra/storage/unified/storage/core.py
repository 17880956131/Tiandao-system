# -*- coding: utf-8 -*-
"""
统一存储抽象层 - 核心存储逻辑

包含 StorageMount 和 DriveScanner
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import sys
import time
import shutil
import hashlib
import threading
import logging
from pathlib import Path
from typing import Dict, Optional, Any, List

from common.L1_0_definitions.types.unified.storage.types import (
    MountType,
    MountStatus,
    MountInfo,
)
_logger = logging.getLogger(__name__)

try:
    import psutil
    HAS_PSUTIL = True
except ImportError as e:
    _logger.debug("core 执行失败: %s", e)
    HAS_PSUTIL = False


class StorageMount(BaseModule):
    """统一挂载点 — 本地/可移动/网络/云 统一访问接口"""

    def __init__(self, mount_info: MountInfo, auto_refresh: bool = True):
        self.info = mount_info
        self.auto_refresh = auto_refresh
        self.logger = logging.getLogger('StorageMount')
        self._mount_id = mount_info.mount_id
        self._last_refresh = 0.0

    def __repr__(self):
        return f"StorageMount({self.info.display_name}, {self.info.status.value})"

    def exists(self, relative_path: str = "") -> bool:
        target = self.info.path / relative_path
        return target.exists()

    def list_dir(self, relative_path: str = "") -> List[Path]:
        target = self.info.path / relative_path
        if not target.exists():
            return []
        items = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        return items

    def list_files(self, relative_path: str = "", pattern: str = "*") -> List[Path]:
        target = self.info.path / relative_path
        if not target.exists():
            return []
        return sorted(target.glob(pattern))

    def read_bytes(self, relative_path: str) -> Optional[bytes]:
        fp = self.info.path / relative_path
        if not fp.exists():
            return None
        return fp.read_bytes()

    def read_text(self, relative_path: str, encoding: str = "utf-8") -> Optional[str]:
        fp = self.info.path / relative_path
        if not fp.exists():
            return None
        return fp.read_text(encoding=encoding)

    def write_bytes(self, relative_path: str, data: bytes, mkdirs: bool = True) -> bool:
        fp = self.info.path / relative_path
        if mkdirs:
            fp.parent.mkdir(parents=True, exist_ok=True)
        try:
            fp.write_bytes(data)
            return True
        except Exception as e:
            self.logger.error("写入 %s 失败: %s", fp, e)
            return False

    def write_text(self, relative_path: str, text: str, encoding: str = "utf-8",
                   mkdirs: bool = True) -> bool:
        fp = self.info.path / relative_path
        if mkdirs:
            fp.parent.mkdir(parents=True, exist_ok=True)
        try:
            fp.write_text(text, encoding=encoding)
            return True
        except Exception as e:
            self.logger.error("写入 %s 失败: %s", fp, e)
            return False

    def copy_from(self, source: Path, relative_dest: str, mkdirs: bool = True) -> bool:
        dest = self.info.path / relative_dest
        if mkdirs:
            dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if source.is_file():
                shutil.copy2(source, dest)
            else:
                shutil.copytree(source, dest, dirs_exist_ok=True)
            return True
        except Exception as e:
            self.logger.error("复制 %s -> %s 失败: %s", source, dest, e)
            return False

    def copy_to(self, relative_source: str, dest: Path, mkdirs: bool = True) -> bool:
        src = self.info.path / relative_source
        if not src.exists():
            return False
        if mkdirs:
            dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if src.is_file():
                shutil.copy2(src, dest)
            else:
                shutil.copytree(src, dest, dirs_exist_ok=True)
            return True
        except Exception as e:
            self.logger.error("复制 %s -> %s 失败: %s", src, dest, e)
            return False

    def delete(self, relative_path: str, recursive: bool = False) -> bool:
        target = self.info.path / relative_path
        if not target.exists():
            return True
        try:
            if target.is_file():
                target.unlink()
            elif recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
            return True
        except Exception as e:
            self.logger.error("删除 %s 失败: %s", target, e)
            return False

    def refresh_info(self) -> MountInfo:
        now = time.time()
        if now - self._last_refresh < 5:
            return self.info
        self._last_refresh = now

        total, used, free = shutil.disk_usage(self.info.path)
        self.info.total_gb = total / (1024 ** 3)
        self.info.used_gb = used / (1024 ** 3)
        self.info.free_gb = free / (1024 ** 3)
        self.info.last_seen = now
        self.info.status = MountStatus.ACTIVE if self.info.path.exists() else MountStatus.UNAVAILABLE
        return self.info


class DriveScanner(BaseModule):
    """驱动器扫描器 — 发现本地/U盘/网络驱动器"""

    def __init__(self, poll_interval: float = 5.0):
        self.logger = logging.getLogger('DriveScanner')
        self.poll_interval = poll_interval
        self._mounts: Dict[str, StorageMount] = {}
        self._known_devices: set = set()
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._callbacks: List = []

        self._scan_all()

    def _scan_all(self):
        with self._lock:
            self._mounts.clear()
            self._discover_local()
            self._discover_usb()

    def _discover_local(self):
        mount_id = "local_c"
        self._mounts[mount_id] = StorageMount(MountInfo(
            mount_id=mount_id, mount_type=MountType.LOCAL,
            path=Path.home(), label="用户主目录",
            device=os.environ.get("HOMEDRIVE", "C:"),
        ))

    def _discover_usb(self):
        if not HAS_PSUTIL:
            return

        try:
            partitions = psutil.disk_partitions(all=True)
            for part in partitions:
                if 'fixed' in part.opts or 'removable' in part.opts or part.device:
                    try:
                        usage = shutil.disk_usage(part.mountpoint)
                    except Exception as e:
                        _logger.warning("_discover_usb 执行失败: %s", e)
                        usage = (0, 0, 0)

                    is_removable = 'removable' in part.opts
                    mount_type = MountType.USB if is_removable else MountType.LOCAL
                    mount_id = hashlib.md5(part.device.encode()).hexdigest()[:8]

                    label = Path(part.mountpoint).name or part.device
                    if not label.strip():
                        label = part.device

                    self._mounts[mount_id] = StorageMount(MountInfo(
                        mount_id=mount_id,
                        mount_type=mount_type,
                        path=Path(part.mountpoint),
                        device=part.device,
                        label=label,
                        fstype=part.fstype,
                        total_gb=usage[0] / (1024 ** 3),
                        used_gb=usage[1] / (1024 ** 3),
                        free_gb=usage[2] / (1024 ** 3),
                        removable=is_removable,
                        read_only='ro' in part.opts,
                        last_seen=time.time(),
                    ))
        except Exception as e:
            self.logger.debug("USB扫描异常: %s", e)

    def list_mounts(self, mount_type: Optional[MountType] = None) -> List[StorageMount]:
        with self._lock:
            mounts = list(self._mounts.values())
        if mount_type is not None:
            mounts = [m for m in mounts if m.info.mount_type == mount_type]
        return sorted(mounts, key=lambda m: m.info.path)

    def get_mount(self, mount_id: str) -> Optional[StorageMount]:
        with self._lock:
            return self._mounts.get(mount_id)

    def get_usb_mounts(self) -> List[StorageMount]:
        return self.list_mounts(MountType.USB)

    def get_local_mounts(self) -> List[StorageMount]:
        return self.list_mounts(MountType.LOCAL)

    def refresh(self) -> Dict[str, Any]:
        before = set(self._mounts.keys())
        self._scan_all()
        after = set(self._mounts.keys())
        added = after - before
        removed = before - after
        result = {"total": len(after), "added": list(added), "removed": list(removed)}
        if added or removed:
            for cb in self._callbacks:
                try:
                    cb(result)
                except Exception as e:
                    _logger.warning("refresh 执行失败: %s", e)
        return result

    def on_change(self, callback):
        self._callbacks.append(callback)

    def start_polling(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop_polling(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _poll_loop(self):
        while self._running:
            try:
                self.refresh()
            except Exception as e:
                self.logger.debug("轮询异常: %s", e)
            time.sleep(self.poll_interval)

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            total_all = sum(m.info.total_gb for m in self._mounts.values())
            free_all = sum(m.info.free_gb for m in self._mounts.values())
        return {
            "total_mounts": len(self._mounts),
            "total_space_gb": round(total_all, 2),
            "free_space_gb": round(free_all, 2),
            "usb_count": len(self.get_usb_mounts()),
            "local_count": len(self.get_local_mounts()),
            "psutil_available": HAS_PSUTIL,
        }


__all__ = [
    "StorageMount",
    "DriveScanner",
    "HAS_PSUTIL",
]
