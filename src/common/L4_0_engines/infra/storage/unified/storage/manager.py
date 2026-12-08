# -*- coding: utf-8 -*-
"""
统一存储抽象层 - 管理器相关

包含 CloudStorageAdapter, WorkspaceManager, UnifiedStorageHub
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import os
import sys
import time
import shutil
import hashlib
import logging
import subprocess
import tempfile
import threading
from pathlib import Path
from contextlib import contextmanager
from typing import Dict, Optional, Any, List

from common.L1_0_definitions.types.unified.storage.types import (
    MountType,
    MountStatus,
    MountInfo,
    UploadTask,
    SyncStrategy,
)
from .core import StorageMount
_logger = logging.getLogger(__name__)


class CloudStorageAdapter(BaseModule):
    """云存储适配器 — rclone + WebDAV + Alist 统一包装"""

    def __init__(self):
        self.logger = logging.getLogger('CloudStorageAdapter')
        self._rclone_available = self._find_rclone()
        self._cloud_mounts: Dict[str, StorageMount] = {}

    def _find_rclone(self) -> bool:
        try:
            result = subprocess.run(
                ["rclone", "version"], capture_output=True, text=True, timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
            )
            return result.returncode == 0
        except Exception as e:
            _logger.warning("_find_rclone 执行失败: %s", e)
            return False

    @property
    def rclone_available(self) -> bool:
        return self._rclone_available

    def mount_rclone(
        self,
        remote_name: str,
        remote_path: str = "",
        mount_point: Optional[Path] = None,
        mount_options: Optional[Dict[str, str]] = None,
    ) -> Optional[StorageMount]:
        if not self._rclone_available:
            self.logger.warning("rclone 不可用，无法挂载云盘")
            return None

        mount_dir = mount_point or Path(tempfile.gettempdir()) / f"tiandao_rclone_{remote_name}"
        mount_dir.mkdir(parents=True, exist_ok=True)

        try:
            cmd = [
                "rclone", "mount",
                f"{remote_name}:{remote_path}" if remote_path else f"{remote_name}:",
                str(mount_dir),
                "--daemon",
                "--allow-other",
                "--vfs-cache-mode", "writes",
            ]

            if mount_options:
                for k, v in mount_options.items():
                    cmd.extend([f"--{k}", v])

            subprocess.run(cmd, check=True, capture_output=True,
                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        except subprocess.CalledProcessError as e:
            self.logger.error("rclone mount 失败: %s", e.stderr.decode() if e.stderr else e)
            return None

        mount_id = f"cloud_{remote_name}"
        mount = StorageMount(MountInfo(
            mount_id=mount_id,
            mount_type=MountType.CLOUD_RCLONE,
            path=mount_dir,
            label=f"rclone:{remote_name}",
            device=remote_name,
            cloud_provider=remote_name,
            status=MountStatus.ACTIVE,
            last_seen=time.time(),
            cloud_config={"remote": remote_name, "remote_path": remote_path},
        ))
        self._cloud_mounts[mount_id] = mount
        return mount

    def mount_webdav(
        self,
        url: str,
        username: str = "",
        password: str = "",
        mount_point: Optional[Path] = None,
    ) -> Optional[StorageMount]:
        mount_dir = (mount_point or
                    Path(tempfile.gettempdir()) / f"tiandao_webdav_{hashlib.md5(url.encode()).hexdigest()[:8]}")
        mount_dir.mkdir(parents=True, exist_ok=True)

        if self._rclone_available:
            remote_name = f"webdav_{hashlib.md5(url.encode()).hexdigest()[:6]}"

            try:
                subprocess.run([
                    "rclone", "config", "create", remote_name, "webdav",
                    "url", url, "vendor", "other",
                    "user", username, "pass", password,
                ], check=True, capture_output=True,
                  creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)

                return self.mount_rclone(remote_name, mount_point=mount_dir)
            except Exception as e:
                self.logger.error("WebDAV rclone 配置失败: %s", e)

        try:
            return StorageMount(MountInfo(
                mount_id=f"webdav_{hashlib.md5(url.encode()).hexdigest()[:8]}",
                mount_type=MountType.CLOUD_WEBDAV,
                path=mount_dir,
                label=f"WebDAV: {url[:40]}",
                device=url,
                cloud_provider="webdav",
                status=MountStatus.ACTIVE,
                last_seen=time.time(),
                cloud_config={"url": url, "username": username},
            ))
        except Exception as e:
            self.logger.error("WebDAV 直连失败: %s", e)
            return None

    def unmount_cloud(self, mount_id: str) -> bool:
        mount = self._cloud_mounts.pop(mount_id, None)
        if mount is None:
            return False

        if mount.info.mount_type == MountType.CLOUD_RCLONE and self._rclone_available:
            try:
                subprocess.run(
                    ["fusermount", "-u", str(mount.info.path)],
                    capture_output=True, timeout=10, check=True,
                )
            except Exception as e:
                _logger.warning("unmount_cloud 执行失败: %s", e)
                try:
                    subprocess.run(
                        ["umount", str(mount.info.path)],
                        capture_output=True, timeout=10,
                    )
                except Exception as e:
                    _logger.warning("unmount_cloud 执行失败: %s", e)

        return True

    def list_rclone_remotes(self) -> List[str]:
        if not self._rclone_available:
            return []
        try:
            result = subprocess.run(
                ["rclone", "listremotes"], capture_output=True, text=True, timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
            )
            return [line.strip().rstrip(':') for line in result.stdout.splitlines() if line.strip()]
        except Exception as e:
            _logger.warning("list_rclone_remotes 执行失败: %s", e)
            return []

    def get_cloud_mounts(self) -> List[StorageMount]:
        return list(self._cloud_mounts.values())

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "rclone_available": self._rclone_available,
            "cloud_mounts": len(self._cloud_mounts),
        }


class WorkspaceManager(BaseModule):
    """工作空间管理器 — 安全 chdir + 断点续传 + 增量同步"""

    def __init__(self, default_workspace: Optional[Path] = None):
        self.logger = logging.getLogger('WorkspaceManager')
        self.default_workspace = default_workspace or Path.home() / "tiandao_workspace"
        self.default_workspace.mkdir(parents=True, exist_ok=True)
        self._current: Optional[Path] = None
        self._workspaces: Dict[str, Path] = {}
        self._upload_tasks: Dict[str, UploadTask] = {}
        self._lock = threading.Lock()

        self.register("default", self.default_workspace)

    def register(self, name: str, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self._workspaces[name] = path

    def switch(self, name: str) -> bool:
        ws = self._workspaces.get(name)
        if ws is None:
            return False
        os.chdir(str(ws))
        self._current = ws
        return True

    def switch_to(self, path: Path) -> bool:
        if not path.exists():
            return False
        os.chdir(str(path))
        self._current = path
        return True

    @property
    def current(self) -> Path:
        return Path.cwd()

    @property
    def workspaces(self) -> Dict[str, Path]:
        return dict(self._workspaces)

    @contextmanager
    def temp_chdir(self, path: Path):
        """临时切换目录，退出后自动恢复"""
        original = Path.cwd()
        try:
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
            os.chdir(str(path))
            yield path
        finally:
            os.chdir(str(original))

    def checksum(self, file_path: Path, algorithm: str = "sha256") -> str:
        h = hashlib.new(algorithm)
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def upload_with_resume(
        self,
        source: Path,
        dest: Path,
        task_id: Optional[str] = None,
        chunk_size: int = 1024 * 1024,
    ) -> UploadTask:
        task_id = task_id or f"upload_{int(time.time() * 1000)}_{hashlib.md5(str(source).encode()).hexdigest()[:6]}"

        if not source.exists():
            raise FileNotFoundError(f"源文件不存在: {source}")

        total = source.stat().st_size
        task = UploadTask(
            task_id=task_id,
            source=source,
            destination=dest,
            total_bytes=total,
            checksum="",
            started_at=time.time(),
        )

        dest.parent.mkdir(parents=True, exist_ok=True)

        start_byte = 0
        if dest.exists():
            existing_size = dest.stat().st_size
            if existing_size < total:
                start_byte = existing_size
            elif existing_size == total:
                task.uploaded_bytes = total
                task.status = "completed"
                task.completed_at = time.time()
                task.checksum = self.checksum(dest)
                return task
            else:
                start_byte = 0

        try:
            mode = "ab" if start_byte > 0 else "wb"
            with open(source, "rb") as src_f, open(dest, mode) as dst_f:
                if start_byte > 0:
                    src_f.seek(start_byte)

                task.uploaded_bytes = start_byte
                while True:
                    chunk = src_f.read(chunk_size)
                    if not chunk:
                        break
                    dst_f.write(chunk)
                    task.uploaded_bytes += len(chunk)

            task.status = "completed"
            task.completed_at = time.time()
            task.checksum = self.checksum(dest)
        except Exception as e:
            task.status = "failed"
            self.logger.error("上传中断: %s (已完成 %.1f%%)", e, task.progress * 100)

        with self._lock:
            self._upload_tasks[task_id] = task

        return task

    def sync_directory(
        self,
        source: Path,
        dest: Path,
        strategy: SyncStrategy = SyncStrategy.INCREMENTAL,
        delete_extra: bool = False,
    ) -> Dict[str, int]:
        result = {"copied": 0, "skipped": 0, "deleted": 0, "errors": 0}

        if not source.exists():
            return result

        dest.mkdir(parents=True, exist_ok=True)

        src_files = {f.relative_to(source): f for f in source.rglob("*") if f.is_file()}
        dst_files = {f.relative_to(dest): f for f in dest.rglob("*") if f.is_file()}

        for rel_path, src_file in src_files.items():
            dst_file = dest / rel_path
            if strategy == SyncStrategy.INCREMENTAL:
                if dst_file.exists() and dst_file.stat().st_mtime >= src_file.stat().st_mtime:
                    result["skipped"] += 1
                    continue
            if strategy == SyncStrategy.FULL or not dst_file.exists():
                try:
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                    result["copied"] += 1
                except Exception as e:
                    _logger.warning("sync_directory 执行失败: %s", e)
                    result["errors"] += 1

        if delete_extra:
            for rel_path in dst_files:
                if rel_path not in src_files:
                    try:
                        (dest / rel_path).unlink()
                        result["deleted"] += 1
                    except Exception as e:
                        _logger.warning("sync_directory 执行失败: %s", e)
                        result["errors"] += 1

        return result

    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            tasks_status = {}
            for t in self._upload_tasks.values():
                tasks_status[t.task_id] = t.status
        return {
            "workspaces": list(self._workspaces.keys()),
            "current": str(self.current),
            "upload_tasks": tasks_status,
        }


class UnifiedStorageHub(BaseModule):
    """统一存储中枢 — 整合扫描/挂载/云盘/工作空间"""

    def __init__(self, default_workspace: Optional[Path] = None):
        self.scanner = DriveScanner()
        self.cloud = CloudStorageAdapter()
        self.workspace = WorkspaceManager(default_workspace)
        self.logger = logging.getLogger('UnifiedStorageHub')
        self._custom_mounts: Dict[str, StorageMount] = {}

    # ── 挂载管理 ──

    def mount_local(self, path: Path, label: str = "") -> StorageMount:
        mid = f"custom_{hashlib.md5(str(path).encode()).hexdigest()[:6]}"
        mount = StorageMount(MountInfo(
            mount_id=mid, mount_type=MountType.LOCAL,
            path=path, label=label or path.name,
            status=MountStatus.ACTIVE, last_seen=time.time(),
        ))
        mount.refresh_info()
        self._custom_mounts[mid] = mount
        return mount

    def mount_usb(self, path: Path, label: str = "") -> StorageMount:
        mid = f"usb_{hashlib.md5(str(path).encode()).hexdigest()[:6]}"
        mount = StorageMount(MountInfo(
            mount_id=mid, mount_type=MountType.USB,
            path=path, label=label or path.name,
            removable=True, last_seen=time.time(),
        ))
        mount.refresh_info()
        self._custom_mounts[mid] = mount
        return mount

    def mount_cloud_rclone(self, remote: str, remote_path: str = "",
                           mount_point: Optional[Path] = None) -> Optional[StorageMount]:
        return self.cloud.mount_rclone(remote, remote_path, mount_point)

    def mount_cloud_webdav(self, url: str, username: str = "", password: str = "",
                           mount_point: Optional[Path] = None) -> Optional[StorageMount]:
        return self.cloud.mount_webdav(url, username, password, mount_point)

    def unmount(self, mount_id: str) -> bool:
        if mount_id in self._custom_mounts:
            del self._custom_mounts[mount_id]
            return True
        return self.cloud.unmount_cloud(mount_id)

    # ── 查询 ──

    def list_all_mounts(self) -> List[StorageMount]:
        all_mounts = self.scanner.list_mounts()
        all_mounts.extend(self.cloud.get_cloud_mounts())
        all_mounts.extend(self._custom_mounts.values())
        return sorted(all_mounts, key=lambda m: m.info.path)

    def get_mount(self, mount_id: str) -> Optional[StorageMount]:
        m = self.scanner.get_mount(mount_id)
        if m:
            return m
        m = self._custom_mounts.get(mount_id)
        if m:
            return m
        for cm in self.cloud.get_cloud_mounts():
            if cm.info.mount_id == mount_id:
                return cm
        return None

    def find_usb_sticks(self) -> List[StorageMount]:
        return self.scanner.get_usb_mounts()

    # ── 文件操作（快捷方式） ──

    def read_file(self, mount_id: str, relative_path: str) -> Optional[bytes]:
        mount = self.get_mount(mount_id)
        return mount.read_bytes(relative_path) if mount else None

    def write_file(self, mount_id: str, relative_path: str, data: bytes) -> bool:
        mount = self.get_mount(mount_id)
        return mount.write_bytes(relative_path, data) if mount else False

    def copy_between(self, src_mount_id: str, src_path: str,
                     dst_mount_id: str, dst_path: str) -> bool:
        src_mount = self.get_mount(src_mount_id)
        dst_mount = self.get_mount(dst_mount_id)
        if not src_mount or not dst_mount:
            return False
        data = src_mount.read_bytes(src_path)
        if data is None:
            return False
        return dst_mount.write_bytes(dst_path, data)

    # ── 统计 ──

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "scanner": self.scanner.get_statistics(),
            "cloud": self.cloud.get_statistics(),
            "workspace": self.workspace.get_statistics(),
            "custom_mounts": len(self._custom_mounts),
        }

    def get_health_report(self) -> Dict[str, Any]:
        mounts = self.list_all_mounts()
        total = len(mounts)
        active = sum(1 for m in mounts if m.info.is_healthy)
        low_space = [m.info.display_name for m in mounts if m.info.free_gb < 1.0]
        return {
            "mounts_total": total,
            "mounts_active": active,
            "mounts_healthy_ratio": active / max(total, 1),
            "low_space_warnings": low_space,
            "rclone_ready": self.cloud.rclone_available,
            "psutil_ready": HAS_PSUTIL,
        }


__all__ = [
    "CloudStorageAdapter",
    "WorkspaceManager",
    "UnifiedStorageHub"
]

