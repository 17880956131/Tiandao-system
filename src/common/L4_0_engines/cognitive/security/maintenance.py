"""
maintenance.py
自维护系统
自动清理、备份、优化
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING
_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from common.L4_0_engines.cognitive.security.matrix import IsolatedServiceMatrix

_l = logging.getLogger(__name__)


class SelfMaintenanceSystem(BaseModule):
    """
    自维护系统
    自动清理、备份、优化
    """

    def __init__(self, service_matrix: "IsolatedServiceMatrix"):
        self.service_matrix = service_matrix
        self.running = False

        self.maintenance_tasks = []

        self.thresholds = {
            'max_users': 100000,
            'max_db_size_mb': 1000,
            'max_inactive_days': 30
        }

    def start(self):
        """启动自维护"""
        self.running = True

        def maintenance_loop():
            while self.running:
                time.sleep(3600)

                self._cleanup_inactive_users()
                self._vacuum_databases()
                self._backup()
                self._health_check()

        thread = threading.Thread(target=maintenance_loop, daemon=True)
        thread.start()

        print("🔧 自维护系统已启动")

    def _cleanup_inactive_users(self):
        """清理不活跃用户"""
        inactive_threshold = time.time() - self.thresholds['max_inactive_days'] * 86400

        user_dir = Path("./user_data")
        if not user_dir.exists():
            return

        cleaned = 0

        for user_path in user_dir.iterdir():
            if user_path.is_dir():
                db_file = user_path / "cognitive.db"
                if db_file.exists():
                    try:
                        conn = sqlite3.connect(db_file)
                        cursor = conn.cursor()
                        cursor.execute('SELECT value FROM user_state WHERE key = ?',
                                      ('cognitive_state',))
                        row = cursor.fetchone()
                        conn.close()

                        if row:
                            state = json.loads(row[0])
                            last_active = state.get('last_active', 0)

                            if last_active < inactive_threshold:
                                self._archive_user(user_path.name)
                                shutil.rmtree(user_path)
                                cleaned += 1
                    except Exception as e:
                        _l.debug("pks-maint-1: %s", e)

        if cleaned > 0:
            print(f"🧹 清理 {cleaned} 个不活跃用户")

    def _archive_user(self, user_id: str):
        """归档用户数据"""
        archive_path = Path(f"./archive/{user_id}_{int(time.time())}")
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copytree(f"./user_data/{user_id}", archive_path)
        except Exception as e:
            _l.debug("pks-maint-2: %s", e)

    def _vacuum_databases(self):
        """压缩数据库"""
        user_dir = Path("./user_data")
        if not user_dir.exists():
            return

        for user_path in user_dir.iterdir():
            if user_path.is_dir():
                db_file = user_path / "cognitive.db"
                if db_file.exists():
                    size_mb = db_file.stat().st_size / (1024 * 1024)
                    if size_mb > self.thresholds['max_db_size_mb']:
                        try:
                            conn = sqlite3.connect(db_file)
                            conn.execute("VACUUM")
                            conn.close()
                            print(f"📦 压缩数据库: {user_path.name} ({size_mb:.1f}MB)")
                        except Exception as e:
                            _l.debug("pks-maint-3: %s", e)

    def _backup(self):
        """备份"""
        backup_dir = Path(f"./backups/{int(time.time())}")
        backup_dir.parent.mkdir(parents=True, exist_ok=True)

        user_data_dir = Path("./user_data")
        if user_data_dir.exists():
            try:
                shutil.copytree("./user_data", backup_dir)
            except Exception as e:
                _l.debug("pks-maint-4: %s", e)

        backup_path = Path("./backups")
        if backup_path.exists():
            backups = sorted(backup_path.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            for old_backup in backups[7:]:
                try:
                    shutil.rmtree(old_backup)
                except Exception as e:
                    _l.debug("pks-maint-5: %s", e)

    def _health_check(self):
        """健康检查"""
        try:
            if os.name == "nt":
                # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）：
                # 内存 ctypes 直读；CPU/磁盘非进程/内存类保守 0。
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                cpu_percent = 0
                memory_pct = float(_st[2]) if _st else 0
                disk_percent = 0
            else:
                import psutil
                cpu_percent = psutil.cpu_percent()
                memory = psutil.virtual_memory()
                disk = psutil.disk_usage('/')
                memory_pct = memory.percent
                disk_percent = disk.percent

            status = {
                'cpu_percent': cpu_percent,
                'memory_percent': memory_pct,
                'disk_percent': disk_percent,
                'timestamp': time.time()
            }

            if cpu_percent > 80:
                print(f"⚠️ CPU 使用率过高: {cpu_percent}%")
            if memory_pct > 80:
                print(f"⚠️ 内存使用率过高: {memory_pct}%")
            if disk_percent > 80:
                print(f"⚠️ 磁盘使用率过高: {disk_percent}%")

            log_dir = Path("./logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "health.json", 'w') as f:
                json.dump(status, f)

        except ImportError as e:
            _logger.debug("_health_check 执行失败: %s", e)
            _l.debug("psutil not available for health check")


__all__ = ['SelfMaintenanceSystem']
