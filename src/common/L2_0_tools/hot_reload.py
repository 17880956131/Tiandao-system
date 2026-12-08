# -*- coding: utf-8 -*-
"""
热加载管理器 - 负责监控文件变更并触发重新加载,支持异步回调函数
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import time
import threading
import asyncio
import hashlib
import logging
from typing import Dict, Any, Callable, Optional
from pathlib import Path


class HotReloadManager(ToolBase):
    """
    热加载管理器
    监控配置文件,权重文件和数据文件的变更
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.monitors = []
        self.is_running = False
        self._stop_event = threading.Event()
        self._reload_thread = None
        self.reload_interval = 5.0
        self.min_interval = 0.5
        self.max_interval = 10.0
        self.resource_cache = {}
        self.max_cache_size = 100
        self.pending_changes = []
        self.batch_update_interval = 0.5
        self.last_batch_update = time.time()
        self.rollback_data = {}
        self.version_info = {}
        self.update_progress = {}
        self.status_callbacks = []

    def add_monitor(self, name: str, path: str, reload_callback: Callable,
                    version: Optional[str] = None,
                    resource_type: str = 'file'):
        """添加文件监控"""
        monitor = {
            'name': name,
            'path': Path(path),
            'callback': reload_callback,
            'last_modified': self._get_last_modified(path),
            'last_hash': self._get_file_hash(path),
            'version': version,
            'resource_type': resource_type,
            'check_interval': self.reload_interval,
            'last_check': time.time(),
            'success_count': 0,
            'error_count': 0,
        }
        self.monitors.append(monitor)
        self.logger.info("[HotReload] 添加监控: %s -> %s", name, path)

    def start(self):
        """启动热加载监控"""
        if self.is_running:
            self.logger.info("[HotReload] 热加载已经在运行")
            return

        self.is_running = True
        self._stop_event.clear()

        def _monitor_loop():
            while not self._stop_event.is_set():
                self._check_all_files()
                self._process_pending_changes()
                time.sleep(self.reload_interval)

        self._reload_thread = threading.Thread(
            target=_monitor_loop, daemon=True)
        self._reload_thread.start()
        self.logger.info("[HotReload] 热加载已启动,检查间隔 %s秒", self.reload_interval)

    def stop(self):
        """停止热加载监控"""
        if not self.is_running:
            return

        self._stop_event.set()
        if self._reload_thread:
            self._reload_thread.join(timeout=1.0)
        self.is_running = False
        self.logger.info("[HotReload] 热加载已停止")

    def _check_all_files(self):
        """检查所有监控文件是否变更"""
        current_time = time.time()

        for monitor in self.monitors:
            if current_time - monitor['last_check'] < monitor['check_interval']:
                continue

            monitor['last_check'] = current_time

            current_mtime = self._get_last_modified(monitor['path'])
            current_hash = self._get_file_hash(monitor['path'])

            if current_mtime != monitor['last_modified'] or current_hash != monitor['last_hash']:
                self.logger.info("[HotReload] 检测到文件变更: %s", monitor['name'])

                self.pending_changes.append({
                    'monitor': monitor,
                    'current_mtime': current_mtime,
                    'current_hash': current_hash,
                    'timestamp': current_time,
                })

    def _process_pending_changes(self):
        """处理待处理的变更"""
        current_time = time.time()

        if not self.pending_changes:
            return

        if current_time - self.last_batch_update >= self.batch_update_interval:
            changes_to_process = self.pending_changes.copy()
            self.pending_changes.clear()
            self.last_batch_update = current_time

            for change in changes_to_process:
                self._process_single_change(change)

    def _process_single_change(self, change: Dict[str, Any]):
        """处理单个变更"""
        monitor = change['monitor']
        current_mtime = change['current_mtime']
        current_hash = change['current_hash']

        self._save_rollback_data(monitor)

        self.update_progress[monitor['name']] = {
            'status': 'updating', 'progress': 0}
        self._notify_status_change()

        try:
            callback = monitor['callback']
            if asyncio.iscoroutinefunction(callback):
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                loop.run_until_complete(callback())
            else:
                callback()

            monitor['last_modified'] = current_mtime
            monitor['last_hash'] = current_hash
            monitor['success_count'] += 1

            self._adjust_check_interval(monitor, success=True)

            self.update_progress[monitor['name']] = {
                'status': 'completed', 'progress': 100}
            self._notify_status_change()

            self.logger.info("[HotReload] 成功重新加载: %s", monitor['name'])

        except Exception as e:
            self._rollback_change(monitor)

            monitor['error_count'] += 1

            self._adjust_check_interval(monitor, success=False)

            self.update_progress[monitor['name']] = {
                'status': 'failed', 'progress': 0, 'error': str(e)}
            self._notify_status_change()

            self.logger.error("[HotReload] 重新加载失败: %s, 错误: %s", monitor['name'], e)

    def _get_last_modified(self, path: Path) -> float:
        """获取文件最后修改时间"""
        try:
            if path.exists():
                return path.stat().st_mtime
            return 0.0
        except Exception:
            return 0.0

    def _get_file_hash(self, path: Path) -> str:
        """获取文件哈希值"""
        try:
            if path.exists() and path.is_file():
                with open(path, 'rb') as f:
                    return hashlib.md5(f.read()).hexdigest()
            return ''
        except Exception:
            return ''

    def _save_rollback_data(self, monitor: Dict[str, Any]):
        """保存回滚数据"""
        self.rollback_data[monitor['name']] = {
            'last_modified': monitor['last_modified'],
            'last_hash': monitor['last_hash'],
            'timestamp': time.time()
        }

    def _rollback_change(self, monitor: Dict[str, Any]):
        """回滚变更"""
        if monitor['name'] in self.rollback_data:
            rollback_info = self.rollback_data[monitor['name']]
            monitor['last_modified'] = rollback_info['last_modified']
            monitor['last_hash'] = rollback_info['last_hash']
            self.logger.info("[HotReload] 已回滚: %s", monitor['name'])

    def _adjust_check_interval(self, monitor: Dict[str, Any], success: bool):
        """智能调整检查间隔"""
        if success:
            new_interval = min(
                monitor['check_interval'] * 1.1, self.max_interval)
        else:
            new_interval = max(
                monitor['check_interval'] * 0.8, self.min_interval)

        monitor['check_interval'] = new_interval

    def _notify_status_change(self):
        """通知状态变更"""
        for callback in self.status_callbacks:
            try:
                callback(self.get_status())
            except Exception as e:
                self.logger.error("[HotReload] 通知状态变更失败: %s", e)

    def add_status_callback(self, callback: Callable):
        """添加状态回调函数"""
        self.status_callbacks.append(callback)

    def remove_status_callback(self, callback: Callable):
        """移除状态回调函数"""
        if callback in self.status_callbacks:
            self.status_callbacks.remove(callback)

    def get_status(self) -> Dict[str, Any]:
        """获取热加载管理器状态"""
        return {
            'is_running': self.is_running,
            'monitors_count': len(self.monitors),
            'reload_interval': self.reload_interval,
            'monitored_files': [m['name'] for m in self.monitors],
            'pending_changes': len(self.pending_changes),
            'cache_size': len(self.resource_cache),
            'update_progress': self.update_progress,
            'version_info': self.version_info,
        }

    def set_reload_interval(self, interval: float):
        """设置检查间隔"""
        self.reload_interval = max(
            self.min_interval, min(interval, self.max_interval))
        self.logger.info("[HotReload] 检查间隔已设置为 %s秒", interval)

    def clear_cache(self):
        """清空缓存"""
        self.resource_cache.clear()
        self.logger.info("[HotReload] 缓存已清空")

    def set_cache_size(self, size: int):
        """设置缓存大小"""
        self.max_cache_size = size
        while len(self.resource_cache) > self.max_cache_size:
            oldest_key = next(iter(self.resource_cache))
            del self.resource_cache[oldest_key]
        self.logger.info("[HotReload] 缓存大小已设置为 %s", size)

    def add_to_cache(self, key: str, value: Any, ttl: Optional[float] = None):
        """添加到缓存"""
        if len(self.resource_cache) >= self.max_cache_size:
            oldest_key = next(iter(self.resource_cache))
            del self.resource_cache[oldest_key]

        self.resource_cache[key] = {
            'value': value,
            'timestamp': time.time(),
            'ttl': ttl,
        }

    def get_from_cache(self, key: str) -> Optional[Any]:
        """从缓存获取"""
        if key in self.resource_cache:
            item = self.resource_cache[key]
            if item['ttl'] and time.time() - item['timestamp'] > item['ttl']:
                del self.resource_cache[key]
                return None
            return item['value']
        return None

    def remove_from_cache(self, key: str):
        """从缓存移除"""
        if key in self.resource_cache:
            del self.resource_cache[key]


hot_reload_manager = HotReloadManager()
