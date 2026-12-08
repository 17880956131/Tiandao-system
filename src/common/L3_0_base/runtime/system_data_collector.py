# -*- coding: utf-8 -*-
"""
天道系统 — 系统数据采集器
================================================
SystemDataCollector: 全链路数据采集器

P349 系统全链路数据采集与清洗训练专项
创建时间：2026-09-20
"""
from __future__ import annotations

import logging
import os  # [P780 B3修复] 原缺失 import os——collect_hardware_data() 用 os.name/os.cpu_count()
           #   触发 NameError 被内层 try 吞掉→hardware 恒为 {}（Windows 生产实证 hardware={}）
import time
from typing import Any, Dict, Optional

_logger = logging.getLogger("SystemDataCollector")


class SystemDataCollector:
    """系统数据采集器

    定期采集系统运行数据，包括：
    - 第 1 层：硬件数据（CPU/内存/磁盘/网络/GPU/NPU）
    - 第 2 层：服务数据（API 请求 / 服务调用）
    - 第 3 层：应用数据（组件执行 / 模块调用）
    - 第 4 层：业务数据（用户输入 / 模型推理）
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """初始化数据采集器

        Args:
            config: 采集配置
        """
        self.config = config or {}
        self.sample_interval = self.config.get('sample_interval', 1.0)
        self._last_sample_time = 0.0
        self._buffer = []
        self._max_buffer_size = self.config.get('max_buffer_size', 1000)

        # [P800] CPU% 差分状态——GetSystemTimes 累计计数器差值
        # 首次调用为基线（返回 0.0），后续调用计算两次采样间 CPU%
        self._last_cpu_idle: Optional[int] = None
        self._last_cpu_kernel: Optional[int] = None
        self._last_cpu_user: Optional[int] = None

        # 采集开关
        self._collect_hardware = self.config.get('hardware', {}).get('enabled', True)
        self._collect_services = self.config.get('services', {}).get('enabled', True)
        self._collect_application = self.config.get('application', {}).get('enabled', True)
        self._collect_business = self.config.get('business', {}).get('enabled', True)

        _logger.info(
            "[SystemDataCollector] 初始化完成: interval=%.1fs, hardware=%s, services=%s, application=%s, business=%s",
            self.sample_interval,
            self._collect_hardware,
            self._collect_services,
            self._collect_application,
            self._collect_business,
        )

    def collect_hardware_data(self) -> Dict[str, Any]:
        """采集硬件数据"""
        data = {}

        try:
            if os.name == "nt":
                # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）：
                # CPU 用 os 直读；内存 ctypes；磁盘/网络非进程/内存类保守 0。
                # [P800] CPU% 真实采集：GetSystemTimes 累计计数器差分
                #   口径：两次 collect() 调用间的平均 CPU 使用率（窗口均值）
                #   首次调用=基线（返回 0.0），后续调用返回真实差值
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                _cpu_t = _w32.cpu_times()
                _cpu_pct = 0.0
                if _cpu_t is not None:
                    _idle, _kern, _user = _cpu_t
                    if self._last_cpu_idle is not None:
                        _d_idle = _idle - self._last_cpu_idle
                        _d_total = (_kern - self._last_cpu_kernel) + (_user - self._last_cpu_user)
                        if _d_total > 0:
                            _cpu_pct = max(0.0, min(100.0, 100.0 * (1.0 - _d_idle / _d_total)))
                    self._last_cpu_idle = _idle
                    self._last_cpu_kernel = _kern
                    self._last_cpu_user = _user
                data['cpu'] = {
                    'usage_percent': _cpu_pct,
                    'cores': os.cpu_count() or 0,
                    'threads': os.cpu_count() or 0,
                    'freq_mhz': 0.0,
                }
                data['memory'] = {
                    'total_gb': (_st[0] / (1024 ** 3)) if _st else 0.0,
                    'available_gb': (_st[1] / (1024 ** 3)) if _st else 0.0,
                    'used_percent': float(_st[2]) if _st else 0.0,
                }
                data['disk'] = {'total_gb': 0.0, 'free_gb': 0.0, 'used_percent': 0.0}
                data['network'] = {'bytes_sent': 0, 'bytes_recv': 0, 'packets_sent': 0, 'packets_recv': 0}
            else:
                import psutil
                # CPU
                data['cpu'] = {
                    'usage_percent': psutil.cpu_percent(interval=0.1),
                    'cores': psutil.cpu_count(logical=False),
                    'threads': psutil.cpu_count(logical=True),
                    'freq_mhz': psutil.cpu_freq().current if psutil.cpu_freq() else 0.0,
                }
                # 内存
                mem = psutil.virtual_memory()
                data['memory'] = {
                    'total_gb': mem.total / (1024 ** 3),
                    'available_gb': mem.available / (1024 ** 3),
                    'used_percent': mem.percent,
                }
                # 磁盘
                disk = psutil.disk_usage('/')
                data['disk'] = {
                    'total_gb': disk.total / (1024 ** 3),
                    'free_gb': disk.free / (1024 ** 3),
                    'used_percent': (disk.used / disk.total) * 100,
                }
                # 网络
                net = psutil.net_io_counters()
                data['network'] = {
                    'bytes_sent': net.bytes_sent,
                    'bytes_recv': net.bytes_recv,
                    'packets_sent': net.packets_sent,
                    'packets_recv': net.packets_recv,
                }

        except ImportError:
            _logger.debug("[SystemDataCollector] psutil 未安装，跳过硬件数据采集")
        except Exception as e:
            _logger.debug("[SystemDataCollector] 硬件数据采集失败: %s", e)

        return data

    def collect_application_data(self, orch: Any = None) -> Dict[str, Any]:
        """采集应用运行数据"""
        data = {}

        if orch is None:
            return data

        try:
            # 训练指标
            if hasattr(orch, 'replay') and hasattr(orch.replay, 'current_step'):
                data['training'] = {
                    'step': orch.replay.current_step,
                }

            # 概念数量
            if hasattr(orch, 'H') and orch.H is not None:
                try:
                    data['concepts'] = {
                        'count': len(getattr(orch.H, '_basis', {})),
                    }
                except Exception as e:
                    _logger.debug("collect_application_data 操作失败: %s", e)

        except Exception as e:
            _logger.debug("[SystemDataCollector] 应用数据采集失败: %s", e)

        return data

    def collect_business_data(self, orch: Any = None) -> Dict[str, Any]:
        """采集团业务操作数据"""
        data = {}

        if orch is None:
            return data

        try:
            # 最近损失
            recent_losses = getattr(orch.replay, '_recent_losses', [])
            if recent_losses:
                data['loss'] = {
                    'latest': recent_losses[-1],
                    'avg_20': sum(recent_losses[-20:]) / len(recent_losses[-20:]),
                }

        except Exception as e:
            _logger.debug("[SystemDataCollector] 业务数据采集失败: %s", e)

        return data

    def collect(self, orch: Any = None) -> Dict[str, Any]:
        """采集全部数据

        Args:
            orch: orchestrator 实例

        Returns:
            采集到的数据
        """
        now = time.time()

        # 检查采样间隔
        if now - self._last_sample_time < self.sample_interval:
            return {}

        self._last_sample_time = now

        data = {
            'timestamp': now,
        }

        # 第 1 层：硬件数据
        if self._collect_hardware:
            data['hardware'] = self.collect_hardware_data()

        # 第 3 层：应用数据
        if self._collect_application:
            data['application'] = self.collect_application_data(orch)

        # 第 4 层：业务数据
        if self._collect_business:
            data['business'] = self.collect_business_data(orch)

        # 加入缓冲区
        self._buffer.append(data)
        if len(self._buffer) > self._max_buffer_size:
            self._buffer = self._buffer[-self._max_buffer_size:]

        return data

    def get_buffer(self) -> list:
        """获取缓冲区数据"""
        return self._buffer.copy()

    def clear_buffer(self):
        """清空缓冲区"""
        self._buffer.clear()
