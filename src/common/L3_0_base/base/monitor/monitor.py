# -*- coding: utf-8 -*-
"""监控器基类 — 统一系统监控/健康检查/性能追踪等监控器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 6+ 监控器实现的共同接口
  - 与 BaseLifecycleManager 协同管理监控生命周期
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseMonitor(BaseModule):
    """监控器基类

    所有具体监控器（系统监控/健康检查/性能追踪/状态观测等）应继承此类，
    并实现抽象方法 `monitor`。不同方向的差异通过 `monitor_type` 配置区分，
    禁止为每种监控类型创建独立基类（规则 J）。

    与 BaseLifecycleManager 的协同:
        - BaseLifecycleManager: 管理 start/stop/reset 生命周期
        - BaseMonitor: 提供具体监控逻辑（采集指标/检查状态）

    用法:
        class SystemMonitor(BaseMonitor):
            def __init__(self):
                super().__init__(monitor_type="system")

            def monitor(self):
                # 具体监控逻辑
                self._metrics["cpu_usage"] = ...
                return self._metrics
    """

    def __init__(
        self,
        monitor_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not monitor_type or not isinstance(monitor_type, str):
            raise ValueError(
                f"monitor_type 必须为非空字符串, 当前: {monitor_type}"
            )
        self.monitor_type = monitor_type
        # 监控指标缓存
        self._metrics: Dict[str, Any] = {}
        # 监控状态
        self._is_monitoring = False

    def monitor(self) -> Dict[str, Any]:
        """监控入口 — 子类必须实现

        Returns:
            监控指标字典（键为指标名，值为指标值）

        Note:
            子类应在 monitor 内部把指标写入 self._metrics,
            以便 get_metrics() 能返回正确结果。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 monitor()"
        )

    def get_monitor_type(self) -> str:
        """返回监控器类型标识"""
        return self.monitor_type

    def get_metrics(self) -> Dict[str, Any]:
        """返回最近一次监控的指标快照"""
        return dict(self._metrics)

    def is_monitoring(self) -> bool:
        """返回当前是否正在监控"""
        return self._is_monitoring

    def start(self) -> None:
        """开始监控"""
        self._is_monitoring = True

    def stop(self) -> None:
        """停止监控"""
        self._is_monitoring = False

    def forward(self) -> Dict[str, Any]:
        """forward 调用 monitor, 兼容 nn.Module 风格调用"""
        return self.monitor()


__all__ = ["BaseMonitor"]