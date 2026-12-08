# -*- coding: utf-8 -*-
"""mcp_hub_rescan_mixin.py — P839 MCPHub 周期自动 rescan 线程 Mixin。

把 P839 §五 限制#2 落地：MCPHub 无生命周期循环，本 Mixin 以 daemon 线程
（惯例对齐 distributed/compute/master_server.py：threading.Thread(target=...,
daemon=True).start()）周期执行 rescan()→discover()——先解绑失联服务（rescan），
再重探死 key 复活与发现新服务（discover）。rescan_interval_seconds>0 生效。

设计约束（P145/P168/P363）：
  - 纯 Mixin 挂接 MCPHub，不新建独立模块；线程体只调 self.rescan()/self.discover()
    （二者内部已 L8 降级），不直接碰 _tool_handlers 以外的状态；
  - L8：线程体内任何异常不外抛、不影响主链路；间隔钳制 max(1.0, cfg) 防热循环；
    stop Event 提供 _disco_stop_periodic() 停止句柄（daemon 线程进程退出自然回收）；
  - interval<=0 或 discovery.enabled=false 时不启动线程（0=关闭）。

作者：徐源泽 + AI 辅助；生成日期：2026-10-20；
工具来源：豆包（生成模型版本不可见，如实标注，不编造模型名）；
AI 代理标识：本文件由 AI 代理按 P168 Mixin 扩展范式生成。
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Dict

logger = logging.getLogger("MCPHub")


class MCPHubRescanMixin:
    """MCPHub 周期自动 rescan 线程 Mixin（P839）。"""

    def _rescan_post_init(self, cfg: Dict[str, Any]) -> None:
        """从 mcp.discovery.rescan_interval_seconds 启动周期线程（>0 生效）。"""
        try:
            dcfg = dict(cfg.get("discovery", {}) or {})
            self._disco_rescan_stop = threading.Event()
            self._disco_rescan_thread = None
            interval = float(dcfg.get("rescan_interval_seconds", 300))
            if not bool(dcfg.get("enabled", True)) or interval <= 0:
                return  # discovery 关闭或 interval<=0 → 不启动（0=关闭）
            self._disco_rescan_interval = max(1.0, interval)  # 钳制防热循环
            self._disco_rescan_thread = threading.Thread(
                target=self._disco_rescan_loop, name="mcp-discovery-rescan",
                daemon=True)
            self._disco_rescan_thread.start()
            logger.info("MCPHub 周期 rescan 线程已启动（间隔 %.1fs）",
                        self._disco_rescan_interval)
        except Exception as e:  # noqa: BLE001 — L8 线程启动失败不崩主链路
            logger.warning("MCPHub 周期 rescan 线程启动失败（L8 降级）: %s", e)

    def _disco_rescan_loop(self) -> None:
        """周期循环：rescan（解绑失联）→ discover（死 key 复活/新服务发现）。"""
        stop = getattr(self, "_disco_rescan_stop", None)
        while stop is not None and not stop.wait(
                getattr(self, "_disco_rescan_interval", 300.0)):
            try:
                self.rescan()
                self.discover()
            except Exception as e:  # noqa: BLE001 — L8 周期异常不外抛
                logger.warning("_disco_rescan_loop 执行失败: %s", e)

    def _disco_stop_periodic(self) -> None:
        """停止句柄：置 stop Event（daemon 线程进程退出自然回收）。"""
        stop = getattr(self, "_disco_rescan_stop", None)
        if stop is not None:
            stop.set()


__all__ = ["MCPHubRescanMixin"]
