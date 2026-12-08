# -*- coding: utf-8 -*-
"""TerminalOrchestrator — 终端编排器

参考设计：Scritty 三接口共享服务
- Terminal Panel（终端面板）：快捷键操作入口
- MCP Server（协议服务）：MCP协议接口
- CLI（命令行接口）：命令行操作

统一入口管理用户交互，支持状态分发和接口路由。

架构：
  ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
  │ 快捷键面板   │────▶│  路由分发   │────▶│  状态管理   │
  │ Ctrl+Shift+M│     │ (动作→接口) │     │ (状态同步)  │
  └─────────────┘     └─────────────┘     └─────────────┘
         │                   │
         ▼                   ▼
  ┌─────────────┐     ┌─────────────┐
  │ MCP Server  │     │  CLI接口    │
  │ 协议服务    │     │ 命令行     │
  └─────────────┘     └─────────────┘
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule


import logging
_logger = logging.getLogger(__name__)
class InterfaceType(str, Enum):
    """接口类型"""
    TERMINAL_PANEL = "terminal_panel"
    MCP_SERVER = "mcp_server"
    CLI = "cli"


class ActionRoute:
    """动作路由记录

    记录动作名称、目标接口、处理器和元数据。
    """

    def __init__(
        self,
        action: str,
        interface: InterfaceType,
        handler: Callable,
        description: str = "",
        requires_confirm: bool = False,
    ):
        self.action = action
        self.interface = interface
        self.handler = handler
        self.description = description
        self.requires_confirm = requires_confirm

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "interface": self.interface.value,
            "description": self.description,
            "requires_confirm": self.requires_confirm,
        }


class TerminalOrchestrator(BaseModule):
    """终端编排器

    功能：
    - 管理三种接口的统一访问和路由
    - 快捷键注册与响应
    - 状态同步与分发
    - 动作审计日志
    - 接口健康检查

    参考：
    - Scritty: Ctrl+Shift+M 终端面板 + MCP Server + CLI
    """

    def __init__(
        self,
        shortcuts: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.shortcuts = shortcuts or {
            "search": "Ctrl+Shift+M",
            "snapshot": "Ctrl+Shift+S",
            "restore": "Ctrl+Shift+R",
            "status": "Ctrl+Shift+T",
        }

        # 路由表: action -> ActionRoute
        self._routes: Dict[str, ActionRoute] = {}

        # 接口状态
        self._interface_status: Dict[InterfaceType, Dict[str, Any]] = {
            InterfaceType.TERMINAL_PANEL: {"active": False, "last_used": 0.0},
            InterfaceType.MCP_SERVER: {"active": False, "last_used": 0.0},
            InterfaceType.CLI: {"active": False, "last_used": 0.0},
        }

        # 当前激活的接口
        self._active_interface: Optional[InterfaceType] = None

        # 审计日志
        self._audit_log: List[Dict[str, Any]] = []
        self._max_audit_log: int = 1000

        # 统计
        self._stats = {
            "total_actions": 0,
            "shortcut_triggers": 0,
            "mcp_requests": 0,
            "cli_commands": 0,
            "errors": 0,
        }

    def register_route(
        self,
        action: str,
        interface: InterfaceType,
        handler: Callable,
        description: str = "",
        requires_confirm: bool = False,
    ) -> None:
        """注册动作路由

        Args:
            action: 动作名称
            interface: 目标接口类型
            handler: 处理函数
            description: 动作描述
            requires_confirm: 是否需要确认
        """
        self._routes[action] = ActionRoute(
            action=action,
            interface=interface,
            handler=handler,
            description=description,
            requires_confirm=requires_confirm,
        )

    def unregister_route(self, action: str) -> bool:
        """注销动作路由"""
        if action in self._routes:
            del self._routes[action]
            return True
        return False

    def route(
        self,
        action: str,
        interface: Optional[InterfaceType] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[bool, Any]:
        """路由并执行动作

        Args:
            action: 动作名称
            interface: 指定接口（None则使用注册时的默认接口）
            *args, **kwargs: 传递给处理器的参数

        Returns:
            (success, result)
        """
        route = self._routes.get(action)
        if route is None:
            self._stats["errors"] += 1
            self._log_audit(action, False, "route_not_found")
            return False, None

        target_interface = interface or route.interface

        try:
            result = route.handler(*args, **kwargs)
            self._stats["total_actions"] += 1
            self._update_interface_status(target_interface)
            self._log_audit(action, True, target_interface.value)
            return True, result
        except Exception as e:
            self._stats["errors"] += 1
            self._log_audit(action, False, target_interface.value, str(e))
            return False, None

    def trigger(self, action: str, *args: Any, **kwargs: Any) -> Any:
        """触发动作（兼容旧接口）"""
        success, result = self.route(action, *args, **kwargs)
        return result if success else None

    def handle_shortcut(self, key_combo: str) -> Tuple[bool, Optional[str]]:
        """处理快捷键

        Args:
            key_combo: 按键组合

        Returns:
            (是否成功处理, 触发的动作名)
        """
        for action, shortcut in self.shortcuts.items():
            if key_combo == shortcut:
                success, _ = self.route(action)
                if success:
                    self._stats["shortcut_triggers"] += 1
                return success, action
        return False, None

    def register_shortcut(self, action: str, key_combo: str) -> None:
        """注册快捷键"""
        self.shortcuts[action] = key_combo

    def list_routes(self) -> List[Dict[str, Any]]:
        """列出所有已注册的路由"""
        return [route.to_dict() for route in self._routes.values()]

    def list_shortcuts(self) -> Dict[str, str]:
        """列出所有快捷键"""
        return dict(self.shortcuts)

    def activate_interface(self, interface_type: InterfaceType) -> None:
        """激活指定接口"""
        self._active_interface = interface_type
        self._interface_status[interface_type]["active"] = True
        self._interface_status[interface_type]["last_used"] = time.time()

    def deactivate_interface(self, interface_type: InterfaceType) -> None:
        """停用指定接口"""
        self._interface_status[interface_type]["active"] = False

    def get_active_interface(self) -> Optional[InterfaceType]:
        """获取当前激活的接口"""
        return self._active_interface

    def get_interface_status(self, interface_type: InterfaceType) -> Dict[str, Any]:
        """获取接口状态"""
        return dict(self._interface_status.get(interface_type, {}))

    def get_all_interface_status(self) -> Dict[str, Dict[str, Any]]:
        """获取所有接口状态"""
        return {
            k.value: dict(v) for k, v in self._interface_status.items()
        }

    def _update_interface_status(self, interface: InterfaceType) -> None:
        """更新接口使用状态"""
        self._interface_status[interface]["last_used"] = time.time()
        if interface == InterfaceType.MCP_SERVER:
            self._stats["mcp_requests"] += 1
        elif interface == InterfaceType.CLI:
            self._stats["cli_commands"] += 1

    def _log_audit(
        self,
        action: str,
        success: bool,
        interface: str,
        error: Optional[str] = None,
    ) -> None:
        """记录审计日志"""
        entry = {
            "timestamp": time.time(),
            "action": action,
            "success": success,
            "interface": interface,
        }
        if error:
            entry["error"] = error
        self._audit_log.append(entry)
        if len(self._audit_log) > self._max_audit_log:
            self._audit_log = self._audit_log[-self._max_audit_log:]

    def get_audit_log(
        self, limit: int = 100, only_errors: bool = False
    ) -> List[Dict[str, Any]]:
        """获取审计日志"""
        logs = self._audit_log
        if only_errors:
            logs = [e for e in logs if not e.get("success", True)]
        return logs[-limit:]

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "registered_routes": len(self._routes),
            "registered_shortcuts": len(self.shortcuts),
            "active_interface": (
                self._active_interface.value if self._active_interface else None
            ),
            "audit_log_size": len(self._audit_log),
        }

    def forward(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """前向传播：处理状态中的终端请求"""
        request = state.get("terminal_request")
        if request:
            action = request.get("action")
            interface_str = request.get("interface")
            interface = None
            if interface_str:
                try:
                    interface = InterfaceType(interface_str)
                except ValueError as e:
                    _logger.debug("forward 操作失败: %s", e)
            if action:
                success, result = self.route(action, interface)
                state["terminal_response"] = {
                    "success": success,
                    "result": result,
                }
        return state
