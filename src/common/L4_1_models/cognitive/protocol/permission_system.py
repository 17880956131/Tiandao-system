# -*- coding: utf-8 -*-
"""权限系统 - PermissionSystem 和 SecuritySandbox"""


from typing import Dict, Any, Optional, List, Set
from dataclasses import dataclass
import time


from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.permission_system_types import SandboxRule
@dataclass
class Permission:
    name: str
    description: str
    level: int
    category: str
    default_allowed: bool = False

    def __post_init__(self):
        self.created_at = time.time()


class SecuritySandboxPermissionSystem(BaseModule):
    """安全沙箱"""

    def __init__(self):
        self.rules: List[SandboxRule] = []
        self.blocked_permissions: Set[str] = set()
        self._initialize_default_rules()

    def _initialize_default_rules(self):
        self.add_rule(SandboxRule(permission_name="file_write"))
        self.add_rule(SandboxRule(permission_name="network_access"))
        self.add_rule(SandboxRule(permission_name="system_command"))

    def add_rule(self, rule: SandboxRule):
        self.rules.append(rule)

    def remove_rule(self, rule: SandboxRule):
        if rule in self.rules:
            self.rules.remove(rule)

    def check_permission(self, permission_name: str, **context) -> bool:
        if permission_name in self.blocked_permissions:
            return False
        return True

    def block_permission(self, permission_name: str):
        self.blocked_permissions.add(permission_name)

    def unblock_permission(self, permission_name: str):
        self.blocked_permissions.discard(permission_name)

    def execute_in_sandbox(self, tool, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = kwargs.get('tool_name', 'unknown')
        if not self.check_permission("tool_execution", tool_name=tool_name):
            return {
                "success": False,
                "error": f"沙箱阻止了工具 {tool_name} 的执行",
                "tool_name": tool_name,
            }
        try:
            return tool(**kwargs)
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "tool_name": tool_name,
            }


class PermissionManager(BaseModule):
    """权限管理器"""

    def __init__(self):
        self.permissions: Dict[str, Permission] = {}
        self.role_permissions: Dict[str, List[str]] = {}
        self.current_role: str = "default"
        self._initialize_default_permissions()

    def _initialize_default_permissions(self):
        default_permissions = [
            Permission(name="file_read", description="读取文件",
                       level=1, category="file", default_allowed=True),
            Permission(name="file_write", description="写入文件",
                       level=2, category="file", default_allowed=False),
            Permission(name="network_access", description="网络访问",
                       level=2, category="network", default_allowed=False),
            Permission(name="tool_execution", description="工具执行",
                       level=1, category="tool", default_allowed=True),
            Permission(name="system_command", description="系统命令",
                       level=3, category="system", default_allowed=False),
            Permission(name="data_export", description="数据导出",
                       level=2, category="data", default_allowed=False),
            Permission(name="model_training", description="模型训练",
                       level=2, category="model", default_allowed=True),
            Permission(name="configuration", description="配置修改",
                       level=3, category="system", default_allowed=False),
        ]
        for perm in default_permissions:
            self.add_permission(perm)
        self.role_permissions["default"] = [
            "file_read", "tool_execution", "model_training"]
        self.role_permissions["admin"] = [
            perm.name for perm in default_permissions]

    def add_permission(self, permission: Permission):
        self.permissions[permission.name] = permission

    def has_permission(self, permission_name: str, level: str = "basic") -> bool:
        return self.has_permission_with_context(permission_name, level)

    def has_permission_with_context(self, permission_name: str, level: str = "basic", **context) -> bool:
        if permission_name not in self.permissions:
            return False
        permission = self.permissions[permission_name]
        if permission.default_allowed:
            return True
        if self.current_role in self.role_permissions:
            return permission_name in self.role_permissions[self.current_role]
        return False

    def grant_permission(self, role: str, permission_name: str):
        if role not in self.role_permissions:
            self.role_permissions[role] = []
        if permission_name not in self.role_permissions[role]:
            self.role_permissions[role].append(permission_name)

    def revoke_permission(self, role: str, permission_name: str):
        if role in self.role_permissions and permission_name in self.role_permissions[role]:
            self.role_permissions[role].remove(permission_name)

    def set_role(self, role: str):
        self.current_role = role

    def get_available_permissions(self) -> List[str]:
        return list(self.permissions.keys())


class PermissionSystemPermissionSystemL4(BaseModule):
    """权限系统"""

    def __init__(self):
        self.permission_manager = PermissionManager()
        self.security_sandbox = SecuritySandboxPermissionSystem()

    def check(self, permission_name: str, **context) -> bool:
        if not self.permission_manager.has_permission_with_context(permission_name, **context):
            return False
        return self.security_sandbox.check_permission(permission_name, **context)

    def execute_with_permission(self, func, permission_name: str, **kwargs):
        if not self.check(permission_name):
            raise PermissionError(f"没有 {permission_name} 权限")
        return self.security_sandbox.execute_in_sandbox(func, kwargs)
