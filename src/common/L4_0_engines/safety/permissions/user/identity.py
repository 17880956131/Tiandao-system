
from __future__ import annotations

import time
from dataclasses import dataclass, field

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel, PermissionFlags
from ..organization import OrganizationStructure


@dataclass
class UserIdentityL410:
    user_id: str
    username: str
    id_card_hash: str
    phone: str
    email: str

    company_id: str
    position_id: str
    department: str
    employee_id: str

    permission_level: PermissionLevel
    custom_permissions: int = 0

    physical_key_id: str = None
    physical_key_serial: str = None

    is_active: bool = True
    created_at: float = field(default_factory=time.time)
    last_login: float = field(default_factory=time.time)

    def get_effective_permissions(self) -> int:
        position = OrganizationStructure().get_position(self.position_id)
        if position:
            base = position.default_permissions
        else:
            base = PermissionFlags.USER_BASIC

        if self.permission_level == PermissionLevel.OWNER:
            return PermissionFlags.OWNER_ALL

        return base | self.custom_permissions

    def has_permission(self, permission: int) -> bool:
        return (self.get_effective_permissions() & permission) != 0


# [修复 2026-08-17 代码内部死引用专项] 类名已改为 UserIdentityL410，保留 UserIdentity 别名兼容
UserIdentity = UserIdentityL410

__all__ = ["UserIdentityL410", "UserIdentity"]
