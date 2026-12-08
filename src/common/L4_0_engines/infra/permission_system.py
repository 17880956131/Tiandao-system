from __future__ import annotations
from common.L3_0_base import BaseModule

import base64
from typing import Dict, List, Optional, Tuple

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel
from common.L4_0_engines.safety.permissions.user.manager import UserManager
from common.L4_0_engines.safety.permissions.validator import PermissionValidator


class PermissionSystemL412(BaseModule):
    def __init__(self):
        self.user_manager = UserManager()
        self.key_manager = self.user_manager.key_manager
        self.validator = PermissionValidator(self.user_manager)

        print("🏛️ 权限系统初始化完成")
        print("   权限等级: USER(1) / MAINTAINER(2) / DEVELOPER(3) / OWNER(4)")

    def register_user(self, username: str, id_card: str, phone: str, email: str,
                     company_id: str, position_id: str, employee_id: str,
                     physical_key_serial: str = None) -> str:
        return self.user_manager.register_user(
            username, id_card, phone, email, company_id, position_id, employee_id, physical_key_serial
        )

    def login_with_key(self, user_id: str, physical_key: str) -> Tuple[bool, Optional[str]]:
        success, _ = self.user_manager.authenticate(user_id, physical_key=physical_key)
        if success:
            session_token = self.validator.create_session(user_id)
            return True, session_token
        return False, None

    def login_with_password(self, user_id: str, password: str) -> Tuple[bool, Optional[str]]:
        success, _ = self.user_manager.authenticate(user_id, password=password)
        if success:
            session_token = self.validator.create_session(user_id)
            return True, session_token
        return False, None

    def get_user_info(self, session_token: str) -> Optional[Dict]:
        user = self.validator.validate_session(session_token)
        if not user:
            return None
        return self.user_manager.get_user_info(user.user_id)

    def list_positions(self) -> List[Dict]:
        return self.user_manager.org_structure.list_positions()

    def update_user_permission(self, session_token: str, target_user_id: str,
                              new_level: int = None, reason: str = "") -> Dict:
        operator = self.validator.validate_session(session_token)
        if not operator:
            return {"error": "未认证"}

        if operator.permission_level != PermissionLevel.OWNER:
            return {"error": "只有所有者可以修改权限"}

        new_level_enum = PermissionLevel(new_level) if new_level else None

        success = self.user_manager.update_user_permission(
            target_user_id, operator.user_id, new_level_enum, None, reason
        )

        return {"success": success}

    def register_physical_key(self, serial_number: str, public_key_b64: str,
                             key_level: int = 1) -> str:
        public_key = base64.b64decode(public_key_b64)
        return self.key_manager.register_key(
            serial_number, public_key, PermissionLevel(key_level)
        )


__all__ = []
