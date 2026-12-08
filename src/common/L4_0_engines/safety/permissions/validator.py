"""权限验证器 — 会话管理 + 权限检查

配合 L4 引擎层的身份与权限体系使用。
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from typing import Dict, Optional

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel
from .user.identity import UserIdentityL410
from .user.manager import UserManager


class PermissionValidator:
    def __init__(self, user_manager: UserManager):
        self.user_manager = user_manager
        self.active_sessions: Dict[str, str] = {}
        self._lock = threading.Lock()

    def create_session(self, user_id: str) -> str:
        with self._lock:
            session_token = hashlib.sha256(f"{user_id}{time.time()}{uuid.uuid4()}".encode()).hexdigest()
            self.active_sessions[session_token] = user_id
            return session_token

    def validate_session(self, session_token: str) -> Optional[UserIdentityL410]:
        with self._lock:
            user_id = self.active_sessions.get(session_token)
            if not user_id:
                return None

            user = self.user_manager.user_cache.get(user_id)
            if not user or not user.is_active:
                return None

            return user

    def require_permission(self, required_permission: int):
        def decorator(func):
            def wrapper(*args, **kwargs):
                session_token = kwargs.get("session_token") or (args[0] if args else None)
                if not session_token:
                    return {"error": "未认证"}

                user = self.validate_session(session_token)
                if not user:
                    return {"error": "会话无效或过期"}

                if not user.has_permission(required_permission):
                    return {"error": f"权限不足，需要权限: {required_permission}"}

                return func(*args, **kwargs)
            return wrapper
        return decorator

    def require_level(self, required_level: PermissionLevel):
        def decorator(func):
            def wrapper(*args, **kwargs):
                session_token = kwargs.get("session_token") or (args[0] if args else None)
                if not session_token:
                    return {"error": "未认证"}

                user = self.validate_session(session_token)
                if not user:
                    return {"error": "会话无效或过期"}

                if user.permission_level.value < required_level.value:
                    return {"error": f"权限等级不足，需要: {required_level.name}"}

                return func(*args, **kwargs)
            return wrapper
        return decorator


__all__ = ["PermissionValidator"]
