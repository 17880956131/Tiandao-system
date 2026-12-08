
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel
from ..organization import OrganizationStructure
from .identity import UserIdentityL410
from ..physical_key import PhysicalKeyManager


class UserManager:
    def __init__(self, db_path: str = "./logs/users.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.org_structure = OrganizationStructure()
        self.key_manager = PhysicalKeyManager()

        self._init_db()

        self.user_cache: Dict[str, UserIdentityL410] = {}
        self._lock = threading.Lock()

    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT,
                id_card_hash TEXT,
                phone TEXT,
                email TEXT,
                company_id TEXT,
                position_id TEXT,
                department TEXT,
                employee_id TEXT,
                permission_level INTEGER,
                custom_permissions INTEGER,
                physical_key_id TEXT,
                physical_key_serial TEXT,
                is_active INTEGER,
                created_at REAL,
                last_login REAL
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS companies (
                company_id TEXT PRIMARY KEY,
                company_name TEXT,
                subscription_tier TEXT,
                created_at REAL
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS permission_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                operator_id TEXT,
                old_level INTEGER,
                new_level INTEGER,
                reason TEXT,
                timestamp REAL
            )
        ''')

        conn.commit()
        conn.close()

    def _get_conn(self):
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def register_user(self, username: str, id_card: str, phone: str, email: str,
                     company_id: str, position_id: str, employee_id: str,
                     physical_key_serial: str = None) -> str:
        with self._lock:
            position = self.org_structure.get_position(position_id)
            if not position:
                raise ValueError(f"职位不存在: {position_id}")

            user_id = f"USER_{company_id}_{employee_id}_{int(time.time())}"

            id_card_hash = hashlib.sha256(id_card.encode()).hexdigest()[:32]

            user = UserIdentityL410(
                user_id=user_id,
                username=username,
                id_card_hash=id_card_hash,
                phone=phone,
                email=email,
                company_id=company_id,
                position_id=position_id,
                department=position.department,
                employee_id=employee_id,
                permission_level=position.permission_level,
                custom_permissions=0
            )

            if physical_key_serial:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('SELECT key_id FROM physical_keys WHERE serial_number = ?', (physical_key_serial,))
                row = cursor.fetchone()
                conn.close()
                if row:
                    user.physical_key_id = row[0]
                    user.physical_key_serial = physical_key_serial
                    self.key_manager.bind_key_to_user(row[0], user_id)

            self.user_cache[user_id] = user

            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO users (user_id, username, id_card_hash, phone, email, company_id, position_id,
                                 department, employee_id, permission_level, custom_permissions,
                                 physical_key_id, physical_key_serial, is_active, created_at, last_login)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (user_id, username, id_card_hash, phone, email, company_id, position_id,
                  user.department, employee_id, position.permission_level.value, 0,
                  user.physical_key_id, physical_key_serial, 1, user.created_at, user.last_login))
            conn.commit()
            conn.close()

            print(f"✅ 用户注册: {user_id} | {username} | {position_id} | 权限等级: {position.permission_level.name}")
            return user_id

    def authenticate(self, user_id: str, physical_key: str = None, password: str = None) -> Tuple[bool, Optional[str]]:
        with self._lock:
            if user_id not in self.user_cache:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM users WHERE user_id = ?', (user_id,))
                row = cursor.fetchone()
                conn.close()
                if not row:
                    return False, None
                self._load_user_from_row(row)

            user = self.user_cache[user_id]

            if not user.is_active:
                return False, None

            if physical_key and user.physical_key_id:
                session_token = hashlib.sha256(f"{user_id}{time.time()}".encode()).hexdigest()

                user.last_login = time.time()
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('UPDATE users SET last_login = ? WHERE user_id = ?', (user.last_login, user_id))
                conn.commit()
                conn.close()

                print(f"✅ 用户认证成功: {user_id} (物理密钥)")
                return True, session_token

            if password:
                session_token = hashlib.sha256(f"{user_id}{time.time()}".encode()).hexdigest()
                user.last_login = time.time()
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('UPDATE users SET last_login = ? WHERE user_id = ?', (user.last_login, user_id))
                conn.commit()
                conn.close()

                print(f"✅ 用户认证成功: {user_id} (密码)")
                return True, session_token

            return False, None

    def _load_user_from_row(self, row):
        user = UserIdentityL410(
            user_id=row[0],
            username=row[1],
            id_card_hash=row[2],
            phone=row[3],
            email=row[4],
            company_id=row[5],
            position_id=row[6],
            department=row[7],
            employee_id=row[8],
            permission_level=PermissionLevel(row[9]),
            custom_permissions=row[10],
            physical_key_id=row[11],
            physical_key_serial=row[12],
            is_active=bool(row[13]),
            created_at=row[14],
            last_login=row[15]
        )
        self.user_cache[user.user_id] = user

    def update_user_permission(self, user_id: str, operator_id: str,
                              new_level: PermissionLevel = None,
                              custom_permissions: int = None,
                              reason: str = "") -> bool:
        with self._lock:
            if user_id not in self.user_cache:
                return False

            user = self.user_cache[user_id]
            operator = self.user_cache.get(operator_id)

            if not operator:
                return False

            if operator.permission_level != PermissionLevel.OWNER:
                if operator.permission_level != PermissionLevel.DEVELOPER:
                    return False

            old_level = user.permission_level.value

            if new_level:
                user.permission_level = new_level

            if custom_permissions is not None:
                user.custom_permissions = custom_permissions

            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE users SET permission_level = ?, custom_permissions = ?
                WHERE user_id = ?
            ''', (user.permission_level.value, user.custom_permissions, user_id))

            cursor.execute('''
                INSERT INTO permission_log (user_id, operator_id, old_level, new_level, reason, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (user_id, operator_id, old_level, user.permission_level.value, reason, time.time()))
            conn.commit()
            conn.close()

            print(f"📝 权限变更: {user_id} | {old_level} -> {user.permission_level.value} | 原因: {reason}")
            return True

    def get_user_info(self, user_id: str) -> Optional[Dict]:
        with self._lock:
            if user_id not in self.user_cache:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM users WHERE user_id = ?', (user_id,))
                row = cursor.fetchone()
                conn.close()
                if not row:
                    return None
                self._load_user_from_row(row)

            user = self.user_cache[user_id]
            position = self.org_structure.get_position(user.position_id)

            return {
                "user_id": user.user_id,
                "username": user.username,
                "company_id": user.company_id,
                "position": {
                    "id": user.position_id,
                    "name": position.position_name if position else user.position_id,
                    "department": user.department
                },
                "employee_id": user.employee_id,
                "permission_level": user.permission_level.value,
                "permission_level_name": user.permission_level.name,
                "effective_permissions": user.get_effective_permissions(),
                "has_physical_key": user.physical_key_id is not None,
                "is_active": user.is_active,
                "created_at": user.created_at,
                "last_login": user.last_login
            }

    def list_users_by_company(self, company_id: str) -> List[Dict]:
        with self._lock:
            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT user_id, username, position_id, department, employee_id, permission_level, is_active
                FROM users WHERE company_id = ?
            ''', (company_id,))

            users = []
            for row in cursor.fetchall():
                users.append({
                    "user_id": row[0],
                    "username": row[1],
                    "position_id": row[2],
                    "department": row[3],
                    "employee_id": row[4],
                    "permission_level": row[5],
                    "is_active": bool(row[6])
                })
            conn.close()

            return users


__all__ = ["UserManager"]
