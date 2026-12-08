
from __future__ import annotations

import base64
import hashlib
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional, Tuple

from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import serialization, hashes

from common.L1_0_definitions.types.permissions.level_types import PermissionLevel
from common.L1_0_definitions.types.safety.physical_key_types import PhysicalKey


class PhysicalKeyManager:
    def __init__(self, db_path: str = "./logs/keys.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

        self.key_cache: Dict[str, PhysicalKey] = {}
        self.active_sessions: Dict[str, Dict] = {}
        self._lock = threading.Lock()

    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS physical_keys (
                key_id TEXT PRIMARY KEY,
                serial_number TEXT UNIQUE,
                public_key TEXT,
                user_id TEXT,
                key_level INTEGER,
                is_active INTEGER,
                created_at REAL,
                last_used REAL
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS key_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key_id TEXT,
                action TEXT,
                user_id TEXT,
                ip_address TEXT,
                timestamp REAL
            )
        ''')

        conn.commit()
        conn.close()

    def _get_conn(self):
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def register_key(self, serial_number: str, public_key: bytes, key_level: PermissionLevel = PermissionLevel.USER) -> str:
        with self._lock:
            key_id = f"KEY_{serial_number}_{int(time.time())}"

            key = PhysicalKey(
                key_id=key_id,
                serial_number=serial_number,
                public_key=public_key,
                key_level=key_level
            )

            self.key_cache[key_id] = key

            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO physical_keys (key_id, serial_number, public_key, key_level, is_active, created_at, last_used)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (key_id, serial_number, base64.b64encode(public_key).decode(), key_level.value, 1, key.created_at, key.last_used))
            conn.commit()
            conn.close()

            self._log_audit(key_id, "REGISTER", None, None)

            print(f"🔑 物理密钥注册: {key_id} | 序列号: {serial_number}")
            return key_id

    def bind_key_to_user(self, key_id: str, user_id: str) -> bool:
        with self._lock:
            if key_id not in self.key_cache:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM physical_keys WHERE key_id = ?', (key_id,))
                row = cursor.fetchone()
                conn.close()
                if not row:
                    return False

                self.key_cache[key_id] = PhysicalKey(
                    key_id=row[0],
                    serial_number=row[1],
                    public_key=base64.b64decode(row[2]),
                    user_id=row[3],
                    key_level=PermissionLevel(row[4]),
                    is_active=bool(row[5]),
                    created_at=row[6],
                    last_used=row[7]
                )

            key = self.key_cache[key_id]
            key.user_id = user_id

            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('UPDATE physical_keys SET user_id = ? WHERE key_id = ?', (user_id, key_id))
            conn.commit()
            conn.close()

            self._log_audit(key_id, "BIND", user_id, None)

            print(f"🔗 密钥绑定: {key_id} -> 用户 {user_id}")
            return True

    def authenticate(self, key_id: str, signature: bytes, challenge: bytes) -> Tuple[bool, Optional[str]]:
        with self._lock:
            if key_id not in self.key_cache:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('SELECT * FROM physical_keys WHERE key_id = ?', (key_id,))
                row = cursor.fetchone()
                conn.close()
                if not row:
                    return False, None

                self.key_cache[key_id] = PhysicalKey(
                    key_id=row[0],
                    serial_number=row[1],
                    public_key=base64.b64decode(row[2]),
                    user_id=row[3],
                    key_level=PermissionLevel(row[4]),
                    is_active=bool(row[5]),
                    created_at=row[6],
                    last_used=row[7]
                )

            key = self.key_cache[key_id]

            if not key.is_active:
                return False, None

            try:
                public_key = serialization.load_der_public_key(key.public_key)
                public_key.verify(
                    signature,
                    challenge,
                    padding.PKCS1v15(),
                    hashes.SHA256()
                )

                key.last_used = time.time()
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute('UPDATE physical_keys SET last_used = ? WHERE key_id = ?', (key.last_used, key_id))
                conn.commit()
                conn.close()

                session_token = hashlib.sha256(f"{key_id}{time.time()}{uuid.uuid4()}".encode()).hexdigest()
                self.active_sessions[session_token] = {
                    "key_id": key_id,
                    "user_id": key.user_id,
                    "key_level": key.key_level.value,
                    "created_at": time.time(),
                    "expires_at": time.time() + 28800
                }

                self._log_audit(key_id, "AUTH", key.user_id, None)

                print(f"✅ 物理密钥认证成功: {key_id} -> 用户 {key.user_id}")
                return True, session_token

            except Exception as e:
                print(f"❌ 物理密钥认证失败: {e}")
                return False, None

    def verify_session(self, session_token: str) -> Tuple[bool, Optional[str], Optional[int]]:
        with self._lock:
            if session_token not in self.active_sessions:
                return False, None, None

            session = self.active_sessions[session_token]

            if time.time() > session["expires_at"]:
                del self.active_sessions[session_token]
                return False, None, None

            return True, session.get("user_id"), session.get("key_level")

    def revoke_session(self, session_token: str):
        with self._lock:
            if session_token in self.active_sessions:
                key_id = self.active_sessions[session_token]["key_id"]
                del self.active_sessions[session_token]
                self._log_audit(key_id, "LOGOUT", None, None)

    def revoke_key(self, key_id: str):
        with self._lock:
            if key_id in self.key_cache:
                self.key_cache[key_id].is_active = False

            conn = self._get_conn()
            cursor = conn.cursor()
            cursor.execute('UPDATE physical_keys SET is_active = 0 WHERE key_id = ?', (key_id,))
            conn.commit()
            conn.close()

            self._log_audit(key_id, "REVOKE", None, None)
            print(f"🔒 密钥已撤销: {key_id}")

    def _log_audit(self, key_id: str, action: str, user_id: str, ip_address: str):
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO key_audit_log (key_id, action, user_id, ip_address, timestamp)
            VALUES (?, ?, ?, ?, ?)
        ''', (key_id, action, user_id, ip_address, time.time()))
        conn.commit()
        conn.close()


__all__ = ["PhysicalKey", "PhysicalKeyManager"]
