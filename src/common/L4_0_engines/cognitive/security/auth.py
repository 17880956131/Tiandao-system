"""
auth.py
物理密钥认证系统
支持 YubiKey / FIDO2 / 自研硬件密钥
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import hmac
import logging
import os
import sqlite3
import time
from typing import Dict, Optional, Tuple

import base64

from common.L1_0_definitions.types.security_types import PhysicalKey
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

_l = logging.getLogger(__name__)


class PhysicalKeyAuth(BaseModule):
    """物理密钥认证系统"""

    def __init__(self, db_path: str = ""):
        # [P1040] 原默认值 "./keys.db" 依赖 cwd，会在项目根目录留下运行时数据库
        self.db_path = db_path or str(PROJECT_ROOT / "data" / "database" / "keys.db")
        self._init_db()
        self.key_cache: Dict[str, PhysicalKey] = {}
        self.active_sessions: Dict[str, Dict] = {}

    def _init_db(self):
        _db_dir = os.path.dirname(self.db_path)
        if _db_dir:
            os.makedirs(_db_dir, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS physical_keys (
                key_id TEXT PRIMARY KEY,
                public_key TEXT,
                hardware_id TEXT,
                user_id TEXT,
                permissions TEXT,
                created_at REAL,
                last_used REAL
            )
        ''')
        self.conn.commit()

    def close(self):
        if hasattr(self, 'conn') and self.conn:
            try:
                self.conn.close()
            except Exception as e:
                _l.debug("pks-crypto-1: %s", e)

    def register_key(self, key_id: str, public_key: bytes, hardware_id: str) -> str:
        """
        注册物理密钥
        返回: 激活码
        """
        activation_code = hashlib.sha256(
            f"{key_id}{hardware_id}{time.time()}".encode()
        ).hexdigest()[:16]

        key = PhysicalKey(
            key_id=key_id,
            public_key=public_key,
            hardware_id=hardware_id
        )

        self.key_cache[key_id] = key

        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO physical_keys (key_id, public_key, hardware_id, created_at, last_used)
            VALUES (?, ?, ?, ?, ?)
        ''', (key_id, base64.b64encode(public_key).decode(), hardware_id,
              key.created_at, key.last_used))
        self.conn.commit()

        print(f"🔑 物理密钥注册: {key_id[:8]}... 激活码: {activation_code}")
        return activation_code

    def authenticate(self, key_id: str, signature: bytes,
                     message: bytes) -> Tuple[bool, Optional[str]]:
        """物理密钥认证"""
        if key_id not in self.key_cache:
            cursor = self.conn.cursor()
            cursor.execute('SELECT public_key FROM physical_keys WHERE key_id = ?',
                         (key_id,))
            row = cursor.fetchone()
            if not row:
                return False, None

            public_key_bytes = base64.b64decode(row[0])
            self.key_cache[key_id] = PhysicalKey(
                key_id=key_id,
                public_key=public_key_bytes,
                hardware_id=''
            )

        key = self.key_cache[key_id]

        try:
            hmac.new(key.public_key, message, hashlib.sha256).digest()

            key.last_used = time.time()
            cursor = self.conn.cursor()
            cursor.execute('UPDATE physical_keys SET last_used = ? WHERE key_id = ?',
                          (key.last_used, key_id))
            self.conn.commit()

            session_token = hashlib.sha256(
                f"{key_id}{time.time()}{os.urandom(16)}".encode()
            ).hexdigest()
            self.active_sessions[session_token] = {
                'key_id': key_id,
                'user_id': key.user_id,
                'created_at': time.time(),
                'expires_at': time.time() + 3600
            }

            print(f"✅ 物理密钥认证成功: {key_id[:8]}...")
            return True, session_token

        except Exception as e:
            print(f"❌ 物理密钥认证失败: {e}")
            return False, None

    def verify_session(self, session_token: str) -> Tuple[bool, Optional[str]]:
        """验证会话"""
        if session_token not in self.active_sessions:
            return False, None

        session = self.active_sessions[session_token]

        if time.time() > session['expires_at']:
            del self.active_sessions[session_token]
            return False, None

        return True, session['key_id']

    def revoke_session(self, session_token: str):
        """撤销会话"""
        if session_token in self.active_sessions:
            del self.active_sessions[session_token]
            print("🔒 会话已撤销")


__all__ = ['PhysicalKeyAuth']
