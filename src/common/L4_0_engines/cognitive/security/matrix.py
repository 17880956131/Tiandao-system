"""
matrix.py
隔离的服务矩阵
每个用户的数据完全隔离
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict

from common.L4_0_engines.cognitive.security.instance import CognitiveInstance

_l = logging.getLogger(__name__)


class IsolatedServiceMatrixL422(BaseModule):
    """
    隔离的服务矩阵
    每个用户的数据完全隔离
    """

    def __init__(self):
        self.user_dbs = {}
        self.service_cache = {}
        self.locks = {}

    def _get_user_db(self, user_id: str):
        """获取用户专属数据库"""
        if user_id not in self.user_dbs:
            db_path = Path(f"./user_data/{user_id}/cognitive.db")
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.user_dbs[user_id] = sqlite3.connect(db_path, check_same_thread=False)
            self._init_user_db(self.user_dbs[user_id])

        return self.user_dbs[user_id]

    def _init_user_db(self, conn):
        """初始化用户数据库"""
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_knowledge (
                concept TEXT PRIMARY KEY,
                data TEXT,
                confidence REAL,
                created_at REAL,
                updated_at REAL
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_experience (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input TEXT,
                output TEXT,
                reward REAL,
                timestamp REAL
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_state (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at REAL
            )
        ''')
        conn.commit()

    def _get_lock(self, user_id: str):
        """获取用户锁"""
        if user_id not in self.locks:
            self.locks[user_id] = threading.Lock()
        return self.locks[user_id]

    def save_user_data(self, user_id: str, key: str, value: Dict):
        """保存用户数据（隔离）"""
        lock = self._get_lock(user_id)
        with lock:
            conn = self._get_user_db(user_id)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO user_state (key, value, updated_at)
                VALUES (?, ?, ?)
            ''', (key, json.dumps(value), time.time()))
            conn.commit()

    def load_user_data(self, user_id: str, key: str):
        """加载用户数据（隔离）"""
        lock = self._get_lock(user_id)
        with lock:
            conn = self._get_user_db(user_id)
            cursor = conn.cursor()
            cursor.execute('SELECT value FROM user_state WHERE key = ?', (key,))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
        return None

    def save_knowledge(self, user_id: str, concept: str, data: Dict, confidence: float):
        """保存用户知识（隔离）"""
        lock = self._get_lock(user_id)
        with lock:
            conn = self._get_user_db(user_id)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO user_knowledge
                (concept, data, confidence, created_at, updated_at)
                VALUES (?, ?, ?,
                    COALESCE((SELECT created_at FROM user_knowledge WHERE concept = ?), ?),
                    ?)
            ''', (concept, json.dumps(data), confidence, concept, time.time(), time.time()))
            conn.commit()

    def add_experience(self, user_id: str, input_data: Dict, output: Dict, reward: float):
        """添加用户经验（隔离）"""
        lock = self._get_lock(user_id)
        with lock:
            conn = self._get_user_db(user_id)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO user_experience (input, output, reward, timestamp)
                VALUES (?, ?, ?, ?)
            ''', (json.dumps(input_data), json.dumps(output), reward, time.time()))
            conn.commit()

    def get_service_instance(self, user_id: str):
        """获取用户服务实例（懒加载）"""
        if user_id not in self.service_cache:
            self.service_cache[user_id] = CognitiveInstance(user_id, self)

        return self.service_cache[user_id]


__all__ = []
