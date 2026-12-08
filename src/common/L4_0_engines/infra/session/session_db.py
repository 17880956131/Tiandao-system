# -*- coding: utf-8 -*-
"""SessionDB — 会话事件 SQLite 持久化模块

记录每次会话中的决策、工具调用、错误事件，支持按会话/智能体/类型/级别查询。

设计要点：
- 继承 BaseModule，符合项目组件生命周期规范
- 配置走 config_router.load_yaml_config，路径走 path_canon.canonicalize
- WAL 模式提升并发写性能
- threading.Lock 保护写操作，线程安全
- payload 用 json 序列化，查询时反序列化回 dict
"""

import os
import json
import time
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.config.config_router import load_yaml_config
from common.L5_0_core.path_canon import path_canon
import logging
_logger = logging.getLogger(__name__)


_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    session_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    event_type TEXT NOT NULL,
    target TEXT DEFAULT '',
    payload_json TEXT DEFAULT '{}',
    level TEXT DEFAULT 'info',
    error TEXT DEFAULT ''
);
"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);",
    "CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts DESC);",
]


class SessionDB(BaseModule):
    """会话事件持久化 SQLite 库

    用法:
        db = SessionDB()
        eid = db.log_event("sess-001", "agent-alpha", "decision",
                           target="route", payload={"choice": "A"})
        rows = db.query(session_id="sess-001", event_type="error")
        db.close()
    """

    def __init__(self, config_name: str = "session_db"):
        """从 config_router 加载配置；DB 路径走 path_canon。"""
        super().__init__(name="SessionDB")

        self._config_name = config_name
        self._cfg: Dict[str, Any] = {}
        self._db_path: str = ""
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()

        self._load_config()
        self._init_db()

    # ── 配置与初始化 ──────────────────────────────────────────

    def _load_config(self):
        """加载配置，兼容嵌套（session_db: {...}）与扁平两种格式。"""
        raw = load_yaml_config(self._config_name, required=False) or {}
        # 嵌套格式：顶层键与 config_name 同名时取内层
        if "db_path" not in raw and self._config_name in raw:
            raw = raw[self._config_name] or {}
        self._cfg = raw

        rel_path = raw.get("db_path", "data/session/events.db")
        # path_canon 规范化 + 转绝对路径
        canonical = path_canon.canonicalize(rel_path)
        self._db_path = os.path.abspath(canonical)

    def _init_db(self):
        """建目录、建表、建索引、开 WAL。"""
        parent = os.path.dirname(self._db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(_CREATE_TABLE_SQL)
        for idx_sql in _CREATE_INDEXES:
            self._conn.execute(idx_sql)
        self._conn.commit()

    # ── 写入 ──────────────────────────────────────────────────

    def log_event(self, session_id: str, agent: str, event_type: str,
                  target: str = "", payload: dict = None,
                  level: str = "info", error: str = None) -> int:
        """记录一条事件，返回 event_id。

        event_type 如 decision / tool_call / error / warning。
        """
        if self._conn is None:
            raise RuntimeError("SessionDB 未初始化或已关闭")

        ts = time.time()
        payload_json = json.dumps(payload or {}, ensure_ascii=False, default=str)
        error_text = error or ""

        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events (ts, session_id, agent, event_type, "
                "target, payload_json, level, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, session_id, agent, event_type, target,
                 payload_json, level, error_text),
            )
            self._conn.commit()
            return cur.lastrowid

    # ── 查询 ──────────────────────────────────────────────────

    def query(self, session_id: str = None, agent: str = None,
              event_type: str = None, level: str = None,
              since_ts: float = None, limit: int = 100) -> list:
        """多条件过滤查询，返回事件列表（dict 形式）。"""
        if self._conn is None:
            return []

        clauses = []
        params: list = []

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if agent is not None:
            clauses.append("agent = ?")
            params.append(agent)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if level is not None:
            clauses.append("level = ?")
            params.append(level)
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(since_ts)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (f"SELECT id, ts, session_id, agent, event_type, target, "
               f"payload_json, level, error FROM events{where} "
               f"ORDER BY ts DESC LIMIT ?")
        params.append(limit)

        cur = self._conn.execute(sql, params)
        rows = cur.fetchall()
        return [self._row_to_dict(r) for r in rows]

    def recent(self, n: int = 20) -> list:
        """最近 n 条事件，按 ts 倒序。"""
        return self.query(limit=n)

    def stats(self) -> dict:
        """返回库统计信息。"""
        if self._conn is None:
            return {"db_path": self._db_path, "total_events": 0}

        cur = self._conn.execute("SELECT COUNT(*) FROM events")
        total = cur.fetchone()[0]

        def _group(col: str) -> dict:
            c = self._conn.execute(
                f"SELECT {col}, COUNT(*) FROM events GROUP BY {col}"
            )
            return {row[0]: row[1] for row in c.fetchall()}

        by_type = _group("event_type")
        by_level = _group("level")
        by_agent = _group("agent")

        c = self._conn.execute("SELECT MIN(ts), MAX(ts) FROM events")
        oldest, newest = c.fetchone()

        return {
            "db_path": self._db_path,
            "total_events": total,
            "by_type": by_type,
            "by_level": by_level,
            "by_agent": by_agent,
            "oldest_ts": oldest,
            "newest_ts": newest,
        }

    # ── 工具方法 ──────────────────────────────────────────────

    @staticmethod
    def _row_to_dict(row: tuple) -> dict:
        """sqlite 行 → dict，payload_json 反序列化。"""
        payload: Dict[str, Any] = {}
        try:
            payload = json.loads(row[6]) if row[6] else {}
        except (json.JSONDecodeError, TypeError) as e:
            _logger.warning("_row_to_dict 执行失败: %s", e)
            payload = {}

        return {
            "id": row[0],
            "ts": row[1],
            "session_id": row[2],
            "agent": row[3],
            "event_type": row[4],
            "target": row[5],
            "payload": payload,
            "level": row[7],
            "error": row[8],
        }

    # ── 生命周期 ─────────────────────────────────────────────

    def close(self):
        """关闭数据库连接。"""
        if self._conn is not None:
            with self._lock:
                self._conn.close()
                self._conn = None
