# -*- coding: utf-8 -*-
"""配置文件 SQLite FTS5 全文索引器

把 configs/ 下所有 yaml 配置文件索引到 SQLite FTS5 虚表，支持全文检索配置项。
独立组件，直接用 Python 标准库 sqlite3（编译需带 FTS5）。

配置走 config_router（configs/services/indexing/config_fts.yaml），
数据路径走 path_canon.canonicalize()。

索引结构：
  - config_files: 文件级元数据（path/mtime/size/indexed_at）
  - config_fts:   FTS5 虚表（path UNINDEXED, section, key_path, value）

用法：
    idx = ConfigFTSIndexer()
    idx.index_all()
    results = idx.search("visual_dim", top_k=5)
    idx.close()
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base import BaseModule
from common.L3_0_base.config.config_router import load_yaml_config
from common.L5_0_core.path_canon import path_canon
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import logging
_logger = logging.getLogger(__name__)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS config_files (
    file_id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT UNIQUE NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    indexed_at REAL NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS config_fts USING fts5(
    path UNINDEXED,
    section,
    key_path,
    value,
    tokenize='unicode61'
);
"""


class ConfigFTSIndexer(BaseModule):
    """配置文件 SQLite FTS5 全文索引器。

    索引 configs/**/*.yaml，把每个叶子配置项展开成一行
    (section, key_path, value)，支持 MATCH 全文检索。
    """

    def __init__(self, config_name: str = "config_fts"):
        super().__init__(name="config_fts_indexer")
        self._config_name = config_name
        self._cfg = self._load_config(config_name)

        self._db_path = Path(PROJECT_ROOT) / path_canon.canonicalize(
            self._cfg.get("db_path", "data/indexes/config_fts.db")
        )
        self._index_root = Path(PROJECT_ROOT) / path_canon.canonicalize(
            self._cfg.get("index_root", "configs/")
        )
        self._file_glob = self._cfg.get("file_glob", "*.yaml")
        self._batch_size = int(self._cfg.get("batch_size", 256))
        self._max_file_kb = float(self._cfg.get("max_file_kb", 512))

        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_db()

    # ---------- 配置加载 ----------
    @staticmethod
    def _load_config(config_name: str) -> Dict[str, Any]:
        try:
            raw = load_yaml_config(config_name, required=False) or {}
        except Exception as e:
            _logger.warning("_load_config 执行失败: %s", e)
            raw = {}
        # 配置可能嵌套在同名 key 下（如 config_fts: {...}）
        if config_name in raw and isinstance(raw[config_name], dict):
            return raw[config_name]
        return raw

    # ---------- DB 初始化 ----------
    def _ensure_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ---------- YAML 解析 ----------
    @staticmethod
    def _stringify(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return yaml.safe_dump(
                value, allow_unicode=True, default_flow_style=False
            ).strip()
        return str(value)

    def _walk_yaml(self, node: Any, parts: List[str]):
        """递归遍历 YAML，yield (section, key_path, value) 叶子行。"""
        if isinstance(node, dict):
            for k, v in node.items():
                yield from self._walk_yaml(v, parts + [str(k)])
        elif isinstance(node, list):
            for i, item in enumerate(node):
                yield from self._walk_yaml(item, parts + [str(i)])
        else:
            key_path = ".".join(parts)
            section = parts[0] if parts else ""
            yield (section, key_path, self._stringify(node))

    # ---------- 路径工具 ----------
    def _to_rel(self, path: str) -> str:
        p = Path(path)
        if not p.is_absolute():
            p = Path(PROJECT_ROOT) / path
        try:
            return p.relative_to(PROJECT_ROOT).as_posix()
        except ValueError as e:
            _logger.warning("_to_rel 执行失败: %s", e)
            return p.as_posix()

    # ---------- 索引操作 ----------
    def invalidate(self, path: str) -> int:
        """删除某个文件的所有索引行，返回删除的 FTS 行数。"""
        if self._conn is None:
            return 0
        rel = self._to_rel(path)
        cur = self._conn.execute(
            "DELETE FROM config_fts WHERE path = ?", (rel,)
        )
        deleted = cur.rowcount
        self._conn.execute(
            "DELETE FROM config_files WHERE path = ?", (rel,)
        )
        self._conn.commit()
        return max(deleted, 0)

    def index_file(self, path: str) -> int:
        """索引单个文件，返回索引的行数。"""
        abs_path = Path(path)
        if not abs_path.is_absolute():
            abs_path = Path(PROJECT_ROOT) / path
        if not abs_path.exists() or not abs_path.is_file():
            return 0

        rel = self._to_rel(str(abs_path))
        stat = abs_path.stat()

        if stat.st_size > self._max_file_kb * 1024:
            self.logger.warning(
                "跳过过大文件 %s (%.1f KB)", rel, stat.st_size / 1024
            )
            return 0

        # 先清除旧索引
        self.invalidate(rel)

        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except Exception as e:
            self.logger.warning("解析失败 %s: %s", rel, e)
            return 0

        if data is None:
            data = {}

        rows = list(self._walk_yaml(data, []))
        if not rows:
            return 0

        self._conn.executemany(
            "INSERT INTO config_fts (path, section, key_path, value) "
            "VALUES (?, ?, ?, ?)",
            [(rel, section, kp, val) for section, kp, val in rows],
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO config_files "
            "(path, mtime, size, indexed_at) VALUES (?, ?, ?, ?)",
            (rel, stat.st_mtime, stat.st_size, time.time()),
        )
        self._conn.commit()
        return len(rows)

    def index_all(self) -> Dict[str, int]:
        """全量重建/增量索引。

        按 mtime+size 跳过未变化的文件。
        返回 {indexed_files, indexed_rows, skipped}。
        """
        indexed_files = 0
        indexed_rows = 0
        skipped = 0

        if not self._index_root.exists():
            return {"indexed_files": 0, "indexed_rows": 0, "skipped": 0}

        files: List[Path] = []
        for ext in ("*.yaml", "*.yml"):
            files.extend(self._index_root.rglob(ext))

        existing: Dict[str, tuple] = {}
        for row in self._conn.execute(
            "SELECT path, mtime, size FROM config_files"
        ):
            existing[row[0]] = (row[1], row[2])

        for fpath in sorted(files):
            rel = self._to_rel(str(fpath))
            stat = fpath.stat()
            if rel in existing:
                old_mtime, old_size = existing[rel]
                if abs(old_mtime - stat.st_mtime) < 0.01 and old_size == stat.st_size:
                    skipped += 1
                    continue
            n = self.index_file(str(fpath))
            if n > 0:
                indexed_files += 1
                indexed_rows += n
            else:
                skipped += 1

        return {
            "indexed_files": indexed_files,
            "indexed_rows": indexed_rows,
            "skipped": skipped,
        }

    # ---------- 搜索 ----------
    @staticmethod
    def _escape_query(query: str) -> str:
        """把用户查询转成 FTS5 MATCH 表达式：每个词加双引号做短语。"""
        tokens = [t for t in query.split() if t]
        if not tokens:
            return ""
        return " ".join('"' + t.replace('"', '""') + '"' for t in tokens)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """FTS5 全文搜索。

        返回 [{path, section, key_path, value, score, snippet}]，
        score 为 bm25 值（越小越相关）。
        """
        match_q = self._escape_query(query)
        if not match_q or self._conn is None:
            return []

        sql = (
            "SELECT path, section, key_path, value, "
            "bm25(config_fts) AS score, "
            "snippet(config_fts, 3, '<b>', '</b>', '...', 12) AS snip "
            "FROM config_fts WHERE config_fts MATCH ? "
            "ORDER BY score ASC LIMIT ?"
        )
        try:
            cur = self._conn.execute(sql, (match_q, int(top_k)))
        except sqlite3.OperationalError as e:
            self.logger.warning("FTS5 查询失败 %s: %s", query, e)
            return []

        results = []
        for row in cur.fetchall():
            results.append({
                "path": row[0],
                "section": row[1],
                "key_path": row[2],
                "value": row[3],
                "score": round(row[4], 4),
                "snippet": row[5],
            })
        return results

    # ---------- 统计 ----------
    def statistics(self) -> Dict[str, Any]:
        if self._conn is None:
            return {}
        n_files = self._conn.execute(
            "SELECT COUNT(*) FROM config_files"
        ).fetchone()[0]
        n_rows = self._conn.execute(
            "SELECT COUNT(*) FROM config_fts"
        ).fetchone()[0]
        last_row = self._conn.execute(
            "SELECT MAX(indexed_at) FROM config_files"
        ).fetchone()[0]
        size_bytes = (
            self._db_path.stat().st_size if self._db_path.exists() else 0
        )
        return {
            "db_path": str(self._db_path),
            "n_files": n_files,
            "n_rows": n_rows,
            "last_indexed_at": last_row,
            "size_bytes": size_bytes,
        }

    # ---------- 关闭 ----------
    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _shutdown(self):
        self.close()
