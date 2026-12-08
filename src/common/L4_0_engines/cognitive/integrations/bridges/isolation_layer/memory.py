# -*- coding: utf-8 -*-
"""
天牢记忆桥 — 将 MemPalace 记忆结构持久化到天牢
=================================================

对标 MemPalace + Tiandao 天牢 的持久化整合:

  MemPalace 持久化特性:
    - 本地优先: 数据永不离开用户机器
    - LanceDB/ChromaDB 向量存储
    - JSONL 对话原文 + SQLite 元数据

  Tiandao 天牢增强:
    - Wing/Hall/Room/Drawer/Closet → 文件系统层级存储
    - AAAK 压缩摘要 → 索引文件 (快速搜索)
    - 版本时间戳 → 时光回滚
    - JSON + NPZ 双格式 (对标 SliceStorage)

  天牢的三重角色:
    1. 存储层: 对话原文持久化 (Drawer JSONL)
    2. 检索层: 压缩摘要索引 (Closet index)
    3. 审计层: 决策追溯 (完整决策链保留)

  对标 MemPalace "年均仅 0.7 美元运行成本":
    纯文件系统 + JSONL, 无外部服务依赖

用法:
  bridge = IsolationMemoryBridge("data/tianlao/memory")
  bridge.save_wing(wing, halls_map)
  bridge.save_drawer(drawer, closet)
  results = bridge.search_closets("D2NN 传播")
  bridge.backup("2024-06-15_backup")
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
import os
import shutil
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════
#  天牢持久化引擎
# ═══════════════════════════════════════════════

class IsolationMemoryBridge(BaseModule):
    """天牢记忆桥 — 对标 MemPalace 持久化 + Tiandao 天牢

    文件系统布局:
      data/tianlao/memory/
        ├── index.json                    ← 全局索引
        ├── wings/
        │   └── {wing_name}/
        │       ├── wing.json             ← Wing 元数据
        │       ├── halls.json            ← Hall 列表
        │       ├── rooms.json            ← Room 列表
        │       └── drawers/
        │           └── {YYYY-MM}/
        │               ├── drawer_{id}.json     ← Drawer 原文
        │               └── drawer_{id}_feat.npy ← 特征向量 (可选)
        └── closets/
            └── {YYYY-MM}/
                └── closet_{id}.json      ← AAAK 压缩摘要
    """

    _VERSION = "1.0.0"

    def __init__(self, root_dir: str = "data/tianlao/memory",
                  auto_flush: bool = True,
                  max_drawers_per_file: int = 100):
        super().__init__(name="tianlao_memory_bridge")
        self.root_dir = Path(root_dir)
        self.auto_flush = auto_flush
        self.max_drawers_per_file = max_drawers_per_file

        self._index: Dict[str, Any] = {"version": self._VERSION, "wings": {}}
        self._pending_saves: deque = deque(maxlen=1000)
        self._save_count = 0
        self._load_count = 0

        self._init_dirs()

    def _init_dirs(self):
        (self.root_dir / "wings").mkdir(parents=True, exist_ok=True)
        (self.root_dir / "closets").mkdir(parents=True, exist_ok=True)

        index_path = self.root_dir / "index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                self._index = json.load(f)

    # ═══════════════════════════════════════════
    #  保存
    # ═══════════════════════════════════════════

    def save_wing(self, wing_dict: Dict,
                   halls: List[Dict] = None,
                   rooms: List[Dict] = None) -> str:
        """保存 Wing — 对标 MemPalace 持久化

        Args:
            wing_dict: Wing.to_dict() 或 等效字典
            halls: Hall 列表
            rooms: Room 列表

        Returns:
            wing 目录路径
        """
        wing_name = wing_dict.get("name", wing_dict.get("wing_id", "unknown"))
        wing_dir = self.root_dir / "wings" / wing_name
        wing_dir.mkdir(parents=True, exist_ok=True)

        with open(wing_dir / "wing.json", "w", encoding="utf-8") as f:
            json.dump(wing_dict, f, indent=2, ensure_ascii=False)

        if halls:
            with open(wing_dir / "halls.json", "w", encoding="utf-8") as f:
                json.dump(halls, f, indent=2, ensure_ascii=False)

        if rooms:
            with open(wing_dir / "rooms.json", "w", encoding="utf-8") as f:
                json.dump(rooms, f, indent=2, ensure_ascii=False)

        self._index["wings"][wing_name] = {
            "wing_id": wing_dict.get("wing_id", ""),
            "saved_at": time.time(),
            "hall_count": len(halls) if halls else 0,
            "room_count": len(rooms) if rooms else 0,
        }

        self._save_count += 1
        self._flush_index()
        return str(wing_dir)

    def save_drawer(self, drawer_dict: Dict,
                     closet_dict: Dict = None) -> str:
        """保存 Drawer + Closet — 对标 MemPalace 逐字存储"""

        drawer_id = drawer_dict.get("drawer_id", f"drawer_{uuid.uuid4().hex[:8]}")

        month = time.strftime("%Y-%m")
        drawer_dir = self.root_dir / "wings" / "_drawers" / month
        drawer_dir.mkdir(parents=True, exist_ok=True)

        drawer_path = drawer_dir / f"{drawer_id}.json"
        with open(drawer_path, "w", encoding="utf-8") as f:
            json.dump(drawer_dict, f, indent=2, ensure_ascii=False)

        if closet_dict:
            closet_dir = self.root_dir / "closets" / month
            closet_dir.mkdir(parents=True, exist_ok=True)
            closet_id = closet_dict.get("closet_id", drawer_id + "_closet")
            closet_path = closet_dir / f"{closet_id}.json"
            with open(closet_path, "w", encoding="utf-8") as f:
                json.dump(closet_dict, f, indent=2, ensure_ascii=False)

        self._save_count += 1
        return str(drawer_path)

    def save_drawer_batch(self, drawers: List[Dict],
                           closets: List[Dict] = None) -> int:
        """批量保存"""
        count = 0
        for i, d in enumerate(drawers):
            c = closets[i] if closets and i < len(closets) else None
            self.save_drawer(d, c)
            count += 1
        return count

    def _flush_index(self):
        with open(self.root_dir / "index.json", "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2, ensure_ascii=False)

    # ═══════════════════════════════════════════
    #  加载
    # ═══════════════════════════════════════════

    def load_wing(self, wing_name: str) -> Optional[Dict]:
        wing_path = self.root_dir / "wings" / wing_name / "wing.json"
        if not wing_path.exists():
            return None
        self._load_count += 1
        with open(wing_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_drawer(self, drawer_id: str,
                     month: str = None) -> Optional[Dict]:
        if month is None:
            month = time.strftime("%Y-%m")

        path = self.root_dir / "wings" / "_drawers" / month / f"{drawer_id}.json"
        if path.exists():
            self._load_count += 1
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        for m_dir in sorted(
            (self.root_dir / "wings" / "_drawers").glob("*"),
            reverse=True,
        ):
            if m_dir.is_dir():
                p = m_dir / f"{drawer_id}.json"
                if p.exists():
                    self._load_count += 1
                    with open(p, "r", encoding="utf-8") as f:
                        return json.load(f)

        return None

    def load_closet(self, closet_id: str,
                     month: str = None) -> Optional[Dict]:
        if month is None:
            month = time.strftime("%Y-%m")

        path = self.root_dir / "closets" / month / f"{closet_id}.json"
        if path.exists():
            self._load_count += 1
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        for m_dir in sorted(
            (self.root_dir / "closets").glob("*"),
            reverse=True,
        ):
            if m_dir.is_dir():
                p = m_dir / f"{closet_id}.json"
                if p.exists():
                    self._load_count += 1
                    with open(p, "r", encoding="utf-8") as f:
                        return json.load(f)

        return None

    def load_recent_drawers(self, n: int = 20) -> List[Dict]:
        drawers_dir = self.root_dir / "wings" / "_drawers"
        files = sorted(
            drawers_dir.rglob("*.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        results = []
        for fp in files[:n]:
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    results.append(json.load(f))
            except Exception as e:
                logger.warning("load_recent_drawers 执行失败: %s", e)
        self._load_count += len(results)
        return results

    # ═══════════════════════════════════════════
    #  搜索
    # ═══════════════════════════════════════════

    def search_closets(self, query: str, max_results: int = 10,
                        hall_type: str = None) -> List[Dict]:
        """搜索 AAAK 压缩摘要 — 对标 MemPalace 快读搜索"""
        closet_dir = self.root_dir / "closets"
        results = []

        query_lower = query.lower()
        query_chars = set(query_lower)

        for json_file in sorted(
            closet_dir.rglob("*.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        ):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    closet = json.load(f)

                if hall_type and closet.get("hall_type") != hall_type:
                    continue

                score = self._match_score(query_lower, query_chars, closet)
                if score > 0:
                    results.append({
                        "closet": closet,
                        "score": score,
                        "file": str(json_file),
                    })
            except Exception as e:
                logger.warning("search_closets 执行失败: %s", e)

            if len(results) >= max_results * 3:
                break

        results.sort(key=lambda x: x["score"], reverse=True)
        self._load_count += len(results)
        return results[:max_results]

    def search_drawers(self, query: str, max_results: int = 10) -> List[Dict]:
        """搜索全文 Drawer"""
        drawer_dir = self.root_dir / "wings" / "_drawers"
        results = []
        query_lower = query.lower()
        query_chars = set(query_lower)

        for json_file in sorted(
            drawer_dir.rglob("*.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        ):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    drawer = json.load(f)

                score = self._match_score(
                    query_lower, query_chars,
                    drawer, field="content",
                )
                if score > 0:
                    results.append({
                        "drawer": drawer,
                        "score": score,
                        "file": str(json_file),
                    })
            except Exception as e:
                logger.warning("search_drawers 执行失败: %s", e)

            if len(results) >= max_results * 3:
                break

        results.sort(key=lambda x: x["score"], reverse=True)
        self._load_count += len(results)
        return results[:max_results]

    def _match_score(self, query_lower: str, query_chars: set,
                      record: Dict, field: str = "summary_short") -> float:
        text = record.get(field, "")
        if not text:
            for key in ["summary_short", "summary_medium", "what", "why", "how"]:
                text = record.get(key, "")
                if text:
                    break
        if not text:
            text = str(record)
        text_lower = text.lower()

        score = 0.0
        if query_lower in text_lower:
            score = 1.0

        for q_word in query_lower.split():
            if q_word in text_lower:
                score += 0.3

        char_overlap = len(query_chars & set(text_lower))
        score += char_overlap / max(len(query_chars), 1) * 0.2

        return min(score, 1.0)

    # ═══════════════════════════════════════════
    #  备份/审计
    # ═══════════════════════════════════════════

    def backup(self, label: str = None) -> str:
        """创建备份 — 对标天牢版本管理"""
        if label is None:
            label = time.strftime("%Y-%m-%d_%H%M%S")
        backup_base = self.root_dir.parent / "_backups"
        backup_dir = backup_base / f"memory_backup_{label}"
        if backup_dir.exists():
            shutil.rmtree(str(backup_dir), ignore_errors=True)
        shutil.copytree(str(self.root_dir), str(backup_dir))
        return str(backup_dir)

    def list_backups(self) -> List[Dict]:
        backup_base = self.root_dir.parent / "_backups"
        backups = []
        if not backup_base.exists():
            return backups
        for d in backup_base.glob("memory_backup_*"):
            if d.is_dir():
                backups.append({
                    "label": d.name.replace("memory_backup_", ""),
                    "path": str(d),
                    "created": d.stat().st_mtime,
                })
        backups.sort(key=lambda x: x["created"], reverse=True)
        return backups

    def restore_backup(self, label: str) -> bool:
        backup_dir = self.root_dir.parent / "_backups" / f"memory_backup_{label}"
        if not backup_dir.exists():
            return False

        shutil.rmtree(str(self.root_dir), ignore_errors=True)
        shutil.copytree(str(backup_dir), str(self.root_dir))
        self._init_dirs()
        return True

    def create_audit_trail(self, wing_name: str) -> Dict[str, Any]:
        """创建审计追踪 — 对标 MemPalace 决策链追溯

        生成 Wing 的完整决策链记录,
        包含时间线、实体演化、关联变更。
        """
        wing_data = self.load_wing(wing_name)
        if not wing_data:
            return {"error": f"wing {wing_name} not found"}

        wing_dir = self.root_dir / "wings" / wing_name
        file_timeline = []

        for f in sorted(wing_dir.rglob("*.json")):
            file_timeline.append({
                "file": f.name,
                "modified": f.stat().st_mtime,
                "size": f.stat().st_size,
            })

        return {
            "wing_name": wing_name,
            "wing_metadata": wing_data,
            "file_timeline": file_timeline,
            "backups_available": len(self.list_backups()),
            "generated_at": time.time(),
        }

    def export_walkable_tree(self) -> Dict[str, Any]:
        """导出可遍历的 Wing→Hall→Room→Drawer 树"""
        tree = {"wings": {}}

        for wing_name in self._index.get("wings", {}):
            wing_data = self.load_wing(wing_name) or {}
            wing_entry = {"metadata": wing_data, "halls": {}, "rooms": {}}

            wing_dir = self.root_dir / "wings" / wing_name

            halls_file = wing_dir / "halls.json"
            if halls_file.exists():
                with open(halls_file, "r", encoding="utf-8") as f:
                    halls = json.load(f)
                    for h in halls:
                        wing_entry["halls"][h.get("name", h.get("hall_id"))] = h

            rooms_file = wing_dir / "rooms.json"
            if rooms_file.exists():
                with open(rooms_file, "r", encoding="utf-8") as f:
                    rooms = json.load(f)
                    for r in rooms:
                        wing_entry["rooms"][r.get("name", r.get("room_id"))] = r

            tree["wings"][wing_name] = wing_entry

        tree["closet_count"] = sum(
            1 for _ in (self.root_dir / "closets").rglob("*.json")
        )
        return tree

    # ═══════════════════════════════════════════
    #  统计
    # ═══════════════════════════════════════════

    def get_statistics(self) -> Dict[str, Any]:
        drawer_count = sum(
            1 for _ in (self.root_dir / "wings" / "_drawers").rglob("*.json")
        )
        closet_count = sum(
            1 for _ in (self.root_dir / "closets").rglob("*.json")
        )

        total_size = 0
        for f in self.root_dir.rglob("*"):
            if f.is_file():
                total_size += f.stat().st_size

        return {
            "root_dir": str(self.root_dir),
            "n_wings": len(self._index.get("wings", {})),
            "n_drawers": drawer_count,
            "n_closets": closet_count,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "save_count": self._save_count,
            "load_count": self._load_count,
            "backups": len(self.list_backups()),
            "version": self._VERSION,
        }


__all__ = ["IsolationMemoryBridge"]

TianLaoMemoryBridge = IsolationMemoryBridge  # [品牌兼容] 旧名别名指向同一类（新代码请用 IsolationMemoryBridge）
