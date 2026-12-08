# -*- coding: utf-8 -*-
r"""
记忆预加载器 — 启动时从磁盘恢复认知状态

顺序 (内→外):
  1. 记忆文件 (.mem) — 频率记忆单元
  2. 知识图谱 (knowledge_graph.json) — 实体+关系
  3. 认知状态 (tiandao_state.json) — 最后一次 save() 的状态
  4. 知识数据库 (knowledge.db) — SQLite 实体表

用法:
  preloader = MemoryPreloader()
  report = preloader.preload()
  # report.memory_count, report.kg_nodes, report.state_restored
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import List, Optional
from common.L1_0_definitions.strict_init import handle_init_error

import numpy as np

from ._types import MemoryPreloadReport
from common.L5_2_services.path.constants import (
    KNOWLEDGE_DB,  KNOWLEDGE_DIR, MEMORIES_DB,
)
from common.L1_0_definitions.constants.path_constants import DATA_DIR, LOGS_DIR

logger = logging.getLogger("MemoryPreloader")


class MemoryPreloader(BaseModule):
    r"""启动时按内→外顺序加载所有持久化记忆"""

    def __init__(self, project_root: Optional[str] = None):
        if project_root is None:
            try:
                from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                project_root = str(PROJECT_ROOT)
            except Exception as e:  # noqa: BLE001
                handle_init_error("memory_preloader", e, logger=logger)
                project_root = str(
                    Path(__file__).resolve().parent.parent.parent.parent
            )
        self._root = project_root
        self._report = MemoryPreloadReport()

    def preload(self) -> MemoryPreloadReport:
        """执行全部预加载，返回报告"""
        t0 = time.time()
        report = MemoryPreloadReport()

        # ══════ 1. 频率记忆 (.mem 文件) ══════
        self._load_mem_files(report)

        # ══════ 2. 知识图谱 JSON ══════
        self._load_knowledge_graph(report)

        # ══════ 3. 认知状态恢复 ══════
        self._load_cognitive_state(report)

        # ══════ 4. 知识数据库 SQLite ══════
        self._load_knowledge_db(report)

        report.duration_s = round(time.time() - t0, 3)
        self._report = report

        logger.info(
            "[MemoryPreloader] 完成: %d记忆 %.2f能量 %dKG节点 %dKG边 状态=%s 知识=%d行 (%.2fs)",
            report.memory_count, report.memory_avg_energy,
            report.kg_nodes, report.kg_edges,
            "✓" if report.state_restored else "✗",
            report.knowledge_db_rows, report.duration_s,
        )
        return report

    # ── 1. .mem 文件 ──

    def _load_mem_files(self, report: MemoryPreloadReport):
        mem_dirs = [
            os.path.join(self._root, str(DATA_DIR), "frequency_memories"),
            os.path.join(self._root, str(LOGS_DIR), "frequency_memories"),
            os.path.join(self._root, str(DATA_DIR), "states"),
        ]
        found = False
        for mem_dir in mem_dirs:
            if not os.path.isdir(mem_dir):
                continue
            count = 0
            energies: List[float] = []
            for fname in sorted(os.listdir(mem_dir)):
                if not fname.endswith(".mem"):
                    continue
                fpath = os.path.join(mem_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read()[:4096]
                    if not content.strip():
                        continue
                    count += 1
                    energy = self._extract_energy(content)
                    if energy is not None:
                        energies.append(energy)
                except Exception as e:  # noqa: BLE001
                    handle_init_error("memory_preloader", e, logger=logger)
                    report.errors.append(f".mem {fname}: {str(e)[:60]}")
            if count > 0:
                report.memory_count = count
                report.memory_avg_energy = round(
                    float(np.mean(energies)), 4) if energies else 0.0
                found = True
                break

        if not found:
            logger.info("[MemoryPreloader] .mem 目录不存在或无记忆文件")

    @staticmethod
    def _extract_energy(content: str) -> Optional[float]:
        # 尝试从 JSON 行中提取 energy 字段
        try:
            data = json.loads(content.split("\n")[0])
            if isinstance(data, dict):
                for key in ("energy", "consciousness_energy", "energy_value"):
                    if key in data:
                        return float(data[key])
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("_extract_energy 操作失败: %s", e)
        # 尝试正则匹配
        import re
        m = re.search(r'(?:energy|consciousness_energy)\s*[:=]\s*([\d.]+)', content)
        if m:
            return float(m.group(1))
        return None

    # ── 2. 知识图谱 JSON ──

    def _load_knowledge_graph(self, report: MemoryPreloadReport):
        kg_paths = [
            str(KNOWLEDGE_DIR / "knowledge_graph.json"),
            os.path.join(self._root, str(DATA_DIR), "knowledge_graph.json"),
        ]
        for kg_path in kg_paths:
            if not os.path.exists(kg_path):
                continue
            try:
                with open(kg_path, "r", encoding="utf-8") as f:
                    kg = json.load(f)
                if isinstance(kg, dict):
                    report.kg_nodes = kg.get("node_count", len(
                        kg.get("nodes", kg.get("entities", []))))
                    report.kg_edges = kg.get("edge_count", len(
                        kg.get("edges", kg.get("relations", []))))
                elif isinstance(kg, list):
                    report.kg_nodes = len(kg)
                logger.info("[MemoryPreloader] KG: %d节点 %d边 (%.1fKB)",
                            report.kg_nodes, report.kg_edges,
                            os.path.getsize(kg_path) / 1024)
                return
            except Exception as e:  # noqa: BLE001
                handle_init_error("memory_preloader", e, logger=logger)
                report.errors.append(f"KG: {str(e)[:60]}")

    # ── 3. 认知状态 JSON ──

    def _load_cognitive_state(self, report: MemoryPreloadReport):
        state_paths = [
            os.path.join(self._root, str(DATA_DIR), "states", "tiandao_state.json"),
            os.path.join(self._root, str(DATA_DIR), "tiandao_state.json"),
        ]
        for sp in state_paths:
            if not os.path.exists(sp):
                continue
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    state = json.load(f)
                report.state_restored = True
                report.state_tick = state.get("report", {}).get("total_tick", 0)
                report.state_agents = len(state.get("agents", {}))
                logger.info("[MemoryPreloader] 认知状态: tick=%d agents=%d (%.1fKB)",
                            report.state_tick, report.state_agents,
                            os.path.getsize(sp) / 1024)
                return
            except Exception as e:  # noqa: BLE001
                handle_init_error("memory_preloader", e, logger=logger)
                report.errors.append(f"State: {str(e)[:60]}")

    # ── 4. 知识数据库 SQLite ──

    def _load_knowledge_db(self, report: MemoryPreloadReport):
        db_path = str(KNOWLEDGE_DB)
        if not os.path.exists(db_path):
            db_path = os.path.join(self._root, str(DATA_DIR), "knowledge.db")
        if not os.path.exists(db_path):
            logger.info("[MemoryPreloader] knowledge.db 不存在")
            return

        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'")
            tables = cur.fetchone()[0]
            if tables > 0:
                try:
                    cur.execute("SELECT COUNT(*) FROM entities")
                    report.knowledge_db_rows = cur.fetchone()[0]
                except sqlite3.OperationalError as e:
                    logger.warning("_load_knowledge_db 操作失败: %s", e)
            conn.close()
            logger.info("[MemoryPreloader] knowledge.db: %d行 (%.1fKB)",
                        report.knowledge_db_rows,
                        os.path.getsize(db_path) / 1024)
        except Exception as e:  # noqa: BLE001
            handle_init_error("memory_preloader", e, logger=logger)
            report.errors.append(f"knowledge.db: {str(e)[:60]}")

    @property
    def report(self) -> MemoryPreloadReport:
        return self._report


def preload_memories(project_root: Optional[str] = None) -> MemoryPreloadReport:
    """便捷入口: 启动前预加载所有记忆"""
    preloader = MemoryPreloader(project_root=project_root)
    return preloader.preload()


__all__ = [
    "MemoryPreloader", "MemoryPreloadReport", "preload_memories",
]
