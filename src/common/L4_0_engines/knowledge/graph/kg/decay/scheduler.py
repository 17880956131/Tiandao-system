# -*- coding: utf-8 -*-
"""知识图谱时间衰减调度器 — 周期性置信度衰减 + 超阈值自动清理

对接 Tianshu(GraphStorage) 和 kg_self_builder(KGStorage) 两套图存储
通过 ForgettingConfig.knowledge_decay 统一配置参数
"""


from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, List, Optional

logger = get_logger("kg_decay")


class KnowledgeDecayScheduler:
    """知识图谱时间衰减调度器

    两种运行模式:
    1. 手动调用 run_once() — 显式触发一次衰减扫描
    2. 后台守护线程 — 周期性自动运行
    """

    def __init__(self, interval_sec: float = 3600.0,
                  decay_rate: float = 0.001,
                  cleanup_threshold: float = 0.01,
                  max_cleanup_per_cycle: int = 100):
        self._interval_sec = interval_sec
        self._decay_rate = decay_rate
        self._cleanup_threshold = cleanup_threshold
        self._max_cleanup_per_cycle = max_cleanup_per_cycle

        self._tianshu_storage: Any = None
        self._kg_self_builder: Any = None

        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.RLock()
        self._last_run: float = 0.0
        self._total_decayed: int = 0
        self._total_cleaned: int = 0
        self._cycle_count: int = 0

        self._on_decay_callbacks: List[Any] = []
        self._on_cleanup_callbacks: List[Any] = []

    def bind_tianshu(self, tianshu_storage: Any) -> None:
        """绑定天书系统的GraphStorage实例"""
        self._tianshu_storage = tianshu_storage

    def bind_kg_self_builder(self, kg_self_builder: Any) -> None:
        """绑定kg_self_builder实例"""
        self._kg_self_builder = kg_self_builder

    def run_once(self) -> Dict[str, Any]:
        """手动触发一次衰减扫描 + 清理"""
        with self._lock:
            result = {
                "cycle": self._cycle_count + 1,
                "tianshu_relations_decayed": 0,
                "tianshu_relations_cleaned": 0,
                "kg_self_decayed": 0,
                "kg_self_cleaned": 0,
                "errors": [],
            }

            if self._tianshu_storage is not None:
                try:
                    r = self._decay_tianshu()
                    result["tianshu_relations_decayed"] = r["decayed"]
                    result["tianshu_relations_cleaned"] = r["cleaned"]
                except Exception as e:
                    logger.error("Tianshu衰减失败: %s", e)
                    result["errors"].append(f"tianshu: {e}")

            if self._kg_self_builder is not None:
                try:
                    r = self._decay_kg_self_builder()
                    result["kg_self_decayed"] = r["decayed"]
                    result["kg_self_cleaned"] = r["cleaned"]
                except Exception as e:
                    logger.error("KG自构建衰减失败: %s", e)
                    result["errors"].append(f"kg_self_builder: {e}")

            total_decayed = result["tianshu_relations_decayed"] + result["kg_self_decayed"]
            total_cleaned = result["tianshu_relations_cleaned"] + result["kg_self_cleaned"]

            self._total_decayed += total_decayed
            self._total_cleaned += total_cleaned
            self._cycle_count += 1
            self._last_run = time.time()

            result["total_decayed"] = total_decayed
            result["total_cleaned"] = total_cleaned
            result["cumulative_decayed"] = self._total_decayed
            result["cumulative_cleaned"] = self._total_cleaned

            if total_cleaned > 0:
                for cb in self._on_cleanup_callbacks:
                    try:
                        cb(self, total_cleaned)
                    except Exception as e:
                        logger.warning("清理回调异常: %s", e)

            if total_decayed > 0:
                for cb in self._on_decay_callbacks:
                    try:
                        cb(self, total_decayed)
                    except Exception as e:
                        logger.warning("衰减回调异常: %s", e)

            return result

    def _decay_tianshu(self) -> Dict[str, int]:
        """对天书系统的GraphStorage执行衰减"""
        storage = self._tianshu_storage
        if storage is None or not hasattr(storage, "_conn"):
            return {"decayed": 0, "cleaned": 0}

        decayed = 0
        cleaned = 0
        now = time.time()

        conn = storage._conn
        cur = conn.execute(
            "SELECT subject, predicate, object, confidence, timestamp "
            "FROM relations ORDER BY confidence ASC")
        rows = cur.fetchall()

        for row in rows:
            subject, predicate, obj, confidence, ts = row
            if ts is None or ts <= 0:
                continue

            days = (now - float(ts)) / 86400.0
            decay_factor = 1.0 - self._decay_rate * days
            decay_factor = max(decay_factor, 0.0)
            new_conf = confidence * max(decay_factor, 0.005)

            if new_conf <= self._cleanup_threshold:
                if cleaned < self._max_cleanup_per_cycle:
                    conn.execute(
                        "DELETE FROM relations WHERE subject=? AND predicate=? AND object=?",
                        (subject, predicate, obj))
                    cleaned += 1
            elif abs(new_conf - confidence) > 0.0005:
                conn.execute(
                    "UPDATE relations SET confidence=? WHERE subject=? AND predicate=? AND object=?",
                    (round(new_conf, 4), subject, predicate, obj))
                decayed += 1

        if decayed > 0 or cleaned > 0:
            conn.commit()

        return {"decayed": decayed, "cleaned": cleaned}

    def _decay_kg_self_builder(self) -> Dict[str, int]:
        """对kg_self_builder的KGStorage执行衰减"""
        kg = self._kg_self_builder
        if kg is None:
            return {"decayed": 0, "cleaned": 0}

        storage = kg.storage if hasattr(kg, "storage") else None
        if storage is None:
            return {"decayed": 0, "cleaned": 0}

        decayed = 0
        cleaned = 0
        now = time.time()

        try:
            all_relations = storage.get_all_relations()
        except Exception as e:
            logger.warning("_decay_kg_self_builder 执行失败: %s", e)
            return {"decayed": 0, "cleaned": 0}

        for rel in all_relations:
            ts = getattr(rel, "timestamp", 0)
            if ts is None or ts <= 0:
                continue

            days = (now - float(ts)) / 86400.0
            decay_factor = 1.0 - self._decay_rate * days
            decay_factor = max(decay_factor, 0.0)
            new_conf = rel.confidence * max(decay_factor, 0.005)

            if new_conf <= self._cleanup_threshold:
                if cleaned < self._max_cleanup_per_cycle:
                    try:
                        storage.delete_relation(rel)
                        cleaned += 1
                    except Exception as e:
                        logger.warning("_decay_kg_self_builder 执行失败: %s", e)
            elif abs(new_conf - rel.confidence) > 0.0005:
                rel.confidence = round(new_conf, 4)
                try:
                    storage.add_relation(rel)
                    decayed += 1
                except Exception as e:
                    logger.warning("_decay_kg_self_builder 执行失败: %s", e)

        return {"decayed": decayed, "cleaned": cleaned}

    def start(self) -> bool:
        """启动后台守护线程，周期性执行衰减"""
        if self._running:
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                         name="kg-decay-scheduler")
        self._thread.start()
        logger.info("知识图谱衰减调度器已启动 interval=%.0fs decay_rate=%.4f "
                     "cleanup_threshold=%.4f",
                     self._interval_sec, self._decay_rate, self._cleanup_threshold)
        return True

    def stop(self) -> None:
        """停止后台线程"""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("知识图谱衰减调度器已停止")

    def _loop(self) -> None:
        while self._running:
            time.sleep(self._interval_sec)
            if not self._running:
                break
            try:
                self.run_once()
            except Exception as e:
                logger.error("衰减循环异常: %s", e)

    def on_decay(self, callback: Any) -> None:
        self._on_decay_callbacks.append(callback)

    def on_cleanup(self, callback: Any) -> None:
        self._on_cleanup_callbacks.append(callback)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "interval_sec": self._interval_sec,
                "decay_rate": self._decay_rate,
                "cleanup_threshold": self._cleanup_threshold,
                "max_cleanup_per_cycle": self._max_cleanup_per_cycle,
                "total_decayed": self._total_decayed,
                "total_cleaned": self._total_cleaned,
                "cycle_count": self._cycle_count,
                "last_run": self._last_run,
                "has_tianshu": self._tianshu_storage is not None,
                "has_kg_self_builder": self._kg_self_builder is not None,
            }

    def update_config(self, interval_sec: Optional[float] = None,
                       decay_rate: Optional[float] = None,
                       cleanup_threshold: Optional[float] = None,
                       max_cleanup_per_cycle: Optional[int] = None) -> None:
        with self._lock:
            if interval_sec is not None:
                self._interval_sec = interval_sec
            if decay_rate is not None:
                self._decay_rate = decay_rate
            if cleanup_threshold is not None:
                self._cleanup_threshold = cleanup_threshold
            if max_cleanup_per_cycle is not None:
                self._max_cleanup_per_cycle = max_cleanup_per_cycle
