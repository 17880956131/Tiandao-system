# -*- coding: utf-8 -*-
"""
记忆蒸馏优化管理器 — 超过一天自动触发记忆蒸馏优化格式整理

核心机制:
  1. 记忆文件时间戳检测
  2. 超过24小时的记忆自动触发蒸馏优化流程
  3. 整合 Cleaner → Refinery → Distiller 三级流水线

设计原则:
  - 时间驱动：每次启动时扫描，发现超过1天的记忆触发蒸馏
  - 零配置：使用项目内建默认值，也支持通过 ForgettingConfig 定制
  - 幂等安全：同一记忆不会重复蒸馏，记录上次蒸馏时间戳
  - 性能友好：后台线程执行，不阻塞主系统启动

用法:

  from common.L4_0_engines.memory.optimizer import MemoryOptimizer
  optimizer = MemoryOptimizer()
  
  # 方式1: 同步执行
  report = optimizer.run_if_needed()
  
  # 方式2: 后台守护线程
  optimizer.start_daemon()
  # ... 系统运行中自动扫描优化
  
  # 强制立即执行
  report = optimizer.run_now(force=True)
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


from common.L1_0_definitions.types.memory.optimizer_types import MemoryFileInfo

logger = logging.getLogger("MemoryOptimizer")


# ═══════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════


@dataclass
class OptimizationReport:
    """记忆优化报告"""
    scanned: int = 0
    aged_count: int = 0                 # 超过一天的记忆数
    cleaned: int = 0                    # 格式清洗的文件数
    refined: int = 0                    # 精炼的文件数
    distilled: int = 0                  # 蒸馏的文件数
    archived: int = 0                   # 归档的文件数
    freed_bytes: int = 0
    elapsed_ms: float = 0.0
    errors: List[str] = field(default_factory=list)
    categories: Dict[str, int] = field(default_factory=dict)
    last_run_at: float = 0.0

    def summary(self) -> str:
        lines = [
            f"扫描={self.scanned}",
            f"超期={self.aged_count}",
            f"清洗={self.cleaned}",
            f"精炼={self.refined}",
            f"蒸馏={self.distilled}",
            f"归档={self.archived}",
            f"释放={self.freed_bytes / 1024:.1f}KB",
            f"耗时={self.elapsed_ms:.0f}ms",
        ]
        if self.categories:
            cat_str = " ".join(f"{k}={v}" for k, v in self.categories.items())
            lines.append(f"分类: {cat_str}")
        if self.errors:
            lines.append(f"错误={len(self.errors)}")
        return " | ".join(lines)


# ═══════════════════════════════════════════════════════════════
# 蒸馏记录持久化
# ═══════════════════════════════════════════════════════════════


class DistillationTracker:
    """蒸馏记录追踪器 — 防止同一记忆不被重复蒸馏"""

    TRACKER_FILE = path_canon.canonicalize("data/memory_distillation_tracker.json")

    def __init__(self, project_root: Optional[str] = None):
        if project_root is None:
            try:
                from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                project_root = str(PROJECT_ROOT)
            except Exception as e:
                logger.warning("__init__ 执行失败: %s", e)
                project_root = str(Path(__file__).resolve().parent.parent.parent.parent)
        self._root = project_root
        self._tracker_path = os.path.join(self._root, self.TRACKER_FILE)
        self._records: Dict[str, float] = {}
        self._load()

    def _load(self):
        try:
            if os.path.exists(self._tracker_path):
                with open(self._tracker_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._records = data.get("records", {})
            else:
                os.makedirs(os.path.dirname(self._tracker_path), exist_ok=True)
                self._save()
        except Exception as e:
            logger.debug("追踪记录加载失败: %s", str(e)[:60])
            self._records = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self._tracker_path), exist_ok=True)
            with open(self._tracker_path, "w", encoding="utf-8") as f:
                json.dump({"records": self._records, "updated_at": time.time()}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.debug("追踪记录保存失败: %s", str(e)[:60])

    def get_last_distilled(self, file_path: str) -> float:
        """获取文件的上次蒸馏时间戳"""
        return self._records.get(file_path, 0.0)

    def mark_distilled(self, file_path: str):
        """标记文件已蒸馏"""
        self._records[file_path] = time.time()
        self._save()

    def is_recently_distilled(self, file_path: str, hours: float = 23.0) -> bool:
        """是否在指定小时内已蒸馏过"""
        last = self.get_last_distilled(file_path)
        if last == 0.0:
            return False
        return (time.time() - last) < (hours * 3600)

    def cleanup_old(self, max_age_days: int = 30):
        """清理超过指定天数的追踪记录
        :param max_age_days: 保留的最大天数
        """
        cutoff = time.time() - max_age_days * 86400
        removed = 0
        for path in list(self._records.keys()):
            if self._records[path] < cutoff:
                del self._records[path]
                removed += 1
        if removed > 0:
            self._save()
            logger.info("[追踪器] 清理 %d 条过期追踪记录", removed)


# ═══════════════════════════════════════════════════════════════
# 记忆优化器
# ═══════════════════════════════════════════════════════════════


class MemoryOptimizer:
    """记忆蒸馏优化管理器

    核心流程:
      扫描 → 检测超期 → 清洗 → 精炼 → 蒸馏 → 归档
    """

    # 扫描的记忆目录（按优先级排序）
    MEMORY_PATHS = [
        "data/frequency_memories",       # 频率记忆 (主目录)
        "data/states",                    # 状态文件
        "data/learn",                    # 学习轨迹
        "data/storage/safety_guard",     # 安全检查点
    ]

    # 文件扩展名和对应的类别映射
    EXT_CATEGORY_MAP = {
        ".mem": "memory",
        ".json": "trace",
    }

    def __init__(
        self,
        age_threshold_hours: float = 24.0,
        project_root: Optional[str] = None,
    ):
        """初始化记忆优化器

        :param age_threshold_hours: 触发蒸馏的记忆年龄阈值（小时），默认24小时
        :param project_root: 项目根目录
        """
        if project_root is None:
            try:
                from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                project_root = str(PROJECT_ROOT)
            except Exception as e:
                logger.warning("__init__ 执行失败: %s", e)
                project_root = str(Path(__file__).resolve().parent.parent.parent.parent)
        self._root = project_root

        self.age_threshold_hours = age_threshold_hours
        self._tracker = DistillationTracker(project_root=project_root)

        # 后台线程控制
        self._daemon_thread: Optional[threading.Thread] = None
        self._daemon_stop_event = threading.Event()
        self._running = False
        self._last_run_at: float = 0.0

        logger.info(
            "[MemoryOptimizer] 初始化完成: 阈值=%.1f小时 根目录=%s",
            self.age_threshold_hours,
            self._root,
        )

    # ── 公开接口 ──

    def run_if_needed(self) -> OptimizationReport:
        """如果有超过一天的记忆存在则执行优化
        """
        logger.info("[MemoryOptimizer] 开始扫描记忆优化检查...")
        t0 = time.time()
        report = OptimizationReport()

        # 1. 扫描记忆文件
        files = self._scan_memory_files()
        report.scanned = len(files)
        if report.scanned == 0:
            report.elapsed_ms = (time.time() - t0) * 1000
            logger.info("[MemoryOptimizer] 无记忆文件需要处理")
            return report

        # 2. 检测超期记忆
        aged_files = [f for f in files if f.needs_distillation]
        report.aged_count = len(aged_files)

        if report.aged_count == 0:
            report.elapsed_ms = (time.time() - t0) * 1000
            logger.info(
                "[MemoryOptimizer] 扫描=%d 无超期记忆 (阈值=%.1f小时)",
                report.scanned,
                self.age_threshold_hours,
            )
            return report

        logger.info(
            "[MemoryOptimizer] 发现 %d/%d 个记忆文件超过 %.1f 小时，开始蒸馏优化",
            report.aged_count, report.scanned, self.age_threshold_hours,
        )

        # 3. 分类统计
        category_counts: Dict[str, int] = {}
        for f in aged_files:
            category_counts[f.category] = category_counts.get(f.category, 0) + 1
        report.categories = category_counts

        # 4. 执行三级优化流水线
        try:
            report.cleaned = self._run_cleaner()
        except Exception as e:
            report.errors.append(f"cleaner: {str(e)[:80]}")
            logger.warning("[MemoryOptimizer] 格式清洗失败: %s", str(e)[:80])

        try:
            report.refined = self._run_refinery()
        except Exception as e:
            report.errors.append(f"refinery: {str(e)[:80]}")
            logger.warning("[MemoryOptimizer] 记忆精炼失败: %s", str(e)[:80])

        try:
            distill_result = self._run_distiller()
            report.distilled = distill_result.get("distilled", 0)
            report.archived = distill_result.get("archived", 0)
            report.freed_bytes = distill_result.get("freed_bytes", 0)
        except Exception as e:
            report.errors.append(f"distiller: {str(e)[:80]}")
            logger.warning("[MemoryOptimizer] 记忆蒸馏失败: %s", str(e)[:80])

        # 5. 标记蒸馏记录
        for f in aged_files:
            self._tracker.mark_distilled(f.path)

        report.elapsed_ms = (time.time() - t0) * 1000
        report.last_run_at = time.time()
        self._last_run_at = report.last_run_at

        logger.info(
            "[MemoryOptimizer] 优化完成: %s",
            report.summary(),
        )
        return report

    def run_now(self, force: bool = False) -> OptimizationReport:
        """立即执行优化（忽略内部时间检查）
        :param force: 是否强制执行（忽略最近蒸馏检查）
        """
        if force:
            # 强制：临时降低阈值为0，让所有记忆都被视为超期
            old_threshold = self.age_threshold_hours
            self.age_threshold_hours = 0.0
            try:
                return self.run_if_needed()
            finally:
                self.age_threshold_hours = old_threshold
        else:
            return self.run_if_needed()

    def start_daemon(self, check_interval_hours: float = 1.0) -> None:
        """启动后台守护线程，定期扫描优化
        :param check_interval_hours: 检查间隔小时数
        """
        if self._running:
            logger.info("[MemoryOptimizer] 守护线程已在运行")
            return

        self._running = True
        self._daemon_stop_event.clear()
        interval_sec = max(60.0, check_interval_hours * 3600)

        def _daemon_loop():
            logger.info(
                "[MemoryOptimizer] 守护线程启动: 间隔=%.1f小时",
                check_interval_hours,
            )
            while not self._daemon_stop_event.is_set():
                try:
                    self.run_if_needed()
                except Exception as e:
                    logger.warning(
                        "[MemoryOptimizer] 守护线程异常: %s", str(e)[:80]
                    )
                # 睡眠等待，可中断
                if self._daemon_stop_event.wait(interval_sec):
                    break
            logger.info("[MemoryOptimizer] 守护线程已停止")
            self._running = False

        self._daemon_thread = threading.Thread(
            target=_daemon_loop,
            name="MemoryOptimizer-Daemon",
            daemon=True,
        )
        self._daemon_thread.start()

    def stop_daemon(self) -> None:
        """停止后台守护线程"""
        if self._daemon_thread and self._daemon_thread.is_alive():
            self._daemon_stop_event.set()
            self._daemon_thread.join(timeout=5.0)
        logger.info("[MemoryOptimizer] 已请求停止守护线程")

    def get_status(self) -> Dict[str, Any]:
        """获取优化器状态"""
        return {
            "age_threshold_hours": self.age_threshold_hours,
            "last_run_at": self._last_run_at,
            "daemon_running": self._running,
            "tracker_records": len(self._tracker._records),
        }

    # ── 内部实现: 扫描 ──

    def _scan_memory_files(self) -> List[MemoryFileInfo]:
        """扫描所有记忆文件并评估是否需要蒸馏"""
        result: List[MemoryFileInfo] = []
        now = time.time()

        for rel_path in self.MEMORY_PATHS:
            full_path = os.path.join(self._root, rel_path)
            if not os.path.isdir(full_path):
                continue

            try:
                for root, dirs, files in os.walk(full_path):
                    # 跳过压缩/蒸馏输出目录以避免重复处理
                    dirs[:] = [d for d in dirs if d not in ("compressed",
                                                               "distilled_archive")]
                    for fname in files:
                        fpath = os.path.join(root, fname)
                        try:
                            info = self._analyze_file(fpath, now)
                            if info is not None:
                                result.append(info)
                        except Exception as e:
                            logger.warning("_scan_memory_files 执行失败: %s", e)
                            continue
            except Exception as e:
                logger.debug("扫描目录失败 %s: %s", full_path, str(e)[:60])

        return result

    def _analyze_file(self, fpath: str, now: float) -> Optional[MemoryFileInfo]:
        """分析单个记忆文件"""
        try:
            stat = os.stat(fpath)
            ext = os.path.splitext(fpath)[1].lower()

            # 只处理已知的记忆文件类型
            if ext not in self.EXT_CATEGORY_MAP:
                # 检查文件名是否为记忆文件
                if not (fpath.endswith(".mem") or
                          "learn_trace" in fpath or
                          "guard_checkpoint" in fpath):
                    return None

            category = self.EXT_CATEGORY_MAP.get(ext, self._detect_category(fpath))
            age_hours = (now - stat.st_mtime) / 3600.0

            # 检查是否最近已蒸馏
            last_distilled = self._tracker.get_last_distilled(fpath)
            needs = (age_hours >= self.age_threshold_hours
                      and not self._tracker.is_recently_distilled(fpath))

            return MemoryFileInfo(
                path=fpath,
                size_bytes=stat.st_size,
                created_at=getattr(stat, "st_ctime", stat.st_mtime),
                modified_at=stat.st_mtime,
                age_hours=age_hours,
                category=category,
                last_distilled_at=last_distilled,
                needs_distillation=needs,
            )
        except Exception as e:
            logger.warning("_analyze_file 执行失败: %s", e)
            return None

    @staticmethod
    def _detect_category(fpath: str) -> str:
        """根据路径和文件名推断类别"""
        name = os.path.basename(fpath).lower()
        if "learn" in name or "trace" in name:
            return "trace"
        elif "guard" in name or "checkpoint" in name:
            return "checkpoint"
        elif "state" in name:
            return "state"
        else:
            return "memory"

    # ── 内部实现: 三级流水线 ──

    def _run_cleaner(self) -> int:
        """执行记忆格式清洗
        返回清洗的文件数"""
        try:
            from common.L4_0_engines.memory.cleaner import clean_memories_on_startup, MemoryCleaner

            memory_dir = os.path.join(self._root, "data/frequency_memories")
            if not os.path.isdir(memory_dir):
                return 0

            cleaner = MemoryCleaner(
                memory_dir=memory_dir,
                archive_dir=os.path.join(self._root, "data/memory_archive"),
            )
            report = cleaner.clean()
            logger.info(
                "[MemoryOptimizer] 格式清洗: %s", report.summary()
            )
            return report.valid
        except Exception as e:
            logger.warning("[MemoryOptimizer] 清洗器调用失败: %s", str(e)[:60])
            return 0

    def _run_refinery(self) -> int:
        """执行记忆精炼（四阶段提纯）
        返回精炼的文件数

        MemoryRefinery 是 L4 同级纯算法（与 MemoryCleaner 概念对齐），本地导入；
        保留 try/except 仅为对可选运行时依赖的防御，非跨层容错。
        """
        try:
            from common.L4_0_engines.memory.refinery import (
                refine_memories_on_startup,
                MemoryRefinery
            )

            memory_dir = os.path.join(self._root, "data/frequency_memories")
            if not os.path.isdir(memory_dir):
                return 0

            refinery = MemoryRefinery(
                memory_dir=memory_dir,
                archive_dir=os.path.join(self._root, "data/memory_archive"),
            )
            report = refinery.refine()
            logger.info(
                "[MemoryOptimizer] 记忆精炼: %s", report.summary()
            )
            return report.kept
        except Exception as e:
            logger.warning("[MemoryOptimizer] 精炼器调用失败: %s", str(e)[:60])
            return 0

    def _run_distiller(self) -> Dict[str, int]:
        """执行记忆蒸馏（三层蒸馏流水线）— 返回蒸馏结果字典。

        [P561-遗留] 蒸馏引擎尚未实现：memory_distiller.yaml 配置与
        MemoryDistiller 类均缺失（仅 memory/distiller.py 配置加载器存在；
        原 import 指向不存在的 cognitive.memory.memory.memory_distiller）。
        此入口为设计占位，静默跳过（debug），不打误导性 warning。
        引擎实现后再接线：扫描 data/state/trunk_memories.json 等记忆文件 →
        提炼/归档/清理，配置驱动（待建 configs/memory/memory_distiller.yaml）。
        """
        logger.debug("[MemoryOptimizer] 蒸馏引擎待实现（P561），跳过")
        return {"distilled": 0, "archived": 0, "freed_bytes": 0}


# ═══════════════════════════════════════════════════════════════
# 全局便捷入口
# ═══════════════════════════════════════════════════════════════


_global_optimizer: Optional[MemoryOptimizer] = None


def get_memory_optimizer(
    age_threshold_hours: float = 24.0,
    project_root: Optional[str] = None,
) -> MemoryOptimizer:
    """获取全局记忆优化器实例"""
    global _global_optimizer
    if _global_optimizer is None:
        _global_optimizer = MemoryOptimizer(
            age_threshold_hours=age_threshold_hours,
            project_root=project_root,
        )
    return _global_optimizer


def optimize_if_needed() -> OptimizationReport:
    """便捷入口: 如果记忆超过一天则执行优化"""
    return get_memory_optimizer().run_if_needed()


def optimize_now(force: bool = False) -> OptimizationReport:
    """便捷入口: 立即执行优化"""
    return get_memory_optimizer().run_now(force=force)


__all__ = [
    "MemoryOptimizer",
    "MemoryFileInfo",
    "OptimizationReport",
    "DistillationTracker",
    "get_memory_optimizer",
    "optimize_if_needed",
    "optimize_now",
]

