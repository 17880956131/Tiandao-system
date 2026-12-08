# -*- coding: utf-8 -*-
"""
记忆格式实时优化清洗器 — 每次系统启动时自动运行

职责:
  1. 扫描所有 .mem 文件的格式兼容性
  2. 将无法解码的旧格式/损坏文件归档到 memory_archive/
  3. 报告清洗统计（有效/损坏/修复/空文件）
  4. 通过回调联动 FrequencyMemoryManager 重新加载
  5. 支持格式版本迁移 (FRQv1 → 未来版本)

设计原则:
  - 不修改可正常解码的记忆文件（保留原始数据）
  - 损坏文件移动而非删除（可恢复）
  - 纯文本操作，无外部依赖
  - 清洗后生成报告供启动日志使用

用法:

  from common.L5_0_core.memory.ops.cleaner import MemoryCleaner
  cleaner = MemoryCleaner()
  report = cleaner.clean()
  # → {"total": 200, "valid": 150, "archived": 48, "empty": 2, ...}
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import base64
import hashlib
import json
import os
import re
import shutil
import struct
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from common.L4_1_models.cognitive.frequency.memory.system import (
    FrequencyMemoryManager, IntegratedConsciousnessSystem,
)
import logging
_logger = logging.getLogger(__name__)


VERSION = "FRQv1"
MEMORY_DIR = "data/frequency_memories"
ARCHIVE_DIR = path_canon.canonicalize("data/memory_archive")


@dataclass
class CleanReport:
    total_scanned: int = 0
    valid: int = 0
    archived_corrupt: int = 0
    archived_old_format: int = 0
    archived_empty: int = 0
    repaired: int = 0
    duplicates_found: int = 0
    format_upgraded: int = 0
    total_size_mb: float = 0.0
    freed_size_mb: float = 0.0
    errors: List[str] = field(default_factory=list)
    archived_ids: List[str] = field(default_factory=list)
    valid_ids: List[str] = field(default_factory=list)
    details: List[Dict[str, str]] = field(default_factory=list)
    duration_ms: float = 0.0

    def summary(self) -> str:
        lines = [
            f"扫描={self.total_scanned} 有效={self.valid}",
        ]
        if self.archived_corrupt:
            lines.append(f"归档损坏={self.archived_corrupt}")
        if self.archived_old_format:
            lines.append(f"归档旧格式={self.archived_old_format}")
        if self.archived_empty:
            lines.append(f"归档空文件={self.archived_empty}")
        if self.duplicates_found:
            lines.append(f"重复={self.duplicates_found}")
        if self.repaired:
            lines.append(f"修复={self.repaired}")
        if self.format_upgraded:
            lines.append(f"格式升级={self.format_upgraded}")
        lines.append(f"耗时={self.duration_ms:.0f}ms")
        return " | ".join(lines)


class MemoryCleaner:

    def __init__(
        self,
        memory_dir: str = MEMORY_DIR,
        archive_dir: str = ARCHIVE_DIR,
        logger=None,
    ):
        self.memory_dir = Path(memory_dir)
        self.archive_dir = Path(archive_dir)
        self.logger = logger
        self._on_reload: Optional[Callable] = None

        self.archive_dir.mkdir(parents=True, exist_ok=True)

    def set_reload_callback(self, callback: Callable[[], None]):
        self._on_reload = callback

    def clean(self, dry_run: bool = False) -> CleanReport:
        t0 = time.time()
        report = CleanReport()

        if not self.memory_dir.exists():
            report.errors.append(f"目录不存在: {self.memory_dir}")
            report.duration_ms = (time.time() - t0) * 1000
            return report

        mem_files = sorted(self.memory_dir.glob("*.mem"))
        report.total_scanned = len(mem_files)

        if report.total_scanned == 0:
            report.duration_ms = (time.time() - t0) * 1000
            return report

        seen_by_hash: Dict[str, Path] = {}
        should_reload = False

        for fp in mem_files:
            try:
                size = fp.stat().st_size
                report.total_size_mb += size / (1024 * 1024)

                if size == 0:
                    self._archive(fp, "empty_file", dry_run, report)
                    should_reload = True
                    continue

                raw = fp.read_text(encoding="utf-8", errors="replace")
                content_hash = hashlib.sha256(raw.encode()).hexdigest()

                if content_hash in seen_by_hash:
                    report.duplicates_found += 1
                    self._archive(fp, "duplicate", dry_run, report)
                    should_reload = True
                    continue
                seen_by_hash[content_hash] = fp

                parts = raw.split("|")

                if len(parts) < 7 or parts[0] != VERSION:
                    self._archive(fp, "old_format", dry_run, report)
                    should_reload = True
                    continue

                if not self._validate_basic_section(parts[1]):
                    self._archive(fp, "corrupt_basic", dry_run, report)
                    should_reload = True
                    continue

                if not self._validate_compressed_section(parts[2], "consciousness"):
                    self._archive(fp, "corrupt_consciousness", dry_run, report)
                    should_reload = True
                    continue

                if not self._validate_compressed_section(parts[3], "fluctuation"):
                    self._archive(fp, "corrupt_fluctuation", dry_run, report)
                    should_reload = True
                    continue

                if not self._validate_base64_section(parts[4], "natural_language"):
                    self._archive(fp, "corrupt_nl", dry_run, report)
                    should_reload = True
                    continue

                if not self._validate_base64_section(parts[5], "associations"):
                    self._archive(fp, "corrupt_assoc", dry_run, report)
                    should_reload = True
                    continue

                report.valid += 1
                report.valid_ids.append(fp.stem)
                report.details.append({"file": fp.name, "status": "valid", "size": size})

            except UnicodeDecodeError as e:
                _logger.warning("clean 执行失败: %s", e)
                self._archive(fp, "binary_file", dry_run, report)
                should_reload = True
            except Exception as e:
                self._archive(fp, f"unknown:{str(e)[:60]}", dry_run, report)
                should_reload = True

        report.duration_ms = (time.time() - t0) * 1000

        if should_reload and self._on_reload:
            try:
                self._on_reload()
            except Exception as e:
                if self.logger:
                    self.logger.warning("记忆重载失败: %s", e)

        return report

    def _validate_basic_section(self, encoded: str) -> bool:
        try:
            sub_parts = encoded.split("|")
            if len(sub_parts) != 3:
                return False
            b64_part, datetime_str, memory_id = sub_parts
            data = base64.b64decode(b64_part)
            if len(data) != 12:
                return False
            timestamp, seq_id = struct.unpack('>dI', data)
            return True
        except Exception as e:
            _logger.warning("_validate_basic_section 执行失败: %s", e)
            return False

    def _validate_compressed_section(self, encoded: str, label: str) -> bool:
        try:
            compressed = base64.b64decode(encoded)
            json_str = zlib.decompress(compressed).decode()
            data = json.loads(json_str)
            return isinstance(data, dict)
        except Exception as e:
            _logger.warning("_validate_compressed_section 执行失败: %s", e)
            return False

    def _validate_base64_section(self, encoded: str, label: str) -> bool:
        try:
            json_str = base64.b64decode(encoded).decode()
            data = json.loads(json_str)
            return isinstance(data, dict)
        except Exception as e:
            _logger.warning("_validate_base64_section 执行失败: %s", e)
            return False

    def _archive(self, fp: Path, reason: str, dry_run: bool, report: CleanReport):
        report.freed_size_mb += fp.stat().st_size / (1024 * 1024)
        report.archived_ids.append(fp.stem)

        if "corrupt" in reason:
            report.archived_corrupt += 1
        elif "old_format" in reason or "binary" in reason:
            report.archived_old_format += 1
        elif "empty" in reason:
            report.archived_empty += 1
        else:
            report.archived_corrupt += 1

        report.details.append({
            "file": fp.name,
            "status": "archived",
            "reason": reason,
            "size": fp.stat().st_size,
        })

        if not dry_run:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = self.archive_dir / f"{ts}_{reason}_{fp.name}"
            shutil.move(str(fp), str(dest))
            self._log(f"归档: {fp.name} → {dest.name} ({reason})")

    def get_context_for_reload(self) -> Dict[str, Any]:
        """获取重新加载记忆所需的方法引用"""
        return {
            "manager_class": FrequencyMemoryManager,
            "system_class": IntegratedConsciousnessSystem,
            "storage_path": str(self.memory_dir),
        }

    def _log(self, msg: str, level: str = "info"):
        if self.logger:
            getattr(self.logger, level, self.logger.info)(msg)


def clean_memories_on_startup(
    memory_dir: str = MEMORY_DIR,
    archive_dir: str = ARCHIVE_DIR,
    logger=None,
    dry_run: bool = False,
) -> CleanReport:
    """
    启动时一键清洗记忆文件
    供 initializers.py 或 main.py 直接调用
    """
    cleaner = MemoryCleaner(
        memory_dir=memory_dir,
        archive_dir=archive_dir,
        logger=logger,
    )
    return cleaner.clean(dry_run=dry_run)


__all__ = [
    "MemoryCleaner",
    "CleanReport",
    "clean_memories_on_startup",
    "VERSION",
    "MEMORY_DIR",
    "ARCHIVE_DIR",
]

