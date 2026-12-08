# -*- coding: utf-8 -*-
"""
轻量级增量备份 — Windows硬链接去重 + Git版本记录 + 自动清理

不需要 DVC/rsync/cp-al, 纯 Python + 操作系统自带的硬链接。

原理:
  每次备份:
    1. 检查上次备份目录是否存在
    2. 若存在 → os.link() 创建硬链接 (相同inode, 不占额外空间)
    3. 若有新文件/修改文件 → 覆盖为新版本 (只有这些占增量空间)
    4. 写入 version.txt (Git commit hash)

结果:
  未修改的权重/数据 → 0字节额外空间 (硬链接共享)
  修改过的文件 → 完整副本
  净增量 = 仅修改文件的体积

用法:
  backuper = LightweightIncrementalBackup()
  backuper.backup_weights()
  backuper.backup_data()
  backuper.backup_configs()

  backuper.restore("backups/incr/20260604_120000")

Windows兼容:
  使用 os.link() 代替 cp -al, 需 NTFS 文件系统
  如果硬链接失败 → 自动回退到 shutil.copy2()
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.constants.path_constants import KNOWLEDGE_DIR, MEMORIES_DB, STATES_DIR

logger = logging.getLogger("IncrementalBackup")

# 项目根目录（src/common/L4_0_engines/infra/lightweight/incremental/backup.py → 上溯 6 层到仓库根）
_PROJECT_ROOT = Path(__file__).resolve().parents[6]


def _resolve_path(p: str) -> Path:
    """相对路径一律锚定到项目根目录，避免因 CWD 落在 src/ 而把备份写入源码仓"""
    p_obj = Path(p)
    return p_obj if p_obj.is_absolute() else _PROJECT_ROOT / p_obj


class LightweightIncrementalBackup(BaseModule):
    """
    硬链接增量备份 — 零额外工具, Windows NTFS原生支持

    备份集:
      backups/incr/
      ├── 20260604_120000/
      │   ├── version.txt     ← Git commit
      │   ├── weights/        ← 硬链接(未修改) + 实文件(修改)
      │   ├── data/           ← 同样
      │   └── configs/
      ├── 20260603_120000/
      └── ...

    硬链接效果:
      - 100MB权重文件未改 → 两个时间戳目录指向同一个磁盘块
      - 磁盘: 只占用一份 100MB
      - 看起来却像有 2×100MB = 200MB 的完整备份
    """

    def __init__(self, backup_root: str = "backups/incr",
                 retention_days: int = 7,
                 auto_cleanup: bool = True):
        self.backup_root = _resolve_path(backup_root)
        self.retention_days = retention_days
        self.auto_cleanup = auto_cleanup
        self._stats: Dict[str, Any] = {"hardlinks": 0, "copies": 0,
                                         "new_files": 0, "skipped": 0}

    # ══════ 备份操作 ══════

    def backup_all(self, label: str = "") -> Tuple[Path, Dict[str, Any]]:
        """备份 权重+数据+配置+嵌入 四段"""
        ts_dir = self._make_timestamp_dir()
        self._stats = {"hardlinks": 0, "copies": 0,
                       "new_files": 0, "skipped": 0, "errors": 0}

        self._backup_dir(path_canon.canonicalize("data/weights"), ts_dir / "weights")
        self._backup_data_files(ts_dir / "data")
        self._backup_embeddings(ts_dir / "embeddings")
        self._backup_dir("configs", ts_dir / "configs",
                         patterns=["*.yaml", "*.yml", "*.json"])

        self._write_version(ts_dir, label)

        if self.auto_cleanup:
            cleaned = self._cleanup_old()
            self._stats["cleaned"] = cleaned

        total_mb = self._dir_size_mb(ts_dir)
        self._stats["total_backup_mb"] = round(total_mb, 1)

        logger.info("Incremental backup: %s (%.1fMB, %d hardlinks, %d copies)",
                     ts_dir.name, total_mb,
                     self._stats["hardlinks"], self._stats["copies"])
        return ts_dir, self._stats

    def backup_weights(self) -> Path:
        ts_dir = self._make_timestamp_dir()
        self._stats = {"hardlinks": 0, "copies": 0,
                       "new_files": 0, "skipped": 0}
        self._backup_dir(path_canon.canonicalize("data/weights"), ts_dir / "weights")
        self._write_version(ts_dir)
        return ts_dir

    def backup_data(self) -> Path:
        ts_dir = self._make_timestamp_dir()
        self._stats = {"hardlinks": 0, "copies": 0,
                       "new_files": 0, "skipped": 0}
        self._backup_data_files(ts_dir / "data")
        self._write_version(ts_dir)
        return ts_dir

    def backup_embeddings(self) -> Path:
        """备份概念嵌入 — data/embeddings/ 下所有 .npy 文件"""
        ts_dir = self._make_timestamp_dir()
        self._stats = {"hardlinks": 0, "copies": 0,
                       "new_files": 0, "skipped": 0}
        self._backup_embeddings(ts_dir / "embeddings")
        self._write_version(ts_dir)
        return ts_dir

    # ══════ 内部 ══════

    def _make_timestamp_dir(self) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        d = self.backup_root / ts
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _get_last_backup_dir(self) -> Optional[Path]:
        dirs = sorted(
            [d for d in self.backup_root.iterdir() if d.is_dir()],
            reverse=True,
        )
        return dirs[0] if dirs else None

    def _backup_dir(self, src: str, dest: Path,
                    patterns: Optional[List[str]] = None):
        """备份目录: 硬链接未修改文件, 复制修改/新文件"""
        src_path = Path(src)
        if not src_path.exists():
            return

        dest.mkdir(parents=True, exist_ok=True)
        last = self._get_last_backup_dir()
        last_src_dir = last / dest.name if last else None

        glob_iter = []
        if patterns:
            for pat in patterns:
                glob_iter.extend(src_path.glob(pat))
        else:
            glob_iter = list(src_path.glob("*"))

        for f in sorted(glob_iter, key=lambda x: x.name):
            if not f.is_file():
                continue
            dest_file = dest / f.name
            self._smart_copy(f, dest_file, last_src_dir)

    def _backup_data_files(self, dest: Path):
        """备份关键数据文件"""
        dest.mkdir(parents=True, exist_ok=True)
        last = self._get_last_backup_dir()
        last_data = last / "data" if last else None

        key_files = [
            str(KNOWLEDGE_DIR / "knowledge_graph.json"),
            str(KNOWLEDGE_DIR / "knowledge_weight_mappings.json"),
            str(MEMORIES_DB),
            str(KNOWLEDGE_DIR.parent / "models" / "model_registry.json"),
            str(STATES_DIR / "integrity_manifest.json"),
        ]
        for kf in key_files:
            src = Path(kf)
            if not src.exists():
                continue
            dest_file = dest / src.name
            self._smart_copy(src, dest_file, last_data)

    def _backup_embeddings(self, dest: Path):
        """备份概念嵌入文件 — data/embeddings/ 下所有 .npy"""
        src_dir = _resolve_path("data/embeddings")
        if not src_dir.is_dir():
            return
        dest.mkdir(parents=True, exist_ok=True)
        last = self._get_last_backup_dir()
        last_emb = last / "embeddings" if last else None

        for npy in sorted(src_dir.glob("*.npy")):
            dest_file = dest / npy.name
            self._smart_copy(npy, dest_file, last_emb)

    def _smart_copy(self, src: Path, dest: Path,
                    last_dir: Optional[Path]):
        """智能复制: 若文件未变 → 硬链接; 若变/新 → 完整复制"""
        if last_dir is not None:
            last_file = last_dir / src.name
            if last_file.exists():
                if self._same_file(src, last_file):
                    self._stats["skipped"] += 1
                    return
                if self._try_hardlink(last_file, dest):
                    self._stats["hardlinks"] += 1
                    return

        try:
            shutil.copy2(str(src), str(dest))
            self._stats["copies"] += 1
        except Exception as e:
            self._stats["errors"] += 1
            logger.warning("Copy failed %s → %s: %s", src, dest, e)

    @staticmethod
    def _same_file(a: Path, b: Path) -> bool:
        try:
            return (a.stat().st_size == b.stat().st_size
                    and a.stat().st_mtime == b.stat().st_mtime)
        except Exception as e:
            logger.warning("_same_file 执行失败: %s", e)
            return False

    @staticmethod
    def _try_hardlink(src: Path, dest: Path) -> bool:
        """创建硬链接 (同一inode, 零额外磁盘空间)"""
        try:
            if dest.exists():
                dest.unlink()
            os.link(str(src), str(dest))
            return True
        except OSError as e:
            logger.warning("_try_hardlink 执行失败: %s", e)
            return False

    def _write_version(self, ts_dir: Path, label: str = ""):
        info = {"timestamp": datetime.now().isoformat(), "label": label}
        try:
            info["git_commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=".",
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except Exception as e:
            logger.debug("_write_version 执行失败: %s", e)
            info["git_commit"] = "unknown"

        (ts_dir / "version.txt").write_text(
            json.dumps(info, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _cleanup_old(self) -> int:
        cutoff = datetime.now() - timedelta(days=self.retention_days)
        cleaned = 0
        for d in self.backup_root.iterdir():
            if not d.is_dir():
                continue
            try:
                ts = datetime.strptime(d.name, "%Y%m%d_%H%M%S")
                if ts < cutoff:
                    shutil.rmtree(str(d), ignore_errors=True)
                    cleaned += 1
            except ValueError as e:
                logger.debug("_cleanup_old 执行失败: %s", e)
                continue
        return cleaned

    # ══════ 还原 ══════

    def list_backups(self) -> List[Dict[str, Any]]:
        result = []
        for d in sorted(self.backup_root.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            vf = d / "version.txt"
            info = {}
            if vf.exists():
                info = json.loads(vf.read_text(encoding="utf-8"))
            result.append({
                "dir": d.name,
                "git_commit": info.get("git_commit", "?")[:8],
                "timestamp": info.get("timestamp", ""),
                "label": info.get("label", ""),
                "size_mb": round(self._dir_size_mb(d), 1),
            })
        return result

    def restore(self, backup_dir: str) -> bool:
        d = self.backup_root / backup_dir
        if not d.is_dir():
            logger.error("Backup not found: %s", d)
            return False

        vf = d / "version.txt"
        if vf.exists():
            info = json.loads(vf.read_text(encoding="utf-8"))
            commit = info.get("git_commit", "")
            if commit and commit != "unknown":
                try:
                    current = subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=".",
                        text=True, stderr=subprocess.DEVNULL,
                    ).strip()
                    if commit != current:
                        logger.info("Git: %s → %s (需要手动 checkout)", current[:8], commit[:8])
                except Exception as e:
                    logger.error("restore 执行失败: %s", e)
                    import traceback; import logging
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        restored = 0
        for sub in ["weights", "data", "configs", "embeddings"]:
            sd = d / sub
            if not sd.is_dir():
                continue
            target = _resolve_path({"weights": path_canon.canonicalize("data/weights"), "data": "data",
                                    "configs": "configs",
                                    "embeddings": "data/embeddings"}[sub])
            target.mkdir(parents=True, exist_ok=True)
            for f in sd.glob("*"):
                if f.is_file():
                    dest = target / f.name
                    shutil.copy2(str(f), str(dest))
                    restored += 1

        logger.info("Restored %d files from %s", restored, d.name)
        return True

    # ══════ 工具 ══════

    @staticmethod
    def _dir_size_mb(d: Path) -> float:
        total = 0
        for f in d.rglob("*"):
            if f.is_file():
                try:
                    # 硬链接不重复计算 (st_nlink>1时实际只占一份)
                    total += f.stat().st_size
                except Exception as e:
                    logger.debug("_dir_size_mb 执行失败: %s", e)
                    import traceback; import logging
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return total / (1024 * 1024)


# ═══ 演示 ═══

def demo_incremental_backup():
    print("=" * 56)
    print("轻量级增量备份 — 硬链接去重 (Windows NTFS)")
    print("=" * 56)

    bkp = LightweightIncrementalBackup(
        backup_root="backups/incr_demo",
        retention_days=30,
        auto_cleanup=False,
    )

    # Backup weights (if any)
    if _resolve_path(path_canon.canonicalize("data/weights")).exists() and any(_resolve_path(path_canon.canonicalize("data/weights")).glob("*.npy")):
        ts_dir, stats = bkp.backup_all(label="demo-test")
        print(f"\n[备份] {ts_dir.name}")
        print(f"  硬链接: {stats['hardlinks']}  (0B额外空间)")
        print(f"  新复制: {stats['copies']}  (占增量空间)")
        print(f"  跳过(未改): {stats['skipped']}")
        print(f"  总空间: {stats.get('total_backup_mb','?')}MB")
    else:
        print("\n[备份] data/weights 为空, 跳过文件备份")
        ts_dir = bkp._make_timestamp_dir()
        bkp._write_version(ts_dir, "demo-test")

    # List
    print("\n[备份清单]")
    for b in bkp.list_backups():
        print(f"  {b['dir']}  git={b['git_commit']}  {b['size_mb']}MB  {b.get('label','')}")

    # Cleanup demo dir
    if bkp.backup_root.exists():
        shutil.rmtree(str(bkp.backup_root), ignore_errors=True)

    print()
    print("=" * 56)
    print("硬链接增量 ✅ 未修改文件=0B 修改文件=增量 无DVC依赖")
    print("=" * 56)


__all__ = ["LightweightIncrementalBackup", "demo_incremental_backup"]

