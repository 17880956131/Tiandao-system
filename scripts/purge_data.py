#!/usr/bin/env python3
"""数据提纯脚本 — 清理僵尸文件和空目录

策略: 移动不删除，全部进 data/_purged/ 安全网
"""

import os
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PURGED_DIR = PROJECT_ROOT / "data" / "_purged" / "data"
PURGED_DIR.mkdir(parents=True, exist_ok=True)

purge_log = []


import logging
_logger = logging.getLogger(__name__)
def safe_move(src: Path, dst_dir: Path, reason: str):
    if not src.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        dst = dst_dir / f"{src.stem}_{int(time.time())}{src.suffix}"
    try:
        shutil.move(str(src), str(dst))
        purge_log.append(f"[{reason}] {src.relative_to(PROJECT_ROOT)}")
        print(f"  [清理] {src.relative_to(PROJECT_ROOT)}")
    except Exception as e:
        print(f"  [失败] {src}: {e}")


def clean_empty_dirs():
    """清理空目录"""
    data = PROJECT_ROOT / "data"
    removed = 0
    for d in sorted(data.rglob("*"), reverse=True):
        if d.is_dir() and d != data:
            try:
                if not any(d.iterdir()):
                    d.rmdir()
                    removed += 1
            except OSError as e:
                _logger.debug("clean_empty_dirs 操作失败: %s", e)
    if removed:
        print(f"  删除空目录: {removed}个")


def clean_junk_npz():
    """清理 knowledge_integration/ 下的碎片 npz"""
    kd = PROJECT_ROOT / "data" / "knowledge_integration"
    if kd.exists():
        for f in kd.glob("*.npz"):
            safe_move(f, PURGED_DIR / "junk_npz", "碎片npz")


def clean_checkpoints():
    """archive/ 下的旧备份移到 data/_purged/"""
    archive = PROJECT_ROOT / "data" / "archive"
    if archive.exists():
        dst = PURGED_DIR / "archive_old"
        for f in archive.iterdir():
            safe_move(f, dst, "旧archive")


def clean_backups():
    """data/backup/ 是代码备份，移到 data/_purged/"""
    backup = PROJECT_ROOT / "data" / "backup"
    if backup.exists():
        dst = PURGED_DIR / "code_backup"
        for f in backup.iterdir():
            safe_move(f, dst, "代码备份")


if __name__ == "__main__":
    print("=" * 50)
    print("数据提纯 — 清理僵尸文件")
    print("=" * 50)

    clean_empty_dirs()
    clean_junk_npz()
    clean_checkpoints()
    clean_backups()

    # 统计
    total_files = len(list((PROJECT_ROOT / "data").rglob("*")))
    real_files = len([f for f in (PROJECT_ROOT / "data").rglob("*") if f.is_file()])

    print(f"\n清理完成: {len(purge_log)} 个文件/目录")
    print(f"data/ 剩余: {real_files} 文件 ({total_files} 条目)")

    manifest = PURGED_DIR / "_PURGE_MANIFEST.txt"
    with open(manifest, "w", encoding="utf-8") as f:
        f.write(f"数据清理 {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"清理数量: {len(purge_log)}\n\n")
        f.write("\n".join(purge_log))
    print(f"清理记录: {manifest}")
