#!/usr/bin/env python3
"""日志提纯脚本 — 清理散落日志文件

1. 删除根目录散落日志 (test_v*.log 等)
2. 删除 data/logs/ 重复日志 (与 logs/ 重复)
3. 删除过期探索日志 (>30天)
4. 统一 logs/ 为唯一日志目录
"""

import os
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PURGED_DIR = PROJECT_ROOT / "data" / "_purged" / "logs"
PURGED_DIR.mkdir(parents=True, exist_ok=True)

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

NOW = time.time()
THIRTY_DAYS = 30 * 24 * 3600

purge_log = []


def safe_move(src: Path, dst_dir: Path, reason: str):
    """安全移动文件到 data/_purged/ （备份而非真删）"""
    if not src.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    # 避免覆盖：如果已有同名文件，加时间戳
    if dst.exists():
        dst = dst_dir / f"{src.stem}_{int(time.time())}{src.suffix}"
    shutil.move(str(src), str(dst))
    purge_log.append(f"[{reason}] {src.relative_to(PROJECT_ROOT)} → data/_purged/logs/{dst.name}")
    print(f"  [清理] {src.relative_to(PROJECT_ROOT)} ({reason})")


def clean_root_scattered():
    """清理项目根目录散落的 .log 文件"""
    scattered = list(PROJECT_ROOT.glob("*.log"))
    for f in scattered:
        safe_move(f, PURGED_DIR / "root_scattered", "根目录散落")


def clean_data_logs_dup():
    """清理 data/logs/ 下与 logs/ 重复的日志"""
    data_logs = PROJECT_ROOT / "data" / "logs"
    if data_logs.exists():
        for f in data_logs.rglob("*.log"):
            safe_move(f, PURGED_DIR / "data_logs_dup", "data/logs重复")


def clean_autonomous_old():
    """清理过期的自主探索日志"""
    for pattern in ["data/autonomous_explore", "data/autonomous_output", "data/auto_master"]:
        d = PROJECT_ROOT / pattern
        if not d.exists():
            continue
        for f in d.rglob("*.log"):
            mtime = os.path.getmtime(str(f))
            if (NOW - mtime) > THIRTY_DAYS:
                safe_move(f, PURGED_DIR / "autonomous_old", "过期探索日志")


def clean_data_root_logs():
    """清理 data/ 根目录的散落日志"""
    data_root = PROJECT_ROOT / "data"
    if data_root.exists():
        for f in data_root.glob("*.log"):
            safe_move(f, PURGED_DIR / "data_root", "data根目录散落")


if __name__ == "__main__":
    print("=" * 50)
    print("日志提纯 — 清理散落日志文件")
    print("=" * 50)

    clean_root_scattered()
    clean_data_logs_dup()
    clean_autonomous_old()
    clean_data_root_logs()

    # 统计
    remaining = list(PROJECT_ROOT.rglob("*.log"))
    remaining = [f for f in remaining if "third_party" not in str(f)
                 and "node_modules" not in str(f)
                 and ".trae" not in str(f)
                 and "_purged" not in str(f)
                 and "venv" not in str(f)]

    print(f"\n清理完成: {len(purge_log)} 个文件")
    print(f"剩余日志: {len(remaining)} 个")

    # 保存清理记录
    manifest = PURGED_DIR / "_PURGE_MANIFEST.txt"
    with open(manifest, "w", encoding="utf-8") as f:
        f.write(f"日志清理 {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"清理数量: {len(purge_log)}\n\n")
        f.write("\n".join(purge_log))
    print(f"清理记录: {manifest}")
