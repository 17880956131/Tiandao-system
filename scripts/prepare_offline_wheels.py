# -*- coding: utf-8 -*-
"""离线 wheel 仓库准备脚本 — 环境治理统一管理方案 §3.4

用法:
    python scripts/prepare_offline_wheels.py            # 全量下载 venv_lock 的 wheel
    python scripts/prepare_offline_wheels.py --install  # 下载后立即离线安装到新 venv

说明:
    - 一次性联网批量下载（符合 L12 流量控制：批量下载、本地缓存、不重复流量）
    - 产物: data/environment/wheels/ 目录下的 .whl 文件
    - 离线安装（目标机器无网络）:
        pip install --no-index --find-links data/environment/wheels -r requirements/venv_lock.txt
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
VENV_LOCK = PROJECT_ROOT / "requirements" / "venv_lock.txt"
WHEELS_DIR = PROJECT_ROOT / "data" / "environment" / "wheels"


def _python() -> str:
    """优先用项目 .venv 的 python，否则用当前解释器"""
    return str(VENV_PY) if VENV_PY.exists() else sys.executable


def main() -> int:
    ap = argparse.ArgumentParser(description="准备离线 wheel 仓库")
    ap.add_argument("--install", action="store_true", help="下载后立即离线安装到当前环境")
    args = ap.parse_args()

    if not VENV_LOCK.exists():
        print(f"❌ venv_lock.txt 不存在: {VENV_LOCK}")
        return 1

    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    py = _python()
    print(f"下载器: {py}")
    print(f"锁定清单: {VENV_LOCK}")
    print(f"wheel 仓库: {WHEELS_DIR}")

    cmd = [
        py, "-m", "pip", "download",
        "-r", str(VENV_LOCK),
        "-d", str(WHEELS_DIR),
        "--disable-pip-version-check",
        # torch==2.13.0+cpu 等 +local 变体不在默认 PyPI，需 pytorch 官方/镜像额外索引
        "--extra-index-url", "https://download.pytorch.org/whl/cpu",
        "--extra-index-url", "https://mirrors.aliyun.com/pytorch-wheels/cpu/",
    ]
    print(f"\n执行: {' '.join(cmd)}\n")
    rc = subprocess.call(cmd)
    if rc != 0:
        print("\n❌ 下载失败（可能是网络问题，或部分包无对应平台 wheel）")
        return rc

    wheels = sorted(WHEELS_DIR.glob("*.whl"))
    print(f"\n✅ 下载完成: {len(wheels)} 个 wheel")

    if args.install:
        install_cmd = [
            py, "-m", "pip", "install",
            "--no-index", "--find-links", str(WHEELS_DIR),
            "-r", str(VENV_LOCK),
            "--disable-pip-version-check",
        ]
        print(f"\n离线安装: {' '.join(install_cmd)}\n")
        return subprocess.call(install_cmd)

    print("\n离线安装命令（目标机无网络时）:")
    print(f"  {py} -m pip install --no-index --find-links {WHEELS_DIR} -r {VENV_LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
