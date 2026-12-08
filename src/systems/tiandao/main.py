# -*- coding: utf-8 -*-
"""
天道系统 — 主入口 (委托到统一入口 scripts/start.py)

用法:
  python -m tiandao.main                → 全链启动 (等同于 start)
  python -m tiandao.main test           → 集成测试
  python -m tiandao.main full           → 全链: test → diagnose → start
  python -m tiandao.main train --steps 50 → 训练
  python -m tiandao.main diagnose       → 诊断
  python -m tiandao.main --help         → 帮助

所有功能已统一到 scripts/start.py:
  python scripts/start.py [command]
"""
from __future__ import annotations

import sys
import subprocess
from pathlib import Path
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT


START_PY = PROJECT_ROOT / "scripts" / "start.py"


def main():
    if not START_PY.exists():
        print(f"错误: 统一入口丢失: {START_PY}", file=sys.stderr)
        return 1

    args = sys.argv[1:]