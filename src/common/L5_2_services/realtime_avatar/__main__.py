# -*- coding: utf-8 -*-
"""L5 实时数字人服务启动入口。

用法（项目根目录，二选一；Python 导入根是 src，不是项目根）:
    # 方式一：直接运行本文件（无需额外环境变量，推荐）
    .\.venv\Scripts\python.exe src\common\L5_2_services\realtime_avatar\__main__.py
    # 方式二：模块方式，须先把 src 加入 PYTHONPATH，否则 -m 无法解析 common 包
    $env:PYTHONPATH = (Join-Path (Get-Location) "src")
    .\.venv\Scripts\python.exe -m common.L5_2_services.realtime_avatar

启动顺序（主线程 Qt）：
    装配窗口（不跑 demo）→ 口型服务 → thinker 预热 → 语音环 start → 窗口 show → exec_。
"""

from __future__ import annotations

import logging
import os
import sys


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *([".."] * 4)))


def main() -> int:
    root = _project_root()
    src_root = os.path.join(root, "src")
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
    )

    from common.L5_2_services.realtime_avatar.assembly import RealtimeAvatarRuntime

    runtime = RealtimeAvatarRuntime()
    runtime.build()
    try:
        runtime.start()
        return runtime.run()
    except KeyboardInterrupt:
        return 0
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    sys.exit(main())
