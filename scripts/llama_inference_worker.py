#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""[P608/P610] llama.cpp 语言推理 worker 薄壳（spawn 入口）。

- 由主进程用 ``sys.executable scripts/llama_inference_worker.py`` 拉起
  （不硬编码解释器路径，主进程闸门已保证 .venv python）。
- 把项目根 / src 挂上 sys.path（worker 不经 main.py early-gate），再委托
  ``common.L4_0_engines.inference.llama_worker.run_worker``。
- 角色门禁 ``TIANDAO_WORKER_ROLE=inference_llama`` 在 run_worker 内把关。
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from common.L4_0_engines.inference.llama_worker import run_worker  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_worker())
