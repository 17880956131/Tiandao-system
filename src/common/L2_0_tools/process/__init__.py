# -*- coding: utf-8 -*-
"""
src/common/L2_0_tools/process/ — 进程管理工具
================================================

通用进程管理工具，可被任何模块复用：
  - pid_lock: 进程互斥锁（防止重复启动）
"""
from common.L2_0_tools.process.pid_lock import (
    acquire_pid_lock,
    release_pid_lock,
    read_existing_pid,
    get_running_tiandao_processes,
    stop_tiandao_process,
)
