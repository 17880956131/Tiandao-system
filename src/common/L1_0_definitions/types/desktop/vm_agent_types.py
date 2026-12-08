# -*- coding: utf-8 -*-
"""桌面云 VM Agent — 类型定义（L1 定义层）

从 L4_0_engines.desktop.manus.cloud.vm.agent 下沉的纯数据类型，包含：
  - VMToolType: VM 工具类型枚举
  - VMState: VM 运行状态枚举
"""
from __future__ import annotations

from enum import Enum


class VMToolType(Enum):
    FILESYSTEM = "filesystem"
    TERMINAL = "terminal"
    CODE_EDITOR = "code_editor"
    BROWSER = "browser"
    JUPYTER = "jupyter"


class VMState(Enum):
    IDLE = "idle"
    BOOTING = "booting"
    RUNNING = "running"
    EXECUTING = "executing"
    SNAPSHOTTING = "snapshotting"
    ERROR = "error"
    TERMINATED = "terminated"
