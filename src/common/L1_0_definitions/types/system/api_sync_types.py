# -*- coding: utf-8 -*-
"""API 同步服务 — 类型定义（L1 定义层）

从 L5_2_services.api.servers.sync 下沉的纯数据类型，包含：
  - Device: 设备信息
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Device:
    device_id: str
    device_type: str
    device_name: str
    ws: Any = None
    paired: bool = False
    user_id: int = 0
    username: str = ""
    connected_at: float = 0.0
    last_seen: float = 0.0
