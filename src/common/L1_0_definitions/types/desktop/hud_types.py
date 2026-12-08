# -*- coding: utf-8 -*-
"""天道 HUD — 类型定义（L1 定义层）

从 L4_0_engines.desktop.system_hud 下沉的纯数据类型，包含：
  - HudLine: HUD 行
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HudLine:
    text: str = ""
    color: str = ""
