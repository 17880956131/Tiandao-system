"""
TiandaoOS — 天道系统运行时 薄壳重导出

正本: common/L4_0_engines/cognitive/os/layer.py
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 99.2% 重复 L4 版本，改为重导出
"""
from common.L4_0_engines.cognitive.os.layer import (
    SystemReport,
    TiandaoOS,
    TiandaoAgent,
    demo_npc_memory,
    _get_data_dir,
    HAS_VIZ,
)

__all__ = [
    "SystemReport",
    "TiandaoOS",
    "TiandaoAgent",
    "demo_npc_memory",
    "HAS_VIZ",
]
