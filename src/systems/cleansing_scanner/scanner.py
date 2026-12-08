# -*- coding: utf-8 -*-
"""
TianJieScanner — 天洁子系统核心模块 薄壳重导出

正本已下沉到 common/L4_0_engines/desktop/cleansing/scanner.py。
本文件保留兼容入口。

整改记录:
  - 2026-07-09: 100% 重复，改为重导出
  - 2026-08-05 [P1-B9 联动断点登记]: 全库无生产实例化（脑管道无 optimization
    阶段、系统级无启动点）——"小脑清洁/权重扫描"机制名存实亡。保留兼容
    入口，新功能禁止依赖；接入 sleep/feedback 阶段或删除属后续决策。
"""
from common.L4_0_engines.desktop.cleansing.scanner import (
    TianJieScanner,
    get_cleansing_scanner,
)

__all__ = [
    "TianJieScanner",
    "get_cleansing_scanner",
]
