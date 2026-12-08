# -*- coding: utf-8 -*-
"""
天劫 (Tianjie) — 品牌层向后兼容薄壳

[架构-品牌分离] 本目录仅作向后兼容再导出；规范入口为中性目录:
    systems.cleansing_scanner (arch_name: CleansingScanner)

底层代码应使用中性名:
    from systems.cleansing_scanner import CleansingScannerSystem
"""
from systems.cleansing_scanner import *  # noqa: F401,F403
from systems.cleansing_scanner import __all__  # noqa: F401

from systems.cleansing_scanner import (  # noqa: F401
    TianJieScanner,
    SplitFile,
    TianJieReport,
    WeightFile,
    CleansingScannerSystem,
    TianJieSystem,
)
