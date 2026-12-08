# -*- coding: utf-8 -*-
"""
CleansingScanner (清洗扫描) — 清洗/扫描 业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责权重清洗、文件扫描、数据净化等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: CleansingScanner）。
品牌层 systems.tianjie 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.cleansing_scanner.scanner import TianJieScanner
from systems.cleansing_scanner.scan_data import SplitFile, TianJieReport, WeightFile


class CleansingScannerSystem(BaseBusinessSystem):
    """清洗扫描系统 — 清洗扫描统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="cleansing_system", config=config)

    def _init_components(self) -> None:
        self.scanner = TianJieScanner()
        self.register_component("scanner", self.scanner)

    def _bind_components(self) -> None:
        pass

    def scan_and_clean(self, dry_run: bool = True) -> TianJieReport:
        """一站式扫描清洗入口（真实签名，与 TianJieScanner.scan_and_clean 对齐）

        [2026-08-23 7.6-B] 死代码修复：此前签名 target_path/scan_type 调用了
        scanner.scan()/clean() 两个不存在的方法（name-only defunct）。真实扫描器
        只暴露 scan_and_clean(dry_run)，此处直接委托，报告字段与 chain.py 清洗环
        的 run_cleansing_scan() 保持一致。
        """
        return self.scanner.scan_and_clean(dry_run=dry_run)


# 向后兼容别名（品牌名 → 中性名）
TianJieSystem = CleansingScannerSystem


__all__ = [
    "TianJieScanner",
    "SplitFile",
    "TianJieReport",
    "WeightFile",
    "CleansingScannerSystem",
    "TianJieSystem",
]
