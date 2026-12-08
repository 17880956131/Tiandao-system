# -*- coding: utf-8 -*-
"""
OffenseLayer (攻击层) — 反病毒/主动攻击探测业务系统

与 WholeBrainSystem (全脑系统) 同级的 C4 独立业务系统（L6 业务层）。
负责AI病毒防御、认知异常检测、主动安全探测等能力。

[架构-品牌分离] 本目录是规范入口（arch_name: OffenseLayer）。
品牌层 systems.tianmao 仅作向后兼容再导出薄壳。
"""
from common.L3_0_base import BaseBusinessSystem

from systems.offense_layer.spear import TianmaoSpear
from systems.offense_layer.virus_defense import (
    CognitiveAnomaly,
    CognitiveAnomalyDetector,
    AIVirusDefenseOrchestrator,
)


class OffenseLayerSystem(BaseBusinessSystem):
    """攻击层系统 — 主动安全探测统一编排器"""

    def __init__(self, config=None):
        super().__init__(name="offense_layer_system", config=config)

    def _init_components(self) -> None:
        self.spear = TianmaoSpear()
        self.anomaly_detector = CognitiveAnomalyDetector()
        self.virus_defense = AIVirusDefenseOrchestrator()
        self.register_component("spear", self.spear)
        self.register_component("anomaly_detector", self.anomaly_detector)
        self.register_component("virus_defense", self.virus_defense)

    def _bind_components(self) -> None:
        pass

    def scan_for_threats(self, data, source="unknown"):
        """一站式威胁扫描"""
        anomalies = self.anomaly_detector.detect(data)
        spear_result = self.spear.analyze(data)
        return {
            "anomalies": anomalies,
            "spear": spear_result,
            "source": source,
        }


# 向后兼容别名（品牌名 → 中性名）
TianmaoSystem = OffenseLayerSystem


__all__ = [
    "TianmaoSpear",
    "CognitiveAnomaly",
    "CognitiveAnomalyDetector",
    "AIVirusDefenseOrchestrator",
    "OffenseLayerSystem",
    "TianmaoSystem",
]
