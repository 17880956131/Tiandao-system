# -*- coding: utf-8 -*-
"""历史时代认知轴 — 类型定义"""

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass
class HistoricalEraConfig:
    year: int
    label: str = ""
    base_energy: float = 0.5
    freq_band: Tuple[float, float] = (0.2, 0.8)
    attention_decay: float = 0.9
    learning_rate: float = 0.001
    stdp_strength: float = 0.01
    concept_stability: float = 0.7
    knowledge_authority: str = "contemporary"
    reset_matrix: bool = False
    language_style: str = "neutral"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "year": self.year, "label": self.label,
            "base_energy": self.base_energy,
            "freq_band": list(self.freq_band),
            "attention_decay": self.attention_decay,
            "learning_rate": self.learning_rate,
            "stdp_strength": self.stdp_strength,
            "concept_stability": self.concept_stability,
            "knowledge_authority": self.knowledge_authority,
            "reset_matrix": self.reset_matrix,
            "language_style": self.language_style,
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "HistoricalEraConfig":
        fb = data.get("freq_band", (0.2, 0.8))
        if isinstance(fb, list):
            fb = (float(fb[0]), float(fb[1]))
        return HistoricalEraConfig(
            year=data.get("year", 2000),
            label=data.get("label", ""),
            base_energy=data.get("base_energy", 0.5),
            freq_band=fb,
            attention_decay=data.get("attention_decay", 0.9),
            learning_rate=data.get("learning_rate", 0.001),
            stdp_strength=data.get("stdp_strength", 0.01),
            concept_stability=data.get("concept_stability", 0.7),
            knowledge_authority=data.get("knowledge_authority", "contemporary"),
            reset_matrix=data.get("reset_matrix", False),
            language_style=data.get("language_style", "neutral"),
            metadata=data.get("metadata", {}),
        )


ERA_PRESETS: Dict[str, HistoricalEraConfig] = {
    "ancient_china_qin": HistoricalEraConfig(
        year=-200, label="秦朝 (前221-前207)",
        base_energy=0.3, freq_band=(0.1, 0.5),
        concept_stability=0.9, knowledge_authority="emperor_scholar",
        language_style="classical_chinese"),
    "ancient_china_tang": HistoricalEraConfig(
        year=750, label="唐朝 (618-907)",
        base_energy=0.5, freq_band=(0.15, 0.7),
        concept_stability=0.75, knowledge_authority="scholar_merchant",
        language_style="classical_chinese"),
    "medieval_europe": HistoricalEraConfig(
        year=1200, label="中世纪欧洲 (12世纪)",
        base_energy=0.35, freq_band=(0.1, 0.55),
        concept_stability=0.85, knowledge_authority="church_guild",
        language_style="medieval"),

    "renaissance": HistoricalEraConfig(
        year=1500, label="文艺复兴 (16世纪)",
        base_energy=0.55, freq_band=(0.2, 0.8),
        concept_stability=0.65, knowledge_authority="scholar_artist",
        language_style="renaissance"),

    "enlightenment_18c": HistoricalEraConfig(
        year=1750, label="启蒙时代 (18世纪)",
        base_energy=0.6, freq_band=(0.25, 0.85),
        concept_stability=0.6, knowledge_authority="philosopher_scientist",
        language_style="enlightenment"),

    "industrial_19c": HistoricalEraConfig(
        year=1850, label="工业革命 (19世纪)",
        base_energy=0.7, freq_band=(0.3, 0.9),
        concept_stability=0.55, knowledge_authority="engineer_merchant",
        language_style="industrial"),

    "modern_20c": HistoricalEraConfig(
        year=1950, label="现代 (20世纪中期)",
        base_energy=0.8, freq_band=(0.4, 1.0),
        concept_stability=0.4, knowledge_authority="scientist_public",
        language_style="modern"),

    "contemporary": HistoricalEraConfig(
        year=2024, label="当代 (21世纪)",
        base_energy=1.0, freq_band=(0.5, 1.0),
        concept_stability=0.3, knowledge_authority="networked",
        language_style="contemporary"),
}
