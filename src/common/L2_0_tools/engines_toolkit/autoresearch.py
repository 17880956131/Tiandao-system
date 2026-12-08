from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ResearchIntent(Enum):
    OPTIMIZE_PERFORMANCE = "optimize_performance"
    REDUCE_MEMORY = "reduce_memory"
    IMPROVE_STABILITY = "improve_stability"
    SPEED_UP = "speed_up"
    SCALE_UP = "scale_up"
    ARCHITECTURE_SEARCH = "architecture_search"
    HYPERPARAM_TUNING = "hyperparam_tuning"
    ABLATION = "ablation"
    GENERAL = "general"


@dataclass
class ParsedIntent:
    intent_type: ResearchIntent = ResearchIntent.GENERAL
    target_metric: str = "val_bpb"
    optimization_direction: str = "lower"
    mutation_preferences: Dict[str, float] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    keep_decision_threshold: float = 0.0
    max_mutations_per_exp: int = 3
    text_snippet: str = ""
    confidence: float = 0.5

    def to_dict(self) -> Dict:
        return {
            "intent": self.intent_type.value,
            "metric": self.target_metric,
            "direction": self.optimization_direction,
            "mutations": self.mutation_preferences,
            "constraints": self.constraints,
            "threshold": round(self.keep_decision_threshold, 3),
            "max_per_exp": self.max_mutations_per_exp,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class ProgramDoc:
    program_text: str = ""
    intents: List[ParsedIntent] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    parse_ms: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "program_length": len(self.program_text),
            "n_intents": len(self.intents),
            "intents": [i.to_dict() for i in self.intents],
            "parse_ms": round(self.parse_ms, 1),
        }


_INTENT_PATTERNS: Dict[ResearchIntent, List[str]] = {
    ResearchIntent.OPTIMIZE_PERFORMANCE: [
        r"(optimize|improve|lower|reduce).*(performance|loss|bpb|perplexity)",
        r"(better|best).*(performance|loss|accuracy)",
        r"minimize.*(loss|bpb|error)",
    ],
    ResearchIntent.REDUCE_MEMORY: [
        r"(reduce|lower|minimize).*(memory|ram|vram|footprint)",
        r"smaller.*(model|memory|footprint)",
        r"fit.*(in|on|within).*(memory|vram)",
    ],
    ResearchIntent.IMPROVE_STABILITY: [
        r"(improve|better|stable).*(training|stability)",
        r"(reduce|fix|prevent).*(nan|divergence|explosion|collapse)",
        r"stabil.*(train|gradient)",
    ],
    ResearchIntent.SPEED_UP: [
        r"(speed|faster|accelerate|quicker).*(up|train|throughput)",
        r"(reduce|lower).*(time|latency|overhead)",
        r"more.*(experiments|runs|iterations).*(per|in|within).*(hour|night|time)",
    ],
    ResearchIntent.SCALE_UP: [
        r"(scale|bigger|larger|deeper|wider).*(model|up)",
        r"increase.*(depth|dim|heads|capacity)",
        r"max.*(utilize|saturate|use).*(compute|gpu|resource)",
    ],
    ResearchIntent.ARCHITECTURE_SEARCH: [
        r"(search|explore|try|experiment).*(architect|model|design)",
        r"(different|various|alternative).*(architect|model|design)",
        r"(depth|dim|heads|layers).*(experiment|try|search|vary)",
    ],
    ResearchIntent.HYPERPARAM_TUNING: [
        r"(tune|tuning|calibrat).*(hyperparam|learning.rate|weight.decay)",
        r"(lr|learning.rate|beta|weight.decay|dropout).*(sweep|grid|range|try)",
        r"find.*(optimal|best).*(hyperparam|learning.rate)",
    ],
    ResearchIntent.ABLATION: [
        r"(ablat|remove|disable|turn.off)",
        r"(what if|without|no).*(component|module|feature)",
        r"strip.*(down|away)",
    ],
}


_METRIC_MAPPINGS: Dict[str, str] = {
    "bpb": "val_bpb",
    "perplexity": "val_perplexity",
    "loss": "val_loss",
    "accuracy": "val_accuracy",
    "throughput": "tokens_per_second",
    "memory": "peak_memory_mb",
    "time": "training_time_ms",
}


class AutoResearchProgramLexer(ToolBase):

    def __init__(self, default_metric: str = "val_bpb",
                   budget_minutes: float = 5.0):
        self.default_metric = default_metric
        self.budget_minutes = budget_minutes
        self._parse_history: List[ProgramDoc] = []
        self._total_parses = 0

    def parse_program(self, program_text: str) -> ProgramDoc:
        self._total_parses += 1
        t0 = time.time() * 1000

        intents: List[ParsedIntent] = []
        metadata: Dict[str, Any] = {
            "char_count": len(program_text),
            "line_count": len(program_text.split("\n")),
        }

        for intent_type, patterns in _INTENT_PATTERNS.items():
            for pattern in patterns:
                matches = re.findall(pattern, program_text, re.IGNORECASE)
                if matches:
                    intent = self._build_intent_from_matches(
                        intent_type, program_text, matches,
                    )
                    intents.append(intent)
                    metadata[f"intent_{intent_type.value}"] = True
                    break

        if not intents:
            intent = ParsedIntent(
                intent_type=ResearchIntent.GENERAL,
                target_metric=self.default_metric,
                optimization_direction="lower",
                mutation_preferences={
                    "hyperparam": 0.35, "architecture": 0.20,
                    "optimizer": 0.15, "data_pipeline": 0.10,
                    "loss_function": 0.10, "scheduler": 0.10,
                },
                confidence=0.3,
                text_snippet=program_text[:200],
            )
            intents.append(intent)

        budget_mentions = re.findall(
            r'(\d+)\s*(?:minute|min|分钟)', program_text, re.IGNORECASE,
        )
        if budget_mentions:
            self.budget_minutes = float(budget_mentions[0])
            metadata["budget_from_text"] = self.budget_minutes

        doc = ProgramDoc(
            program_text=program_text,
            intents=intents,
            metadata=metadata,
            parse_ms=time.time() * 1000 - t0,
        )

        self._parse_history.append(doc)
        return doc

    def _build_intent_from_matches(self, intent_type: ResearchIntent,
                                      program_text: str,
                                      matches: List[str]) -> ParsedIntent:
        snippet = str(matches[0]) if matches else program_text[:100]

        metric = self._extract_metric_from_text(program_text)
        direction = self._extract_direction_from_text(program_text, intent_type)

        mutations = self._derive_mutation_preferences(intent_type, program_text)
        constraints = self._extract_constraints(intent_type, program_text)
        threshold = self._derive_threshold(intent_type)
        max_muts = self._derive_max_mutations(program_text)

        return ParsedIntent(
            intent_type=intent_type,
            target_metric=metric,
            optimization_direction=direction,
            mutation_preferences=mutations,
            constraints=constraints,
            keep_decision_threshold=threshold,
            max_mutations_per_exp=max_muts,
            text_snippet=snippet,
            confidence=0.7 + 0.1 * len(matches),
        )

    def _extract_metric_from_text(self, text: str) -> str:
        text_lower = text.lower()
        for keyword, metric in _METRIC_MAPPINGS.items():
            if keyword in text_lower:
                return metric
        return self.default_metric

    def _extract_direction_from_text(self, text: str,
                                        intent_type: ResearchIntent) -> str:
        text_lower = text.lower()
        if any(kw in text_lower for kw in ["minimize", "lower", "reduce", "smaller"]):
            return "lower"
        if any(kw in text_lower for kw in ["maximize", "higher", "increase", "larger"]):
            return "higher"
        return "lower"

    def _derive_mutation_preferences(self, intent_type: ResearchIntent,
                                        program_text: str) -> Dict[str, float]:
        base = {
            "hyperparam": 0.20, "architecture": 0.20,
            "optimizer": 0.15, "data_pipeline": 0.15,
            "loss_function": 0.15, "scheduler": 0.15,
        }

        boosts: Dict[ResearchIntent, Dict[str, float]] = {
            ResearchIntent.OPTIMIZE_PERFORMANCE: {
                "hyperparam": 0.15, "optimizer": 0.10, "architecture": 0.10,
            },
            ResearchIntent.ARCHITECTURE_SEARCH: {
                "architecture": 0.30, "data_pipeline": 0.10,
            },
            ResearchIntent.HYPERPARAM_TUNING: {
                "hyperparam": 0.35, "optimizer": 0.10,
            },
            ResearchIntent.SPEED_UP: {
                "data_pipeline": 0.20, "optimizer": 0.10,
            },
            ResearchIntent.REDUCE_MEMORY: {
                "architecture": 0.25, "data_pipeline": 0.15,
            },
        }

        if intent_type in boosts:
            for k, v in boosts[intent_type].items():
                base[k] = min(0.9, base[k] + v)

        total = sum(base.values())
        return {k: round(v / total, 3) for k, v in base.items()}

    def _extract_constraints(self, intent_type: ResearchIntent,
                                program_text: str) -> Dict[str, Any]:
        constraints: Dict[str, Any] = {}

        depth_match = re.search(r'(?:depth|layers)[=< ]+(\d+)', program_text, re.IGNORECASE)
        if depth_match:
            constraints["depth"] = int(depth_match.group(1))

        dim_match = re.search(r'(?:dim|hidden_dim|model_dim)[=< ]+(\d+)', program_text, re.IGNORECASE)
        if dim_match:
            constraints["dim"] = int(dim_match.group(1))

        lr_match = re.search(r'lr\s*[=<]+\s*([\d.eE+-]+)', program_text, re.IGNORECASE)
        if lr_match:
            constraints["lr"] = float(lr_match.group(1))

        constraints["budget_minutes"] = self.budget_minutes
        return constraints

    def _derive_threshold(self, intent_type: ResearchIntent) -> float:
        thresholds: Dict[ResearchIntent, float] = {
            ResearchIntent.OPTIMIZE_PERFORMANCE: 0.0,
            ResearchIntent.REDUCE_MEMORY: 0.01,
            ResearchIntent.IMPROVE_STABILITY: 0.005,
            ResearchIntent.SPEED_UP: 0.02,
            ResearchIntent.ARCHITECTURE_SEARCH: 0.005,
            ResearchIntent.GENERAL: 0.01,
        }
        return thresholds.get(intent_type, 0.01)

    def _derive_max_mutations(self, program_text: str) -> int:
        aggro_match = re.search(
            r'(aggressive|aggressive|many|more|exploratory)',
            program_text, re.IGNORECASE,
        )
        cautious_match = re.search(
            r'(cautious|conservative|safe|careful|minimal)',
            program_text, re.IGNORECASE,
        )
        if aggro_match:
            return 5
        if cautious_match:
            return 1
        return 3

    def to_mutation_strategy(self, doc: ProgramDoc) -> Dict[str, Any]:
        if not doc.intents:
            return self._default_strategy()

        primary = doc.intents[0]

        return {
            "program_intent": primary.intent_type.value,
            "target_metric": primary.target_metric,
            "optimization_direction": primary.optimization_direction,
            "mutation_preferences": primary.mutation_preferences,
            "constraints": primary.constraints,
            "keep_threshold": primary.keep_decision_threshold,
            "max_per_experiment": primary.max_mutations_per_exp,
            "budget_minutes": self.budget_minutes,
            "n_intents_detected": len(doc.intents),
            "parsed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    def _default_strategy(self) -> Dict[str, Any]:
        return {
            "program_intent": "general",
            "target_metric": self.default_metric,
            "optimization_direction": "lower",
            "mutation_preferences": {
                "hyperparam": 0.35, "architecture": 0.20,
                "optimizer": 0.15, "data_pipeline": 0.10,
                "loss_function": 0.10, "scheduler": 0.10,
            },
            "keep_threshold": 0.01,
            "max_per_experiment": 3,
            "budget_minutes": self.budget_minutes,
            "n_intents_detected": 0,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_parses": self._total_parses,
            "history_size": len(self._parse_history),
            "default_metric": self.default_metric,
            "budget_minutes": self.budget_minutes,
        }


__all__ = [
    "AutoResearchProgramLexer",
    "ParsedIntent",
    "ProgramDoc",
    "ResearchIntent",
]
