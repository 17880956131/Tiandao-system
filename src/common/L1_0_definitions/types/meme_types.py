# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import uuid
import random
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from common.L1_0_definitions.types.evolution_types import MutationCategory


class MemeScope(str, Enum):
    LOCAL = "local"
    COGNITIVE = "cognitive"
    WORLD = "world"
    PERCEPTION = "perception"
    SYSTEM = "system"
    GLOBAL = "global"


@dataclass
class Meme:
    id: str
    name: str
    category: MutationCategory
    scope: MemeScope = MemeScope.COGNITIVE

    signals_match: List[str] = field(default_factory=list)
    strategy_steps: List[str] = field(default_factory=list)
    description: str = ""

    replication_fidelity: float = 0.95
    copy_generation: int = 0
    parent_meme_id: Optional[str] = None
    mutation_history: List[Dict] = field(default_factory=list)

    virulence: float = 0.5
    target_modules: List[str] = field(default_factory=list)
    propagation_count: int = 0
    successful_infections: int = 0

    niche: str = "general"
    competitive_rank: float = 0.5
    carrying_capacity: int = 5
    age_cycles: int = 0
    last_active_at: float = field(default_factory=time.time)

    epigenetic_marks: List[Dict] = field(default_factory=list)
    success_streak: int = 0
    total_attempts: int = 0
    best_score: float = 0.0

    is_solidified: bool = False
    solidified_at: float = 0.0
    publish_score: float = 0.0
    dormant_since: float = 0.0

    def replicate(self, mutation_rate: float = 0.0) -> 'Meme':
        child = Meme(
            id=f"meme_{uuid.uuid4().hex[:12]}",
            name=f"{self.name}_v{self.copy_generation + 1}",
            category=self.category,
            scope=self.scope,
            signals_match=list(self.signals_match),
            strategy_steps=list(self.strategy_steps),
            replication_fidelity=self.replication_fidelity,
            copy_generation=self.copy_generation + 1,
            parent_meme_id=self.id,
            niche=self.niche,
        )

        mut_prob = (1.0 - self.replication_fidelity) + mutation_rate

        if random.random() < mut_prob:
            self._apply_mutation(child, mutation_rate)

        return child

    def _apply_mutation(self, child: 'Meme', rate: float):
        mutations = []

        if child.signals_match and random.random() < rate * 0.5:
            if random.random() < 0.5:
                child.signals_match.append(f"derived_{uuid.uuid4().hex[:6]}")
            elif len(child.signals_match) > 1:
                child.signals_match.pop(random.randint(0, len(child.signals_match) - 1))
            mutations.append("signal_drift")

        if child.strategy_steps and random.random() < rate * 0.3:
            idx = random.randint(0, len(child.strategy_steps) - 1)
            child.strategy_steps[idx] += f" [adapted]"
            mutations.append("strategy_mutation")

        if random.random() < rate * 0.2:
            scopes = list(MemeScope)
            child.scope = scopes[random.randint(0, len(scopes) - 1)]
            mutations.append(f"scope_change→{child.scope.value}")

        if random.random() < rate * 0.15:
            cats = list(MutationCategory)
            child.category = cats[random.randint(0, len(cats) - 1)]
            mutations.append(f"category_shift→{child.category.value}")

        if random.random() < rate * 0.2:
            child.replication_fidelity = max(0.5, min(1.0,
                child.replication_fidelity + random.uniform(-0.1, 0.1)))
            mutations.append(f"fidelity_drift→{child.replication_fidelity:.2f}")

        if random.random() < rate * 0.2:
            child.virulence = max(0.1, min(1.0,
                child.virulence + random.uniform(-0.2, 0.2)))
            mutations.append(f"virulence_change→{child.virulence:.2f}")

        child.mutation_history = list(self.mutation_history) + [{
            "generation": child.copy_generation,
            "rate": round(rate, 3),
            "mutations": mutations,
            "time": time.time(),
        }]

    def is_dormant(self, ttl_ms: float = 3600000) -> bool:
        if self.dormant_since > 0:
            return (time.time() - self.dormant_since) * 1000 >= ttl_ms
        return False

    def age(self) -> float:
        return time.time() - self.last_active_at

    def infection_rate(self) -> float:
        base = self.virulence
        streak_bonus = min(0.3, self.success_streak * 0.05)
        return min(1.0, base + streak_bonus)
