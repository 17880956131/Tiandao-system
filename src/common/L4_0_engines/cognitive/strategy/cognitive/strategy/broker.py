
from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

from common.L4_0_engines.evolution.game_theory.game.theory.integrator import GameTheoryIntegrator
inject_locals(globals(), "core.game_theory_integrator", "GameTheoryIntegrator")

logger = logging.getLogger(__name__)


@dataclass
class CognitivePlayer:
    module_id: str
    module_type: str
    cooperation_score: float
    contribution_count: int
    free_ride_count: int
    energy_budget: float
    strategy_profile: Dict[str, float]
    last_action: str
    cumulative_payoff: float

    def update_payoff(self, payoff_delta: float) -> None:
        self.cumulative_payoff = max(-100, self.cumulative_payoff + payoff_delta)

    def adjust_budget(self, delta: float) -> None:
        self.energy_budget = max(0.1, min(5.0, self.energy_budget + delta))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module_id": self.module_id,
            "module_type": self.module_type,
            "cooperation_score": self.cooperation_score,
            "contribution_count": self.contribution_count,
            "free_ride_count": self.free_ride_count,
            "energy_budget": self.energy_budget,
            "strategy_profile": self.strategy_profile,
            "cumulative_payoff": self.cumulative_payoff,
        }


class CognitiveStrategyBroker(BaseModule):
    def __init__(self, game_integrator: Optional[GameTheoryIntegrator] = None):
        self.gt = game_integrator or GameTheoryIntegrator()
        self.players: Dict[str, CognitivePlayer] = {}
        self._resource_allocations: Dict[str, float] = {}
        self._reputation_ledger: Dict[str, List[float]] = {}
        self._interaction_count = 0
        self._last_coordination: Dict[str, Any] = {}

    def register_player(self, module_id: str, module_type: str,
                         energy_budget: float = 1.0) -> CognitivePlayer:
        defaults = ["cooperate", "share", "contribute", "honest"]
        player = CognitivePlayer(
            module_id=module_id,
            module_type=module_type,
            cooperation_score=0.7,
            contribution_count=0,
            free_ride_count=0,
            energy_budget=energy_budget,
            strategy_profile={"cooperate": 0.7, "share": 0.7, "contribute": 0.6},
            last_action=defaults[hash(module_id) % len(defaults)],
            cumulative_payoff=0.0,
        )
        self.players[module_id] = player
        self._reputation_ledger.setdefault(module_id, [])
        logger.info("player registered: '%s' (%s) budget=%.1f",
                     module_id, module_type, energy_budget)
        return player

    def unregister_player(self, module_id: str) -> None:
        self.players.pop(module_id, None)
        self._reputation_ledger.pop(module_id, None)

    def compute_interaction_payoff(self,
                                    player_a: str,
                                    player_b: str,
                                    game_model: str = "prisoners_dilemma",
                                    cognitive_signal: Optional[Dict[str, float]] = None
                                    ) -> Dict[str, Any]:
        model = self.gt.get_game_model(game_model)
        if model is None:
            return {"error": f"model '{game_model}' not found"}

        pa = self.players.get(player_a)
        pb = self.players.get(player_b)
        if pa is None or pb is None:
            return {"error": "player not found"}

        signal = cognitive_signal or {"energy": 0.7, "entropy": 0.3, "attention": 0.5}

        energy_bonus = signal.get("energy", 0.7) * 0.2
        entropy_penalty = signal.get("entropy", 0.3) * 0.15

        sa = self._select_player_action(pa, model.strategies, signal)
        sb = self._select_player_action(pb, model.strategies, signal)

        key = (sa, sb)
        base_payoff = model.payoff_matrix.get(key, [0.0, 0.0])
        payoff_a = base_payoff[0] + energy_bonus - entropy_penalty
        payoff_b = base_payoff[1] + energy_bonus - entropy_penalty

        pa.update_payoff(payoff_a)
        pb.update_payoff(payoff_b)
        pa.last_action = sa
        pb.last_action = sb

        if sa in ("C", "cooperate", "share", "contribute", "stag"):
            pa.contribution_count += 1
            pa.cooperation_score = min(1.0, pa.cooperation_score + 0.02)
            pa.adjust_budget(0.05)
        else:
            pa.free_ride_count += 1
            pa.cooperation_score = max(0.1, pa.cooperation_score - 0.03)
            pa.adjust_budget(-0.03)

        self._interaction_count += 1
        self._reputation_ledger.setdefault(player_a, []).append(payoff_a)
        self._reputation_ledger.setdefault(player_b, []).append(payoff_b)

        return {
            "game": game_model,
            "player_a": {"id": player_a, "action": sa, "payoff": round(payoff_a, 4)},
            "player_b": {"id": player_b, "action": sb, "payoff": round(payoff_b, 4)},
            "cognitive_signal": signal,
        }

    def _select_player_action(self, player: CognitivePlayer,
                               strategies: List[str],
                               signal: Dict[str, float]) -> str:
        if len(strategies) <= 2:
            energy = signal.get("energy", 0.7)
            if energy > 0.8 and player.cooperation_score > 0.5:
                coop_like = [s for s in strategies if s in ("C", "cooperate",
                              "share", "stag", "honest", "contribute")]
                if coop_like:
                    return coop_like[0]
                return strategies[0]
            return strategies[-1] if len(strategies) > 1 else strategies[0]

        best = player.strategy_profile.get("cooperate", 0.5)
        if best > 0.5:
            return strategies[0]
        return strategies[-1]

    def allocate_resources_by_auction(self,
                                       resources: Dict[str, float],
                                       cognitive_signal: Optional[Dict] = None
                                       ) -> Dict[str, Any]:
        signal = cognitive_signal or {"energy": 0.7, "attention": 0.5}
        bids: Dict[str, float] = {}
        resource_list = list(resources.items())
        for module_id, player in self.players.items():
            urgency = signal.get("energy", 0.7) * player.energy_budget
            desperation = max(0, 1 - player.cumulative_payoff / 20)
            bids[module_id] = round(urgency + desperation * 0.5, 4)

        result = self.gt.run_auction(bids, resource_capacity=len(resource_list))
        self._last_coordination = {
            "type": "auction",
            "result": result,
            "signal": signal,
            "timestamp": time.time(),
        }
        return result

    def signal_confidence_broker(self,
                                   sender_id: str,
                                   confidence: float,
                                   stake: float = 0.1) -> Dict[str, Any]:
        trusted = self.gt.apply_signaling_trust(confidence, stake)
        sender = self.players.get(sender_id)
        if sender:
            if trusted:
                sender.adjust_budget(0.1)
                sender.contribution_count += 1
            else:
                sender.adjust_budget(-0.2)
                sender.free_ride_count += 1
        return {
            "sender": sender_id,
            "confidence": confidence,
            "trusted": trusted,
            "new_budget": sender.energy_budget if sender else None,
        }

    def run_module_coordination_cycle(self,
                                       cognitive_signal: Dict[str, float]
                                       ) -> Dict[str, Any]:
        signal = cognitive_signal
        energy = signal.get("energy", 0.7)
        entropy = signal.get("entropy", 0.3)
        signal.get("attention", 0.5)

        player_ids = list(self.players.keys())
        if len(player_ids) < 2:
            return {"error": "need at least 2 registered players"}

        # 1. Stag Hunt — 多模块合作协调
        stag_result = self.gt.run_stag_hunt_coordination(
            player1_stag_prob=energy,
            player2_stag_prob=1.0 - entropy,
            trials=10)

        # 2. Resource allocation via Stackelberg
        stackelberg_result = self.gt.allocate_resources_stackelberg(
            leader_quota=0.5 + energy * 0.2,
            modules=player_ids)

        # 3. Pairwise interactions for all player pairs
        interactions = []
        pair_count = 0
        for i, p1_id in enumerate(player_ids):
            for p2_id in player_ids[i + 1:]:
                game_type = "prisoners_dilemma" if entropy < 0.5 else "stag_hunt"
                ix = self.compute_interaction_payoff(
                    p1_id, p2_id, game_model=game_type,
                    cognitive_signal=signal)
                interactions.append(ix)
                pair_count += 1
                if pair_count >= 3:
                    break
            if pair_count >= 3:
                break

        # 4. Public goods check — reward/punish free riders
        total_contribute = sum(p.contribution_count for p in self.players.values())
        total_free = sum(p.free_ride_count for p in self.players.values())
        for pid, p in self.players.items():
            if p.free_ride_count > p.contribution_count * 2 and total_contribute > 0:
                p.adjust_budget(-0.3)
                p.strategy_profile["contribute"] = max(0.1,
                    p.strategy_profile.get("contribute", 0.5) - 0.1)

        # 5. Evolutionary game: update strategy distributions
        evo_result = self.gt.run_evolutionary_game(
            population_size=len(self.players) * 20,
            generations=5,
            initial_mix={
                "cooperator": sum(1 for p in self.players.values()
                                   if p.cooperation_score > 0.5),
                "defector": sum(1 for p in self.players.values()
                                 if p.cooperation_score <= 0.3),
                "tit_for_tat": sum(1 for p in self.players.values()
                                    if 0.3 < p.cooperation_score <= 0.5),
            })

        coord_summary = {
            "stag_hunt": stag_result,
            "stackelberg": stackelberg_result,
            "interactions": interactions,
            "evolutionary_game": evo_result,
            "cognitive_signal": signal,
            "player_count": len(self.players),
            "total_contributions": total_contribute,
            "total_free_rides": total_free,
        }
        self._last_coordination = coord_summary
        return coord_summary

    def get_agent_reputation(self, module_id: str) -> Dict[str, Any]:
        player = self.players.get(module_id)
        if player is None:
            return {"error": "unknown module"}
        ledger = self._reputation_ledger.get(module_id, [])
        return {
            "module_id": module_id,
            "cooperation_score": player.cooperation_score,
            "cumulative_payoff": player.cumulative_payoff,
            "energy_budget": player.energy_budget,
            "contribution_ratio": (
                player.contribution_count /
                max(player.contribution_count + player.free_ride_count, 1)),
            "recent_payoffs": ledger[-5:],
            "last_action": player.last_action,
        }

    def get_coordination_summary(self) -> Dict[str, Any]:
        if not self.players:
            return {"status": "no_players"}

        budgets = [p.energy_budget for p in self.players.values()]
        scores = [p.cooperation_score for p in self.players.values()]
        payoffs = [p.cumulative_payoff for p in self.players.values()]

        top = max(self.players.items(),
                   key=lambda x: x[1].energy_budget + x[1].cooperation_score)
        bottom = min(self.players.items(),
                      key=lambda x: x[1].energy_budget + x[1].cooperation_score)

        return {
            "player_count": len(self.players),
            "interaction_count": self._interaction_count,
            "avg_energy_budget": round(np.mean(budgets), 4),
            "avg_cooperation": round(np.mean(scores), 4),
            "avg_cumulative_payoff": round(np.mean(payoffs), 4),
            "top_performer": top[0],
            "bottom_performer": bottom[0],
            "agents": {pid: p.to_dict() for pid, p in self.players.items()},
            "last_coordination": self._last_coordination,
            "game_theory_summary": self.gt.get_summary(),
        }

    def compute_contribution_bonus(self, module_id: str,
                                    base_fitness: float) -> float:
        player = self.players.get(module_id)
        if player is None:
            return base_fitness

        bonus = player.cooperation_score * 0.1
        penalty = (player.free_ride_count /
                   max(player.contribution_count + player.free_ride_count, 1)) * 0.1

        budget_factor = (player.energy_budget - 1.0) * 0.05
        return base_fitness + bonus - penalty + budget_factor

    def compute_nash_attention_weights(self,
                                        module_ids: List[str],
                                        payoff_values: Dict[str, float]
                                        ) -> Dict[str, float]:
        if len(module_ids) < 2 or not payoff_values:
            return {m: 1.0 / len(module_ids) for m in module_ids}

        total = sum(payoff_values.values())
        if total <= 0:
            return {m: 1.0 / len(module_ids) for m in module_ids}

        weights = {m: payoff_values.get(m, 0) / total for m in module_ids}
        return weights

    def encode_strategy_to_dna(self) -> Dict[str, Any]:
        rules = {}
        for pid, p in self.players.items():
            rules[f"{pid}_cooperation"] = p.cooperation_score
            rules[f"{pid}_share"] = p.strategy_profile.get("share", 0.5)
            rules[f"{pid}_contribute"] = p.strategy_profile.get("contribute", 0.5)
            rules[f"{pid}_budget"] = p.energy_budget

        return {
            "type": "dna",
            "architecture_type": "game_strategy",
            "generation_rules": rules,
            "id": f"gs_{hash(str(rules)) & 0xFFFFFFFF:08x}",
            "metadata": {"source": "cognitive_strategy_broker"},
        }

    def decode_strategy_from_dna(self, dna: Dict[str, Any]) -> Dict[str, Any]:
        rules = dna.get("generation_rules", {})
        applied = {}
        for pid, p in self.players.items():
            prefix = f"{pid}_"
            if f"{prefix}cooperation" in rules:
                p.cooperation_score = rules[f"{prefix}cooperation"]
            if f"{prefix}share" in rules:
                p.strategy_profile["share"] = rules[f"{prefix}share"]
            if f"{prefix}contribute" in rules:
                p.strategy_profile["contribute"] = rules[f"{prefix}contribute"]
            if f"{prefix}budget" in rules:
                p.energy_budget = rules[f"{prefix}budget"]
            applied[pid] = p.to_dict()
        return {"applied": applied, "source_rules": rules}
