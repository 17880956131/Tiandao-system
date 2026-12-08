from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.evolution.game_theory.game.theory._types import GameModel

logger = logging.getLogger(__name__)


class GameTheoryIntegrator(BaseModule):
    CATEGORIES = {
        "conflict_coordination": "基础冲突与协调",
        "dynamic_evolutionary": "动态与演化博弈",
        "resource_allocation": "产业组织与资源分配",
        "information_asymmetry": "信息不对称与激励",
        "sequential_other": "序贯与其他模型",
    }

    def __init__(self):
        self.models: Dict[str, GameModel] = {}
        self._init_all_models()
        self._game_history: List[Dict[str, Any]] = []
        self._equilibrium_cache: Dict[str, List[Tuple]] = {}

    def _init_all_models(self) -> None:
        self._register_prisoners_dilemma()
        self._register_nash_equilibrium()
        self._register_chicken_hawk_dove()
        self._register_stag_hunt()
        self._register_repeated_game()
        self._register_evolutionary_game()
        self._register_stackelberg()
        self._register_cournot()
        self._register_bertrand()
        self._register_auction_game()
        self._register_bargaining()
        self._register_signaling_game()
        self._register_principal_agent()
        self._register_public_goods()
        self._register_zero_sum()
        self._register_centipede_game()
        self._register_architecture_specific()

    def _register_prisoners_dilemma(self) -> None:
        payoff = {
            ("C", "C"): [3.0, 3.0],
            ("C", "D"): [0.0, 5.0],
            ("D", "C"): [5.0, 0.0],
            ("D", "D"): [1.0, 1.0],
        }
        self.models["prisoners_dilemma"] = GameModel(
            name="prisoners_dilemma", category="conflict_coordination",
            players=2, strategies=["C", "D"],
            payoff_matrix=payoff, nash_equilibria=[("D", "D")],
            description="两子模块独立决策合作/背叛, 适用: 视觉感知与语言理解共享信息 vs 独占资源")

    def _register_nash_equilibrium(self) -> None:
        payoff = {
            ("A", "X"): [4.0, 2.0], ("A", "Y"): [1.0, 3.0],
            ("B", "X"): [2.0, 1.0], ("B", "Y"): [3.0, 4.0],
        }
        self.models["nash_equilibrium"] = GameModel(
            name="nash_equilibrium", category="conflict_coordination",
            players=2, strategies=["A", "B"],
            payoff_matrix=payoff, nash_equilibria=[("A", "Y"), ("B", "X")],
            description="注意力权重分布应构成纳什均衡, 任一子模块单方面改变策略不会增益")

    def _register_chicken_hawk_dove(self) -> None:
        payoff = {
            ("hawk", "hawk"): [-5.0, -5.0],
            ("hawk", "dove"): [8.0, -2.0],
            ("dove", "hawk"): [-2.0, 8.0],
            ("dove", "dove"): [2.0, 2.0],
        }
        self.models["chicken_game"] = GameModel(
            name="chicken_game", category="conflict_coordination",
            players=2, strategies=["hawk", "dove"],
            payoff_matrix=payoff, nash_equilibria=[("hawk", "dove"), ("dove", "hawk")],
            description="短期记忆与长期记忆竞争写入带宽, 避免死锁引入随机化仲裁")

        self.models["hawk_dove"] = self.models["chicken_game"]

    def _register_stag_hunt(self) -> None:
        payoff = {
            ("stag", "stag"): [10.0, 10.0],
            ("stag", "hare"): [0.0, 3.0],
            ("hare", "stag"): [3.0, 0.0],
            ("hare", "hare"): [3.0, 3.0],
        }
        self.models["stag_hunt"] = GameModel(
            name="stag_hunt", category="conflict_coordination",
            players=2, strategies=["stag", "hare"],
            payoff_matrix=payoff, nash_equilibria=[("stag", "stag"), ("hare", "hare")],
            description="感知+世界模型+自我模型合作获高精度预测(鹿), 单干只获低价值(兔)")

    def _register_repeated_game(self) -> None:
        self.models["repeated_game"] = GameModel(
            name="repeated_game", category="dynamic_evolutionary",
            players=2, strategies=["cooperate", "defect"],
            payoff_matrix={
                ("cooperate", "cooperate"): [3.0, 3.0],
                ("cooperate", "defect"): [0.0, 5.0],
                ("defect", "cooperate"): [5.0, 0.0],
                ("defect", "defect"): [1.0, 1.0],
            }, nash_equilibria=[],
            description="模块持续共存, discount因子δ使未来合作收益折算, 稳定长期合作")

    def _register_evolutionary_game(self) -> None:
        self.models["evolutionary_game"] = GameModel(
            name="evolutionary_game", category="dynamic_evolutionary",
            players=0, strategies=["cooperator", "defector", "tit_for_tat"],
            payoff_matrix={
                ("cooperator", "cooperator"): [3.0, 3.0],
                ("cooperator", "defector"): [0.0, 5.0],
                ("cooperator", "tit_for_tat"): [3.0, 3.0],
                ("defector", "cooperator"): [5.0, 0.0],
                ("defector", "defector"): [1.0, 1.0],
                ("defector", "tit_for_tat"): [1.0, 1.0],
                ("tit_for_tat", "cooperator"): [3.0, 3.0],
                ("tit_for_tat", "defector"): [1.0, 1.0],
                ("tit_for_tat", "tit_for_tat"): [3.0, 3.0],
            }, nash_equilibria=[],
            description="策略基因通过复制动态传播, 与繁衍欲望管理器+遗传算法天然契合")

    def _register_stackelberg(self) -> None:
        self.models["stackelberg"] = GameModel(
            name="stackelberg", category="resource_allocation",
            players=2, strategies=["high", "medium", "low"],
            payoff_matrix={},
            nash_equilibria=[],
            description="元认知控制器先定全局资源配额, 各子模块根据配额优化自身, 避免震荡")

    def _register_cournot(self) -> None:
        self.models["cournot"] = GameModel(
            name="cournot", category="resource_allocation",
            players=2, strategies=["high", "medium", "low"],
            payoff_matrix={},
            nash_equilibria=[],
            description="多子模块竞争GPU算力建模为产量博弈, 各模块决定占用算力比例")

    def _register_bertrand(self) -> None:
        self.models["bertrand"] = GameModel(
            name="bertrand", category="resource_allocation",
            players=2, strategies=["low_price", "mid_price", "high_price"],
            payoff_matrix={},
            nash_equilibria=[],
            description="子模块用能量出价竞标资源, 认知矩阵根据竞标结果调整分配")

    def _register_auction_game(self) -> None:
        self.models["auction_game"] = GameModel(
            name="auction_game", category="resource_allocation",
            players=0, strategies=["bid_high", "bid_medium", "bid_low"],
            payoff_matrix={},
            nash_equilibria=[],
            description="稀缺资源(短期记忆槽位)通过密封投标拍卖, 紧迫度作为出价")

    def _register_bargaining(self) -> None:
        self.models["bargaining"] = GameModel(
            name="bargaining", category="resource_allocation",
            players=2, strategies=["proposal_A", "proposal_B"],
            payoff_matrix={},
            nash_equilibria=[],
            description="快速响应与精确规划就响应时间与精度讨价还价, Rubinstein交替提议")

    def _register_signaling_game(self) -> None:
        payoff = {
            ("honest", "trust"): [4.0, 3.0],
            ("honest", "distrust"): [1.0, 0.0],
            ("bluff", "trust"): [5.0, -2.0],
            ("bluff", "distrust"): [-1.0, 0.0],
        }
        self.models["signaling_game"] = GameModel(
            name="signaling_game", category="information_asymmetry",
            players=2, strategies=["honest", "bluff"],
            payoff_matrix=payoff, nash_equilibria=[("honest", "trust")],
            description="子模块发送置信度信号, 接收方调整注意力, 信号成本保证诚实性")

    def _register_principal_agent(self) -> None:
        self.models["principal_agent"] = GameModel(
            name="principal_agent", category="information_asymmetry",
            players=2, strategies=["incentive_high", "incentive_low"],
            payoff_matrix={},
            nash_equilibria=[],
            description="元认知控制器设计激励相容奖励, 各模块自利也选择有利于整体的行动")

    def _register_public_goods(self) -> None:
        self.models["public_goods"] = GameModel(
            name="public_goods", category="information_asymmetry",
            players=0, strategies=["contribute", "free_ride"],
            payoff_matrix={
                ("contribute", "contribute"): [4.0, 4.0],
                ("contribute", "free_ride"): [1.0, 6.0],
                ("free_ride", "contribute"): [6.0, 1.0],
                ("free_ride", "free_ride"): [0.0, 0.0],
            },
            nash_equilibria=[("free_ride", "free_ride")],
            description="所有模块共享知识库, 需选择性激励(贡献者获额外算力)防公地悲剧")

    def _register_zero_sum(self) -> None:
        payoff = {
            ("attack", "defend"): [1.0, -1.0],
            ("attack", "attack"): [0.0, 0.0],
            ("defend", "defend"): [0.0, 0.0],
            ("defend", "attack"): [-1.0, 1.0],
        }
        self.models["zero_sum"] = GameModel(
            name="zero_sum", category="sequential_other",
            players=2, strategies=["attack", "defend"],
            payoff_matrix=payoff, nash_equilibria=[("attack", "defend")],
            description="对抗性假设验证可建模为零和博弈")

        self.models["non_zero_sum"] = GameModel(
            name="non_zero_sum", category="sequential_other",
            players=2, strategies=["cooperate", "compete"],
            payoff_matrix={
                ("cooperate", "cooperate"): [5.0, 5.0],
                ("cooperate", "compete"): [2.0, 3.0],
                ("compete", "cooperate"): [3.0, 2.0],
                ("compete", "compete"): [1.0, 1.0],
            },
            nash_equilibria=[("cooperate", "cooperate")],
            description="认知矩阵整体为非零和, 模块合作共赢")

    def _register_centipede_game(self) -> None:
        self.models["centipede_game"] = GameModel(
            name="centipede_game", category="sequential_other",
            players=2, strategies=["continue", "stop"],
            payoff_matrix={},
            nash_equilibria=[],
            description="深度思考多步推理建模为多阶段序贯博弈, 逆向归纳求最优路径")

    def _register_architecture_specific(self) -> None:
        self.models["resource_rivalry"] = GameModel(
            name="resource_rivalry", category="conflict_coordination",
            players=3, strategies=["acquire", "share", "idle"],
            payoff_matrix={
                ("acquire", "share", "idle"): [4.0, 3.0, 1.0],
                ("share", "acquire", "idle"): [3.0, 4.0, 1.0],
                ("share", "share", "share"): [3.5, 3.5, 3.5],
                ("acquire", "acquire", "idle"): [-1.0, -1.0, 2.0],
            },
            nash_equilibria=[("share", "share", "share")],
            description="三模块(world_model+self_model+memory)资源竞争, share/acquire/idle")

        self.models["attention_auction"] = GameModel(
            name="attention_auction", category="resource_allocation",
            players=0, strategies=["bid_energy", "bid_confidence", "bid_recency"],
            payoff_matrix={},
            nash_equilibria=[],
            description="多个感官输入竞争注意力焦点, 用模块能源出价")

    def get_game_model(self, name: str) -> Optional[GameModel]:
        return self.models.get(name)

    def get_models_by_category(self, category: str) -> List[GameModel]:
        return [m for m in self.models.values() if m.category == category]

    def solve_nash_equilibrium(self, model_name: str,
                                custom_payoffs: Optional[Dict] = None,
                                max_iterations: int = 50) -> Dict[str, Any]:
        model = self.models.get(model_name)
        if model is None:
            return {"error": f"model '{model_name}' not found"}

        cached = self._equilibrium_cache.get(model_name)
        if cached and not custom_payoffs:
            return {"model": model_name, "equilibria": cached}

        payoff = custom_payoffs or model.payoff_matrix
        if not payoff:
            return self._solve_continuous(model_name, max_iterations)

        equilibria = self._find_pure_nash(model, payoff)
        if not equilibria:
            equilibria = self._find_mixed_nash(model, payoff, max_iterations)

        self._equilibrium_cache[model_name] = equilibria
        return {
            "model": model_name,
            "equilibria": equilibria,
            "pure_nash_count": len([e for e in equilibria if all(
                isinstance(s, str) for s in e)]),
        }

    def _find_pure_nash(self, model: GameModel,
                         payoff: Dict[Tuple, List[float]]) -> List[Tuple]:
        strat_space = model.strategies
        if model.players != 2:
            return []
        results = []
        for s1 in strat_space:
            for s2 in strat_space:
                is_nash = True
                for alt1 in strat_space:
                    if payoff.get((alt1, s2), [0, 0])[0] > payoff.get((s1, s2), [0, 0])[0]:
                        is_nash = False
                        break
                if is_nash:
                    for alt2 in strat_space:
                        if payoff.get((s1, alt2), [0, 0])[1] > payoff.get((s1, s2), [0, 0])[1]:
                            is_nash = False
                            break
                if is_nash:
                    results.append((s1, s2))
        return results

    def _find_mixed_nash(self, model: GameModel,
                          payoff: Dict[Tuple, List[float]],
                          iterations: int) -> List[Tuple]:
        p1_mix = {s: 1.0 / len(model.strategies) for s in model.strategies}
        p2_mix = dict(p1_mix)
        lr = 0.1
        for _ in range(iterations):
            p1_new = dict(p1_mix)
            p2_new = dict(p2_mix)
            for s1 in model.strategies:
                exp_pay = sum(p2_mix[s2] * payoff.get((s1, s2), [0, 0])[0]
                             for s2 in model.strategies)
                p1_new[s1] += lr * (exp_pay - sum(
                    p1_mix[s] * sum(p2_mix[s2] * payoff.get((s, s2), [0, 0])[0]
                                    for s2 in model.strategies)
                    for s in model.strategies))
            for s2 in model.strategies:
                exp_pay = sum(p1_mix[s1] * payoff.get((s1, s2), [0, 0])[1]
                             for s1 in model.strategies)
                p2_new[s2] += lr * (exp_pay - sum(
                    p2_mix[s] * sum(p1_mix[s1] * payoff.get((s1, s), [0, 0])[1]
                                    for s1 in model.strategies)
                    for s in model.strategies))
            total_1 = sum(v for v in p1_new.values())
            total_2 = sum(v for v in p2_new.values())
            if total_1 > 0:
                p1_mix = {k: v / total_1 for k, v in p1_new.items()}
            if total_2 > 0:
                p2_mix = {k: v / total_2 for k, v in p2_new.items()}

        result = tuple(
            f"{s}={p1_mix[s]:.3f}" for s in sorted(p1_mix.keys()))
        return [(result,)]

    def _solve_continuous(self, model_name: str,
                           iterations: int) -> Dict[str, Any]:
        return {
            "model": model_name,
            "equilibria": [],
            "note": "continuous model - use run_game with custom action to payoff mapping",
        }

    def run_repeated_prisoners_dilemma(self,
                                         round_count: int = 10,
                                         player1_strategy: Optional[Callable] = None,
                                         player2_strategy: Optional[Callable] = None,
                                         discount: float = 0.9) -> Dict[str, Any]:
        if player1_strategy is None:
            player1_strategy = _tit_for_tat()
        if player2_strategy is None:
            player2_strategy = _always_defect()

        p1_history, p2_history, payoffs_1, payoffs_2 = [], [], [], []
        payoff_map = self.models["prisoners_dilemma"].payoff_matrix

        for _ in range(round_count):
            s1 = player1_strategy(p1_history, p2_history)
            s2 = player2_strategy(p2_history, p1_history)
            p = payoff_map.get((s1, s2), [0, 0])
            p1_history.append(s1)
            p2_history.append(s2)
            payoffs_1.append(p[0])
            payoffs_2.append(p[1])

        total_1 = sum(p * (discount ** i) for i, p in enumerate(payoffs_1))
        total_2 = sum(p * (discount ** i) for i, p in enumerate(payoffs_2))

        self._game_history.append({
            "type": "repeated_pd", "rounds": round_count,
            "p1_payoff": total_1, "p2_payoff": total_2,
        })

        return {
            "model": "repeated_prisoners_dilemma",
            "rounds": round_count, "discount": discount,
            "player1_total": round(total_1, 4),
            "player2_total": round(total_2, 4),
            "cooperation_rate_player1": p1_history.count("C") / round_count,
            "cooperation_rate_player2": p2_history.count("C") / round_count,
        }

    def run_evolutionary_game(self, population_size: int = 100,
                               generations: int = 20,
                               initial_mix: Optional[Dict] = None) -> Dict[str, Any]:
        strategies = ["cooperator", "defector", "tit_for_tat"]
        if initial_mix:
            pop = []
            for s, count in initial_mix.items():
                pop.extend([s] * count)
        else:
            pop = [random.choice(strategies) for _ in range(population_size)]

        payoff_map = self.models["evolutionary_game"].payoff_matrix
        history = [{s: pop.count(s) for s in strategies}]

        for _ in range(generations):
            fitness = {s: 0.0 for s in strategies}
            for s in strategies:
                matches = 0
                for opponent in pop:
                    if opponent != s:
                        p = payoff_map.get((s, opponent), [0, 0])
                        fitness[s] += p[0] - p[1]
                        matches += 1
                fitness[s] = fitness[s] / max(matches, 1)
            total_f = sum(max(fv, 0.01) for fv in fitness.values())
            props = {s: max(fv, 0.01) / total_f for s, fv in fitness.items()}

            new_pop = []
            for _ in range(population_size):
                cum, r = 0.0, random.random()
                for s in strategies:
                    cum += props[s]
                    if r <= cum:
                        new_pop.append(s)
                        break
            pop = new_pop
            history.append({s: pop.count(s) for s in strategies})

        return {
            "model": "evolutionary_game",
            "generations": generations,
            "final_composition": {s: pop.count(s) for s in strategies},
            "final_proportions": {s: pop.count(s) / population_size for s in strategies},
            "history": history,
        }

    def run_stag_hunt_coordination(self, player1_stag_prob: float = 0.7,
                                    player2_stag_prob: float = 0.7,
                                    trials: int = 50) -> Dict[str, Any]:
        payoff = self.models["stag_hunt"].payoff_matrix
        p1_payoffs, p2_payoffs, stag_success = [], [], 0

        for _ in range(trials):
            s1 = "stag" if random.random() < player1_stag_prob else "hare"
            s2 = "stag" if random.random() < player2_stag_prob else "hare"
            p = payoff.get((s1, s2), [0, 0])
            p1_payoffs.append(p[0])
            p2_payoffs.append(p[1])
            if s1 == "stag" and s2 == "stag":
                stag_success += 1

        return {
            "model": "stag_hunt",
            "trials": trials,
            "player1_avg_payoff": round(np.mean(p1_payoffs), 4),
            "player2_avg_payoff": round(np.mean(p2_payoffs), 4),
            "stag_success_rate": stag_success / trials,
            "player1_stag_prob": player1_stag_prob,
            "player2_stag_prob": player2_stag_prob,
        }

    def run_auction(self, participant_bids: Dict[str, float],
                     resource_capacity: int = 1) -> Dict[str, Any]:
        sorted_bids = sorted(participant_bids.items(), key=lambda x: -x[1])
        winners = sorted_bids[:resource_capacity]
        losers = sorted_bids[resource_capacity:]
        total_revenue = sum(b for _, b in winners)

        self._game_history.append({
            "type": "auction", "participants": len(participant_bids),
            "winners": [w[0] for w in winners],
            "revenue": total_revenue,
        })

        return {
            "model": "auction",
            "winners": {name: bid for name, bid in winners},
            "losers": {name: bid for name, bid in losers},
            "total_revenue": round(total_revenue, 4),
            "clearing_price": round(winners[-1][1], 4) if winners else 0,
        }

    def allocate_resources_stackelberg(self,
                                        leader_quota: float = 0.6,
                                        follower_capacity: float = 1.0,
                                        modules: Optional[List[str]] = None) -> Dict[str, Any]:
        modules = modules or ["world_model", "memory", "perception"]
        follower_share = follower_capacity * (1 - leader_quota)
        allocations = {}
        allocations["leader"] = leader_quota
        per_follower = follower_share / max(len(modules), 1)
        for m in modules:
            allocations[m] = min(per_follower, 0.3)
        return {
            "model": "stackelberg",
            "leader_quota": leader_quota,
            "allocations": {k: round(v, 4) for k, v in allocations.items()},
            "total": round(sum(allocations.values()), 4),
        }

    def resolve_bargaining(self, party_a_value: float,
                            party_b_value: float,
                            rounds: int = 5,
                            discount: float = 0.9) -> Dict[str, Any]:
        remaining = party_a_value + party_b_value
        a_share = remaining * 0.5
        for i in range(rounds):
            discount ** i
            if i % 2 == 0:
                proposal = remaining * 0.6
            else:
                proposal = remaining * 0.4
            if random.random() < 0.5:
                a_share = proposal
                break
        return {
            "model": "bargaining",
            "rounds": rounds,
            "resolution": {
                "party_a_share": round(a_share, 4),
                "party_b_share": round(remaining - a_share, 4),
            },
            "total_value": round(party_a_value + party_b_value, 4),
        }

    def apply_signaling_trust(self, signal_confidence: float,
                               signal_cost: float = 0.1) -> bool:
        honesty_ratio = signal_confidence + signal_cost
        return honesty_ratio > 0.6

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_models": len(self.models),
            "categories": {c: len(self.get_models_by_category(c))
                           for c in self.CATEGORIES},
            "models_with_equilibria": len(self._equilibrium_cache),
            "game_history_count": len(self._game_history),
            "pre_registered_models": list(self.models.keys()),
        }


def _tit_for_tat():
    def strategy(my_history, opponent_history):
        if not opponent_history:
            return "C"
        return opponent_history[-1]
    return strategy


def _always_defect():
    def strategy(my_history, opponent_history):
        return "D"
    return strategy


def _always_cooperate():
    def strategy(my_history, opponent_history):
        return "C"
    return strategy
