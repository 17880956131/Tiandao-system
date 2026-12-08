from __future__ import annotations
from common.L3_0_base import BaseModule
import copy
import random
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class StableInheritanceSystem(BaseModule):
    def __init__(self):
        self.elite_count = 0
        self.last_heritability = 0.0
        self.pareto_front: List[Dict] = []
        self.weights_bank: Dict[str, Any] = {}

    # ════════════════════════════════════════════════════════
    # 1. 精英保留
    # ════════════════════════════════════════════════════════

    def elite_selection(self, population: List[Dict],
                        fitness_scores: List[float],
                        elite_ratio: float = 0.2) -> List[Dict]:
        n = max(1, int(len(population) * elite_ratio))
        ranked = sorted(zip(population, fitness_scores),
                        key=lambda x: x[1], reverse=True)
        elites = [copy.deepcopy(ind) for ind, _ in ranked[:n]]
        logger.info("elite selection: %d/%d retained", len(elites), len(population))
        return elites

    # ════════════════════════════════════════════════════════
    # 2. 保护子结构交叉 + 同源交叉
    # ════════════════════════════════════════════════════════

    def protected_crossover(self, parent1: Dict, parent2: Dict,
                            protected_ids: Optional[List[int]] = None) -> Dict:
        child = copy.deepcopy(parent1)
        seq1 = parent1.get('gene_sequence', [])
        seq2 = parent2.get('gene_sequence', [])
        child_seq = copy.deepcopy(seq1)
        if not seq1 or not seq2:
            child['gene_sequence'] = seq1
            child['fitness'] = (parent1.get('fitness', 0) + parent2.get('fitness', 0)) / 2
            return child

        protected = set(protected_ids or [])
        for i in range(len(seq1)):
            if i >= len(seq2):
                continue
            s1 = seq1[i]
            if isinstance(s1, dict) and s1.get('id') in protected:
                continue
            if i < max(1, len(seq1) // 3):
                continue
            if random.random() > 0.5:
                child_seq[i] = copy.deepcopy(seq2[i])

        child['gene_sequence'] = child_seq
        child['fitness'] = (parent1.get('fitness', 0) + parent2.get('fitness', 0)) / 2
        return child

    def homologous_crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        seq1 = parent1.get('gene_sequence', [])
        seq2 = parent2.get('gene_sequence', [])
        child_seq = []
        for i in range(max(len(seq1), len(seq2))):
            g1 = seq1[i] if i < len(seq1) else None
            g2 = seq2[i] if i < len(seq2) else None
            if g1 and g2 and isinstance(g1, dict) and isinstance(g2, dict):
                same_type = g1.get('type') == g2.get('type')
                if same_type and random.random() > 0.5:
                    child_seq.append(copy.deepcopy(g2))
                else:
                    child_seq.append(copy.deepcopy(g1))
            elif g1:
                child_seq.append(copy.deepcopy(g1))
            elif g2:
                child_seq.append(copy.deepcopy(g2))
        child = copy.deepcopy(parent1)
        child['gene_sequence'] = child_seq
        child['fitness'] = (parent1.get('fitness', 0) + parent2.get('fitness', 0)) / 2
        return child

    # ════════════════════════════════════════════════════════
    # 3. 多目标优化——Pareto 非支配排序
    # ════════════════════════════════════════════════════════

    def non_dominated_sort(self, population: List[Dict],
                           objectives: List[Tuple[float, float]]
                           ) -> List[List[int]]:
        n = len(population)
        dominated_by = [[] for _ in range(n)]
        dominates = [0] * n
        fronts = [[]]

        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                fp = objectives[p]
                fq = objectives[q]
                if (fp[0] >= fq[0] and fp[1] >= fq[1]) and (
                        fp[0] > fq[0] or fp[1] > fq[1]):
                    dominated_by[p].append(q)
                elif (fq[0] >= fp[0] and fq[1] >= fp[1]) and (
                        fq[0] > fp[0] or fq[1] > fp[1]):
                    dominates[p] += 1

            if dominates[p] == 0:
                fronts[0].append(p)

        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in dominated_by[p]:
                    dominates[q] -= 1
                    if dominates[q] == 0:
                        next_front.append(q)
            i += 1
            fronts.append(next_front)

        self.pareto_front = [population[idx] for idx in fronts[0]]
        return [f for f in fronts if f]

    def structural_similarity(self, individual: Dict,
                              reference: Dict) -> float:
        seq1 = individual.get('gene_sequence', [])
        seq2 = reference.get('gene_sequence', [])
        if not seq1 or not seq2:
            return 0.0
        types1 = {g.get('type') for g in seq1 if isinstance(g, dict) and 'type' in g}
        types2 = {g.get('type') for g in seq2 if isinstance(g, dict) and 'type' in g}
        if not types1 or not types2:
            return 0.5
        intersection = types1 & types2
        union = types1 | types2
        jaccard = len(intersection) / max(len(union), 1)
        len_ratio = min(len(seq1), len(seq2)) / max(len(seq1), len(seq2), 1)
        return round(0.6 * jaccard + 0.4 * len_ratio, 4)

    def crowding_distance(self, front_indices: List[int],
                          objectives: List[Tuple[float, float]]) -> List[float]:
        n = len(front_indices)
        distances = [0.0] * n
        if n <= 2:
            return [1.0] * n

        for m in range(2):
            sorted_idx = sorted(range(n),
                                key=lambda i: objectives[front_indices[i]][m])
            distances[sorted_idx[0]] = float('inf')
            distances[sorted_idx[-1]] = float('inf')
            f_min = objectives[front_indices[sorted_idx[0]]][m]
            f_max = objectives[front_indices[sorted_idx[-1]]][m]
            if f_max == f_min:
                continue
            for i in range(1, n - 1):
                distances[sorted_idx[i]] += (
                    objectives[front_indices[sorted_idx[i + 1]]][m] -
                    objectives[front_indices[sorted_idx[i - 1]]][m]
                ) / (f_max - f_min)

        return distances

    # ════════════════════════════════════════════════════════
    # 5. 适应度共享
    # ════════════════════════════════════════════════════════

    def fitness_sharing(self, population: List[Dict],
                        fitness: List[float],
                        sigma_share: float = 0.5,
                        alpha: float = 1.0) -> List[float]:
        n = len(population)
        shared = [0.0] * n

        for i in range(n):
            niche = 0.0
            for j in range(n):
                if i == j:
                    continue
                sim = self.structural_similarity(population[i], population[j])
                dist = 1.0 - sim
                if dist < sigma_share:
                    niche += 1.0 - (dist / sigma_share) ** alpha
            shared[i] = fitness[i] / max(1.0 + niche, 1e-8)

        return shared

    # ════════════════════════════════════════════════════════
    # 6. 权重继承
    # ════════════════════════════════════════════════════════

    def store_weights(self, name: str, weights: Any) -> None:
        self.weights_bank[name] = copy.deepcopy(weights)
        logger.debug("weights stored: %s", name)

    def inherit_weights(self, parent_model: Dict,
                        child_model: Dict) -> Dict:
        seq1 = parent_model.get('gene_sequence', [])
        seq2 = child_model.get('gene_sequence', [])
        inherited = 0
        map1 = {
            g['id']: g for g in seq1
            if isinstance(g, dict) and 'type' in g and 'id' in g
        }
        for g in seq2:
            if not isinstance(g, dict) or 'type' not in g:
                continue
            gid = g.get('id')
            if gid in map1 and map1[gid].get('type') == g.get('type'):
                if 'weights' in map1[gid]:
                    g['weights'] = copy.deepcopy(map1[gid]['weights'])
                    inherited += 1
                params1 = map1[gid].get('parameters', {})
                params2 = g.get('parameters', {})
                for k in params1:
                    if k in params2 and isinstance(params1[k], (int, float)):
                        pass
        logger.info("weight inheritance: %d layers reused", inherited)
        return child_model

    # ════════════════════════════════════════════════════════
    # 7. 退火选择压力
    # ════════════════════════════════════════════════════════

    def temperature_schedule(self, generation: int,
                             initial_temp: float = 1.0,
                             decay: float = 0.95) -> float:
        return initial_temp * (decay ** generation)

    def tournament_select_with_temp(self, population: List[Dict],
                                     fitnesses: List[float],
                                     temp: float,
                                     k: int = 3) -> Dict:
        indices = random.choices(range(len(population)), k=k)
        f_values = np.array([fitnesses[i] for i in indices])
        f_values = f_values - f_values.max()
        probs = np.exp(f_values / max(temp, 1e-8))
        probs = probs / probs.sum()
        winner_idx = indices[np.random.choice(k, p=probs)]
        return copy.deepcopy(population[winner_idx])

    # ════════════════════════════════════════════════════════
    # 自适应变异 + 性状保留 + 遗传率 (已有，保留)
    # ════════════════════════════════════════════════════════

    def adaptive_mutation(self, individual: Dict) -> Dict:
        mutated = copy.deepcopy(individual)
        fitness = individual.get('fitness', 0.5)
        base_rate = 0.2 * (1.0 - fitness) + 0.02 * fitness
        seq = mutated.get('gene_sequence', [])
        for gene in seq:
            if random.random() > base_rate:
                continue
            params = gene.get('parameters', {})
            if 'units' in params:
                params['units'] = max(4, params['units'] + random.randint(-8, 8))
            if 'filters' in params:
                params['filters'] = max(4, params['filters'] + random.randint(-8, 8))
            if 'kernel_size' in params and isinstance(params['kernel_size'], list):
                params['kernel_size'][0] = max(1, params['kernel_size'][0] + random.randint(-1, 1))
        return mutated

    def preserve_fitness_traits(self, population: List[Dict],
                                traits_to_preserve: List[str]) -> List[Dict]:
        for ind in population:
            seq = ind.get('gene_sequence', [])
            if 'deep_architecture' in traits_to_preserve:
                for gene in seq:
                    if gene.get('type') == 'dense' and gene.get('parameters', {}).get('units', 0) < 32:
                        gene['parameters']['units'] = 32
            if 'convolutional_features' in traits_to_preserve:
                has_conv = any(g.get('type') == 'conv2d' for g in seq)
                if not has_conv and len(seq) > 2:
                    seq.insert(1, {'type': 'conv2d', 'parameters': {'filters': 16, 'kernel_size': [3, 3]}, 'id': 99})
        return population

    def calculate_trait_heritability(self, parent1: Dict, parent2: Dict,
                                     child: Dict) -> float:
        p1f = parent1.get('fitness', 0.0)
        p2f = parent2.get('fitness', 0.0)
        cf = child.get('fitness', 0.0)
        mid_parent = (p1f + p2f) / 2.0
        if mid_parent == 0:
            return 0.5
        heritability = cf / max(mid_parent, 1e-8)
        heritability = max(0.1, min(1.0, heritability))
        self.last_heritability = heritability
        return round(heritability, 4)

    # ════════════════════════════════════════════════════════
    # 稳定遗传摘要
    # ════════════════════════════════════════════════════════

    def get_stability_report(self) -> Dict[str, Any]:
        return {
            "elite_count": self.elite_count,
            "last_heritability": self.last_heritability,
            "pareto_front_size": len(self.pareto_front),
            "stored_weights": list(self.weights_bank.keys()),
        }
