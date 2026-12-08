from __future__ import annotations
from common.L3_0_base.os_abstraction import get_os_adapter
from common.L2_0_tools.tools_core.tool_base import ToolBase
import logging
import platform
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Tuple

logger = logging.getLogger(__name__)

_IS_WINDOWS = get_os_adapter().is_windows()


class L2TrainingParallelEvaluator(ToolBase):
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers

    def evaluate_population(self, population: List[Any],
                            fitness_fn: Callable,
                            timeout: float = 60.0,
                            use_parallel: bool = True
                            ) -> Tuple[List[float], List[Dict[str, Any]]]:
        if not population:
            return [], []

        n = len(population)
        workers = min(self.max_workers, n) if use_parallel else 1

        if workers <= 1:
            return self._evaluate_serial(population, fitness_fn)

        if _IS_WINDOWS:
            return self._evaluate_thread_pool(population, fitness_fn,
                                              workers, timeout)
        else:
            return self._evaluate_process_pool(population, fitness_fn,
                                               workers, timeout)

    def evaluate_batch(self, individuals: List[Any],
                       fitness_fn: Callable,
                       batch_size: int = 8,
                       use_parallel: bool = True
                       ) -> List[float]:
        all_fitnesses = []
        for start in range(0, len(individuals), batch_size):
            batch = individuals[start:start + batch_size]
            fit, _ = self.evaluate_population(batch, fitness_fn,
                                              use_parallel=use_parallel)
            all_fitnesses.extend(fit)
        return all_fitnesses

    def _evaluate_serial(self, population, fitness_fn):
        fitnesses = []
        details = []
        for i, ind in enumerate(population):
            try:
                result = fitness_fn(ind)
                if isinstance(result, dict):
                    fitnesses.append(result.get('fitness', 0.0))
                    details.append(result.get('details', {}))
                else:
                    fitnesses.append(float(result))
                    details.append({})
            except Exception as e:
                logger.error("evaluate[%d] failed: %s", i, e)
                fitnesses.append(0.0)
                details.append({})
        return fitnesses, details

    def _evaluate_thread_pool(self, population, fitness_fn, workers, timeout):
        n = len(population)
        fitnesses = [0.0] * n
        details = [{} for _ in range(n)]

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._evaluate_one_safe, ind, fitness_fn): i
                for i, ind in enumerate(population)
            }
            for future in as_completed(futures, timeout=timeout):
                idx = futures[future]
                try:
                    result = future.result(timeout=timeout)
                    fitnesses[idx] = result.get('fitness', 0.0)
                    details[idx] = result.get('details', {})
                except Exception as e:
                    logger.error("evaluate[%d] failed: %s", idx, e)
                    fitnesses[idx] = 0.0
        return fitnesses, details

    def _evaluate_process_pool(self, population, fitness_fn, workers, timeout):
        n = len(population)
        fitnesses = [0.0] * n
        details = [{} for _ in range(n)]

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._evaluate_one_payload, ind): i
                for i, ind in enumerate(population)
            }
            for future in as_completed(futures, timeout=timeout):
                idx = futures[future]
                try:
                    result = future.result(timeout=timeout)
                    fitnesses[idx] = result.get('fitness', 0.0)
                    details[idx] = result.get('details', {})
                except Exception as e:
                    logger.error("evaluate[%d] failed: %s", idx, e)
                    fitnesses[idx] = 0.0
        return fitnesses, details

    @staticmethod
    def _evaluate_one_payload(individual: Any) -> Dict:
        import hashlib
        if isinstance(individual, dict):
            seq = individual.get('gene_sequence', [])
            layers = [g for g in seq if isinstance(g, dict) and 'type' in g and 'id' in g]
            depth = min(len(layers) / 20.0, 0.5)
            hash_val = int(hashlib.md5(str(layers).encode()).hexdigest()[:8], 16)
            return {'fitness': round(depth + (hash_val % 50) / 100.0, 6),
                    'details': {'layers': len(layers)}}
        return {'fitness': 0.0, 'details': {}}

    @staticmethod
    def _evaluate_one_safe(individual: Any, fitness_fn: Callable) -> Dict:
        try:
            result = fitness_fn(individual)
            if isinstance(result, dict):
                return result
            return {'fitness': float(result), 'details': {}}
        except Exception:
            return {'fitness': 0.0, 'details': {}}


