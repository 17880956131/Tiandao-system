# -*- coding: utf-8 -*-
"""
锦标赛预测器 + BTB + 投机执行（Alpha 21264风格）

锦标赛预测器：多个预测源竞争，选择器跟踪哪个最准
BTB：分支目标缓冲区，缓存目标地址
投机执行：提前执行预测路径，错误则回滚

来源：整合 L2/tournament.py + L2/speculative.py + L3/branch_predictor.py
"""
import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.predictor.base import BaseBranchPredictor, BaseBranchTargetBuffer


class BranchTargetBufferTournament(BaseBranchTargetBuffer):
    """分支目标缓冲区 (BTB) — LRU 淘汰

    整合了 L2/btb.py 和 L3/branch_predictor.py 两套 BTB 的最优实现。
    """

    def __init__(self, capacity: int = 256):
        super().__init__(capacity=capacity, name='BTB')
        self._targets = {}
        self._lru = deque(maxlen=capacity)

    def lookup(self, branch_key: Any) -> Tuple[Optional[Any], float]:
        entry = self._targets.get(branch_key)
        if entry is None:
            return None, 0.0
        self._touch_lru(branch_key)
        return entry['target'], entry['confidence']

    def update(self, branch_key: Any, target: Any, confidence: float):
        if branch_key not in self._targets and len(self._targets) >= self.capacity:
            oldest = self._lru.popleft()
            self._targets.pop(oldest, None)
        self._targets[branch_key] = {'target': target, 'confidence': confidence}
        self._touch_lru(branch_key)

    def _touch_lru(self, key: Any):
        self._lru = deque([x for x in self._lru if x != key], maxlen=self.capacity)
        self._lru.append(key)

    def size(self) -> int:
        return len(self._targets)

    def reset(self):
        self._targets.clear()
        self._lru.clear()


class TournamentPredictor(BaseBranchPredictor):
    """锦标赛预测器 — 多个预测器竞争，Meta预测器选最优

    类似 Alpha 21264 的锦标赛选择机制。
    """

    def __init__(self, num_predictors: int = 2):
        super().__init__(name='TournamentPredictor')
        self.predictors: List[BaseBranchPredictor] = []
        self.meta_choice = np.zeros(1024, dtype=np.int8)  # 2位选择计数器
        self.meta_mask = 1023

    def add_predictor(self, pred: BaseBranchPredictor):
        self.predictors.append(pred)

    def _meta_idx(self, branch_key: Any) -> int:
        h = hash(branch_key) if not isinstance(branch_key, int) else branch_key
        return h & self.meta_mask

    def predict(self, branch_key: Any = 0,
                context: Optional[Dict[str, Any]] = None) -> Tuple[Any, float]:
        if len(self.predictors) < 2:
            return self.predictors[0].predict(branch_key, context) if self.predictors else (None, 0.0)

        idx = self._meta_idx(branch_key)
        choice = int(self.meta_choice[idx])
        p1, c1 = self.predictors[0].predict(branch_key, context)
        p2, c2 = self.predictors[1].predict(branch_key, context)

        if choice >= 2:
            return p2, c2
        else:
            return p1, c1

    def update(self, branch_key: Any = 0, actual_target: Any = None,
               context: Optional[Dict[str, Any]] = None):
        if len(self.predictors) < 2:
            if self.predictors:
                self.predictors[0].update(branch_key, actual_target, context)
            return

        idx = self._meta_idx(branch_key)
        p1, _ = self.predictors[0].predict(branch_key, context)
        p2, _ = self.predictors[1].predict(branch_key, context)

        correct_0 = p1 == actual_target
        correct_1 = p2 == actual_target

        # 更新元选择器
        old = int(self.meta_choice[idx])
        if correct_1 and not correct_0 and old < 3:
            self.meta_choice[idx] = old + 1
        elif correct_0 and not correct_1 and old > 0:
            self.meta_choice[idx] = old - 1

        # 更新各预测器
        for pred in self.predictors:
            pred.update(branch_key, actual_target, context)

        self._record_result(correct_0 or correct_1)

    def reset(self):
        super().reset()
        self.meta_choice.fill(0)
        for pred in self.predictors:
            pred.reset()


class SpeculativeExecutionEngine(BaseBranchPredictor):
    """(P37 审计：项目共约100个Engine类。SpeculativeExecutionEngine是投机执行引擎(L3)，预测正确则提前执行，错误则回滚，用于加速推理管道。)
    投机执行引擎 — 预测正确则提前执行，错误则回滚

    来源：L2/speculative.py
    """

    def __init__(self, predictor: BaseBranchPredictor, max_checkpoints: int = 8):
        super().__init__(name='SpeculativeEngine')
        self.predictor = predictor
        self.max_checkpoints = max_checkpoints
        self._checkpoints: List[Dict[str, Any]] = []
        self.speculative_mispredictions = 0
        self.speculative_hits = 0

    def predict(self, branch_key: Any = 0,
                context: Optional[Dict[str, Any]] = None) -> Tuple[Any, float]:
        return self.predictor.predict(branch_key, context)

    def checkpoint(self, state: Dict[str, Any]):
        """保存状态检查点。"""
        self._checkpoints.append(state)
        if len(self._checkpoints) > self.max_checkpoints:
            self._checkpoints.pop(0)

    def rollback(self) -> Optional[Dict[str, Any]]:
        """回滚到最后一个检查点。"""
        self.speculative_mispredictions += 1
        return self._checkpoints.pop() if self._checkpoints else None

    def commit(self):
        """提交投机执行结果。"""
        self.speculative_hits += 1
        self._checkpoints.clear()

    def update(self, branch_key: Any = 0, actual_target: Any = None,
               context: Optional[Dict[str, Any]] = None):
        self.predictor.update(branch_key, actual_target, context)
        self._record_result(True)

    def reset(self):
        super().reset()
        self._checkpoints.clear()
        self.speculative_mispredictions = 0
        self.speculative_hits = 0
        self.predictor.reset()
