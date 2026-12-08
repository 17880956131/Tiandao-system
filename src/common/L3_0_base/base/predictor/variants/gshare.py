# -*- coding: utf-8 -*-
"""
GShare 分支预测器（CPU风格经典算法）

PHT_Index = (BHR << 2) ^ (BranchAddress & 0xFFF)
Prediction = PHT[Index] >= 2 (taken threshold)
2-bit saturating counter: 00→01→10→11 (SN→WN→WT→ST)

来源：common.L2_0_tools.modeling.predictor.variants.gshare
"""
import numpy as np
from typing import Any, Dict, Optional, Tuple

from common.L3_0_base.base.predictor.base import BaseBranchPredictor


class GSharePredictor(BaseBranchPredictor):
    """GShare 分支预测器

    用全局分支历史寄存器 (BHR) 与分支地址异或，
    索引模式历史表 (PHT) 的 2 位饱和计数器。
    """

    def __init__(self, bhr_bits: int = 8, pht_entries: int = 4096):
        super().__init__(name='GSharePredictor')
        self.bhr_bits = bhr_bits
        self.pht_entries = pht_entries
        self.bhr = 0
        self.pht = np.full(pht_entries, 1, dtype=np.int8)
        self.bhr_mask = (1 << bhr_bits) - 1
        self.pht_mask = pht_entries - 1

    def _index(self, branch_addr: int) -> int:
        bhr_folded = (self.bhr ^ (self.bhr >> 4)) & self.bhr_mask
        return (bhr_folded * 31 + branch_addr) & self.pht_mask

    def predict(self, branch_key: Any = 0,
                context: Optional[Dict[str, Any]] = None) -> Tuple[bool, float]:
        addr = branch_key if isinstance(branch_key, int) else hash(branch_key) & 0xFFFF
        idx = self._index(addr)
        counter = int(self.pht[idx])
        taken = counter >= 2
        confidence = (counter - 1) / 2.0 if taken else (1 - counter) / 2.0
        confidence = max(0.1, min(0.99, abs(confidence) + 0.1))
        return taken, confidence

    def update(self, branch_key: Any = 0, actual_target: Any = None,
               context: Optional[Dict[str, Any]] = None):
        addr = branch_key if isinstance(branch_key, int) else hash(branch_key) & 0xFFFF
        actual_taken = bool(actual_target) if actual_target is not None else False
        idx = self._index(addr)
        predicted, _ = self.predict(addr)
        self._record_result(predicted == actual_taken)

        old = int(self.pht[idx])
        if actual_taken and old < 3:
            self.pht[idx] = old + 1
        elif not actual_taken and old > 0:
            self.pht[idx] = old - 1

        self.bhr = ((self.bhr << 1) | (1 if actual_taken else 0)) & self.bhr_mask

    def reset(self):
        super().reset()
        self.bhr = 0
        self.pht.fill(1)
