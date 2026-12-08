# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class InjectionResultTypes:
    loaded: bool
    path: str
    epoch: int
    metric: float
    matched_keys: int
    missing_keys: int
    unexpected_keys: int
    total_params: int

    def __repr__(self):
        return (f"Injection(loaded={self.loaded} epoch={self.epoch} "
                f"matched={self.matched_keys} missing={self.missing_keys} "
                f"unexpected={self.unexpected_keys} metric={self.metric:.4f})")
