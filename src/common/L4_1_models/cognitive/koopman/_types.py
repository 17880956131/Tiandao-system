# -*- coding: utf-8 -*-
import numpy as np
from dataclasses import dataclass


@dataclass
class ActionVector:
    data: np.ndarray

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=np.float32).ravel()
        if len(self.data) != 64:
            padded = np.zeros(64, dtype=np.float32)
            n = min(64, len(self.data))
            padded[:n] = self.data[:n]
            self.data = padded
        nrm = np.linalg.norm(self.data)
        if nrm > 1e-8:
            self.data /= nrm

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.data))

    def blend(self, other: "ActionVector", weight: float = 0.5) -> "ActionVector":
        return ActionVector(self.data * (1 - weight) + other.data * weight)
