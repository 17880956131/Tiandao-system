from typing import Any  # p1-cleanup auto
"""
训练配置数据类

包含训练流程中的核心数据结构和常量定义。
"""
from dataclasses import dataclass, field
from typing import List

TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1


@dataclass
class BatchItem:
    token_ids: List[int]
    text: str
    source: str


@dataclass
class DataSplit:
    train: List[BatchItem]
    val: List[BatchItem]
    test: List[BatchItem]


@dataclass
class EpochResult:
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    lm_loss: float
    recon_loss: float
    lr: float
    elapsed_s: float
    best: bool = False
    train_metrics: 'Any' = None
    val_metrics: 'Any' = None


@dataclass
class TrainingHistory:
    epochs: List[EpochResult] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    patience_counter: int = 0

    def is_improvement(self, val_loss: float) -> bool:
        return val_loss < self.best_val_loss * 0.999

    def record(self, result: EpochResult):
        self.epochs.append(result)
        if result.val_loss < self.best_val_loss:
            self.best_val_loss = result.val_loss
            self.best_epoch = result.epoch
            result.best = True
            self.patience_counter = 0
        else:
            self.patience_counter += 1

    def should_stop(self, patience: int) -> bool:
        return self.patience_counter >= patience


# 域前缀别名 — 消除与 types/training/core_types 的命名歧义
TrainerEpochResult = EpochResult
