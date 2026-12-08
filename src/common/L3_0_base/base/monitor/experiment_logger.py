# -*- coding: utf-8 -*-
"""
实验日志系统 — 统一标量指标 + 跨实验对比 + TSV 持久化
========================================================

从 Karpathy autoresearch 吸收的核心算法:
  - 单一可比标量 (val_bpb): 跨架构可比的实验指标
  - keep/discard 日志: 所有实验自动追踪→人类早晨查看
  - results.tsv: 干净的结构化实验记录

在 Tiandao 中的实现:
  - 多维指标 → 统一标量 (unified_score): 有效性+新颖度+紧凑度+多样性
  - TSV + JSON 双格式持久化
  - 自动最佳追踪 + 帕累托前沿
"""


from __future__ import annotations
from common.L3_0_base.base.module.module import BaseModule

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ExperimentRecord:
    """一条实验记录 — 对应 autoresearch 中 results.tsv 的一行"""
    generation: int = 0
    population_size: int = 0
    modules_before: int = 0
    modules_after: int = 0
    validity_score: float = 0.0
    novelty_score: float = 0.0
    compactness_score: float = 0.0
    diversity_score: float = 0.0
    unified_score: float = 0.0          # 对标 val_bpb: 跨实验可比的统一标量
    sandbox_pass: bool = False
    elapsed_s: float = 0.0
    kept: bool = True                    # keep=保留, discard=回滚到上一个最佳
    trigger_reason: str = ""
    config_path: str = ""
    timestamp: str = ""
    best_so_far: 'Any' = None
    experiment_id: 'Any' = None
    experiment_idx: 'Any' = None
    improvement: 'Any' = None
    keep: 'Any' = None
    metadata: 'Any' = None
    metric_name: 'Any' = None
    mutations: 'Any' = None
    n_mutations: 'Any' = None
    notes: 'Any' = None
    tokens_processed: 'Any' = None
    train_time_ms: 'Any' = None
    val_metric: 'Any' = None

    def to_tsv_row(self) -> str:
        return "\t".join([
            self.timestamp,
            str(self.generation),
            str(self.population_size),
            f"{self.unified_score:.6f}",
            str(self.modules_before),
            str(self.modules_after),
            f"{self.validity_score:.4f}",
            f"{self.novelty_score:.4f}",
            f"{self.compactness_score:.4f}",
            f"{self.diversity_score:.4f}",
            str(self.sandbox_pass),
            f"{self.elapsed_s:.2f}",
            "KEEP" if self.kept else "DISCARD",
            self.trigger_reason,
            self.config_path,
            str(self.modules_after - self.modules_before),
        ])

    @classmethod
    def tsv_header(cls) -> str:
        return "\t".join([
            "timestamp", "generation", "population", "unified_score",
            "modules_before", "modules_after",
            "validity", "novelty", "compactness", "diversity",
            "sandbox_pass", "elapsed_s", "decision",
            "trigger", "config_path", "delta_modules",
        ])


class ExperimentLogger(BaseModule):
    """实验日志器 — 对标 autoresearch 的 results.tsv

    核心算法:
      - 统一标量评分 (unified_score): 见 KeepOrDiscardDecider
      - 自动 TSV + JSON 双持久化
      - 最佳实验追踪
      - 帕累托前沿检查 — 多目标优化的前沿面
    """

    def __init__(self, log_dir: str = "data/exports/experiments/"):
        self._log_dir = log_dir
        self._tsv_path = os.path.join(log_dir, "results.tsv")
        self._records: List[ExperimentRecord] = []
        self._best_index: Optional[int] = None
        self._best_score: float = -1.0

        os.makedirs(log_dir, exist_ok=True)
        self._ensure_tsv_header()
        self._init_count = 0

    def log(self, record: ExperimentRecord):
        """记录一条实验 — 对标 autoresearch 中每 5 分钟训练后的结果写入"""
        self._records.append(record)
        self._init_count += 1

        # 更新最佳
        if record.unified_score > self._best_score:
            self._best_score = record.unified_score
            self._best_index = len(self._records) - 1

        # 追加 TSV
        with open(self._tsv_path, "a", encoding="utf-8", newline="") as f:
            f.write(record.to_tsv_row() + "\n")

        # 每 10 条生成 JSON 快照
        if self._init_count % 10 == 0:
            self._save_json_snapshot()

    def best(self) -> Optional[ExperimentRecord]:
        if self._best_index is not None:
            return self._records[self._best_index]
        return None

    def best_n(self, n: int = 10) -> List[ExperimentRecord]:
        sorted_records = sorted(
            self._records,
            key=lambda r: r.unified_score,
            reverse=True,
        )
        return sorted_records[:n]

    def progress_summary(self) -> Dict[str, Any]:
        """对照 autoresearch progress.png 的文本摘要"""
        if not self._records:
            return {"experiments": 0}

        scores = [r.unified_score for r in self._records]
        recent = scores[-20:]
        all_time = scores

        return {
            "total_experiments": len(self._records),
            "best_score": self._best_score,
            "best_modules": self._records[self._best_index].modules_after if self._best_index else 0,
            "recent_avg_score": sum(recent) / len(recent),
            "all_time_avg_score": sum(all_time) / len(all_time),
            "improvement": (
                recent[-1] - recent[0] if len(recent) >= 2 else 0.0
            ),
            "kept_ratio": (
                sum(1 for r in self._records if r.kept) / max(len(self._records), 1)
            ),
            "trend": "↑" if (len(recent) >= 3 and recent[-1] > recent[-3]) else
                     "↓" if (len(recent) >= 3 and recent[-1] < recent[-3]) else "→",
        }

    def pareto_frontier(self) -> List[ExperimentRecord]:
        """多目标帕累托前沿 — 找出在任意维度不被支配的实验

        对标 autoresearch 单一指标 val_bpb 的扩展:
          作者只优化一个标量，我们优化 4 个 (validity/novelty/compactness/diversity)
          帕累托前沿给出在 4 维上都不被其他实验支配的最优集合
        """
        frontier: List[ExperimentRecord] = []
        for r in self._records:
            dominated = False
            for f in frontier:
                # r 被 f 支配: f 在所有维度都不比 r 差，且至少一维严格更好
                if (f.unified_score >= r.unified_score
                    and f.validity_score >= r.validity_score
                    and f.compactness_score >= r.compactness_score
                    and (f.unified_score > r.unified_score
                         or f.validity_score > r.validity_score)):
                    dominated = True
                    break
            if not dominated:
                frontier = [f for f in frontier
                            if not (r.unified_score >= f.unified_score
                                    and r.validity_score >= f.validity_score
                                    and r.compactness_score >= f.compactness_score
                                    and (r.unified_score > f.unified_score
                                         or r.validity_score > f.validity_score))]
                frontier.append(r)
        return sorted(frontier, key=lambda x: x.unified_score, reverse=True)

    def _ensure_tsv_header(self):
        if not os.path.exists(self._tsv_path):
            with open(self._tsv_path, "w", encoding="utf-8", newline="") as f:
                f.write(ExperimentRecord.tsv_header() + "\n")

    def _save_json_snapshot(self):
        path = os.path.join(self._log_dir, "experiment_snapshot.json")
        data = {
            "total": len(self._records),
            "best": self.best().__dict__ if self.best() else {},
            "summary": self.progress_summary(),
            "pareto_count": len(self.pareto_frontier()),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    def get_statistics(self) -> Dict[str, Any]:
        return self.progress_summary()


__all__ = ["ExperimentLogger", "ExperimentRecord"]
