# -*- coding: utf-8 -*-
# 重导出——实现已拆分到独立文件

from __future__ import annotations

import time
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L3_0_base import BaseModule
from common.L3_0_base.feedback.signal import FeedbackSignal, LoopMetrics
from common.L3_0_base.feedback.collector import FeedbackCollectorL313
from common.L3_0_base.train.loop.adapter import TrainLoopAdapter
from common.L3_0_base.inference.loop.adapter import InferenceLoopAdapter

logger = get_logger("closed_loop")


class ClosedLoopOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。ClosedLoopOrchestrator(L3)是训练→推理→反馈闭环编排器，位于L3基础层。)

    训练→推理→反馈闭环编排器

    [P444] feedback_score 定性 OK_INTENTIONAL：本编排器内部收敛控制仅用 train_loss
    （见 _compute_convergence_rate，读 self._history 的 train_loss），训练由
    self._train.train_step 的 loss 驱动（run():103）。推理反馈分 FeedbackSignal
    （throughput/latency/rejection，_run_inference:114-120）为观测性指标，经
    LoopMetrics.feedback_score / get_history() / get_status() 上交外层驱动消费，
    不在本编排器内回灌训练。属"记录+上交"设计，非断点。

    用法:
        orch = ClosedLoopOrchestrator(max_epochs=1000)
        orch.bind_train(model, train_fn)
        orch.bind_infer(model, infer_fn)
        orch.run(data_loader)
    """

    def __init__(self, max_epochs: int = 1000, weight_sync_every: int = 5,
                 feedback_window: int = 10, convergence_threshold: float = 0.001):
        super().__init__()
        self._train = TrainLoopAdapter()
        self._infer = InferenceLoopAdapter()
        self._feedback = FeedbackCollectorL313(window_size=feedback_window * 5)

        self.max_epochs = max_epochs
        self.weight_sync_every = weight_sync_every
        self.convergence_threshold = convergence_threshold

        self._epoch = 0
        self._history: List[LoopMetrics] = []
        self._is_running = False
        self._converged = False

    def bind_train(self, model: Any, train_fn: Callable):
        self._train.bind(model, train_fn)

    def bind_infer(self, model: Any, infer_fn: Callable):
        self._infer.bind(model, infer_fn)

    def run(self, data_loader, val_loader=None) -> List[LoopMetrics]:
        self._is_running = True
        self._converged = False

        for epoch in range(self.max_epochs):
            if not self._is_running:
                break

            self._epoch = epoch
            t0 = time.time()

            train_loss, train_acc = self._run_training(data_loader)

            if epoch % self.weight_sync_every == 0:
                weights = self._train.export_weights()
                if weights:
                    self._infer.import_weights(weights)

            fb_score, throughput = self._run_inference(val_loader or data_loader, epoch)

            metrics = LoopMetrics(
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_acc,
                inference_throughput=throughput,
                feedback_score=fb_score,
                weights_updated=(epoch % self.weight_sync_every == 0),
                elapsed_sec=time.time() - t0,
                convergence_rate=self._compute_convergence_rate(),
            )
            self._history.append(metrics)

            logger.info(
                "Epoch %d: loss=%.4f acc=%.3f fb=%.3f throughput=%.1f/s",
                epoch, train_loss, train_acc, fb_score, throughput,
            )

            if self._converged:
                logger.info("Converged at epoch %d", epoch)
                break

        self._is_running = False
        return self._history

    def _run_training(self, data_loader) -> Tuple[float, float]:
        total_loss = 0.0
        total_acc = 0.0
        n_batches = 0
        for batch in data_loader:
            loss, metrics = self._train.train_step(batch)
            total_loss += loss
            total_acc += metrics.get("accuracy", 0.0)
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        avg_acc = total_acc / max(n_batches, 1)
        return avg_loss, avg_acc

    def _run_inference(self, val_loader, epoch: int) -> Tuple[float, float]:
        for batch in val_loader:
            _, lat = self._infer.infer(batch)
            self._feedback.collect(FeedbackSignal(
                step=epoch,
                loss=self._train.get_last_loss(),
                throughput=self._infer.get_throughput(),
                latency_ms=lat,
                rejection_rate=self._infer.get_rejection_rate(),
            ))
        return self._feedback.get_improvement_score(), self._infer.get_throughput()

    def _compute_convergence_rate(self) -> float:
        if len(self._history) < 3:
            return 0.0
        recent = [m.train_loss for m in self._history[-3:]]
        if recent[0] == 0:
            return 0.0
        rate = abs(recent[-1] - recent[0]) / recent[0]
        if rate < self.convergence_threshold:
            self._converged = True
        return float(rate)

    def stop(self):
        self._is_running = False

    def get_history(self) -> List[LoopMetrics]:
        return self._history

    def get_status(self) -> Dict[str, Any]:
        return {
            "epoch": self._epoch,
            "running": self._is_running,
            "converged": self._converged,
            "train_steps": self._train.get_step_count(),
            "train_loss": self._train.get_last_loss(),
            "inference_throughput": self._infer.get_throughput(),
            "feedback_score": self._feedback.get_improvement_score(),
        }
