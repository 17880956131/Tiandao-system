# -*- coding: utf-8 -*-
"""
TrainingFeature Mixins — 基类下层 v1.0

将 UnifiedTrainingOrchestrator 中 1400 行单体代码拆分为 11 个功能 Mixin。
每个 Mixin 通过 _init_* 方法从 TrainingFeatureConfig 初始化状态，
通过 `self._cfg` 获取配置值，消除硬编码。

使用方式:
    class UnifiedTrainingOrchestrator(
        QualityGateMixin,
        CheckpointRollbackMixin,
        TrainingMetricsMixin,
        FastAdaptMixin,
        TrainingLockMixin,
        AdaptiveLearningMixin,
        EWCMixin,
        ReplayMixin,
        IncrementalLearningMixin,
        MultimodalMixin,
        AuxiliaryLossMixin,
        BaseModule,
    ):
        def __init__(self, ...):
            self._init_quality_gate(self._cfg)
            self._init_checkpoint_rollback(self._cfg)
            ...
"""
from __future__ import annotations

import logging
import random as _random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  P0-1: 训练质量门控 Mixin
# ═══════════════════════════════════════════════════════════════

class QualityGateMixin:
    """训练质量门控 — loss 异常升高时拦截梯度更新"""

    def _init_quality_gate(self, cfg):
        g = cfg.quality_gate
        self._gate_enabled = g.enabled
        self._gate_warmup_steps = g.warmup_steps
        self._gate_window_size = g.window_size
        self._gate_threshold_ratio = g.threshold_ratio
        self._gate_consecutive_limit = g.consecutive_limit
        self._gate_consecutive_rejects = 0

    def _check_quality_gate(self, current_loss: float) -> bool:
        """检查当前 loss 是否应被质量门控阻止。返回 True 表示应跳过此步。"""
        if not self._gate_enabled:
            return False
        if self._step < self._gate_warmup_steps:
            return False
        if self._gate_consecutive_rejects >= self._gate_consecutive_limit:
            _log.warning("质量门控: 连续拒绝 %d 次已达上限，强制放行",
                         self._gate_consecutive_rejects)
            self._gate_consecutive_rejects = 0
            return False

        recent_losses = [h["total_loss"] for h in self._loss_history[-self._gate_window_size:]
                         if isinstance(h.get("total_loss"), (int, float)) and h.get("total_loss", 0) > 0]
        if len(recent_losses) < 3:
            return False

        recent_avg = sum(recent_losses) / len(recent_losses)
        threshold = recent_avg * self._gate_threshold_ratio

        if current_loss > threshold:
            _log.warning("质量门控触发: loss=%.6f > %.6f (近期均值=%.6f × %.1f)",
                         current_loss, threshold, recent_avg, self._gate_threshold_ratio)
            self._gate_consecutive_rejects += 1
            return True

        self._gate_consecutive_rejects = 0
        return False


# ═══════════════════════════════════════════════════════════════
#  P0-2: 检查点与回滚 Mixin
# ═══════════════════════════════════════════════════════════════

class CheckpointRollbackMixin:
    """参数版本管理 + 自动回滚"""

    def _init_checkpoint_rollback(self, cfg):
        cr = cfg.checkpoint_rollback
        self._checkpoint_buffer: List[Dict] = []
        self._max_checkpoints = cr.max_checkpoints
        self._auto_checkpoint_interval = cr.auto_interval
        self._auto_rollback_enabled = cr.enabled
        self._rollback_patience = cr.rollback_patience
        self._steps_without_improvement = 0
        self._best_loss_since_checkpoint = float('inf')
        self._first_checkpoint_at_step = cr.first_checkpoint_at_step

    def _save_in_memory_checkpoint(self):
        """保存内存中的参数快照（不写磁盘）"""
        sd = {}
        for name, comp in self.registry.components:
            if isinstance(comp.module, nn.Module):
                sd[name] = {k: v.detach().clone() for k, v in comp.module.state_dict().items()}
            elif hasattr(comp.module, 'state_dict'):
                try:
                    sd[name] = {k: v.detach().clone() if hasattr(v, 'detach') else v
                                for k, v in comp.module.state_dict().items()}
                except Exception as e:
                    # P543-包4b: 原裸吞 pass —— 内存快照缺失该组件，回滚时该组件权重不恢复。
                    _log.warning(
                        "[P543] 内存快照组件 state_dict 失败，回滚将不含该组件权重: name=%s err=%s",
                        name, str(e)[:120],
                    )

        opt_state = None
        if self._optimizer:
            opt_state = self._optimizer.state_dict()

        checkpoint = {
            "step": self._step,
            "loss": self._best_loss_since_checkpoint,
            "state_dicts": sd,
            "optimizer_state": opt_state,
        }
        self._checkpoint_buffer.append(checkpoint)
        if len(self._checkpoint_buffer) > self._max_checkpoints:
            self._checkpoint_buffer.pop(0)

        self._steps_without_improvement = 0
        self._best_loss_since_checkpoint = float('inf')

    def _revert_to_checkpoint(self) -> bool:
        """回滚到最新的内存检查点"""
        if not self._checkpoint_buffer:
            _log.warning("自动回滚: 无可用检查点")
            return False

        checkpoint = self._checkpoint_buffer.pop()
        _log.warning("自动回滚: 恢复到 Step %d (loss=%.6f)",
                     checkpoint["step"], checkpoint["loss"])

        for name, comp in self.registry.components:
            if name in checkpoint["state_dicts"] and isinstance(comp.module, nn.Module):
                try:
                    comp.module.load_state_dict(checkpoint["state_dicts"][name], strict=False)
                except Exception as e:
                    _log.warning("_revert_to_checkpoint 操作失败: %s", e)

        if self._optimizer and checkpoint["optimizer_state"]:
            try:
                self._optimizer.load_state_dict(checkpoint["optimizer_state"])
            except Exception as e:
                _log.warning("_revert_to_checkpoint 操作失败: %s", e)

        self._steps_without_improvement = 0
        return True

    def _check_auto_rollback(self, current_loss: float) -> bool:
        """检查是否需要自动回滚。返回 True 表示已执行回滚。"""
        if not self._auto_rollback_enabled:
            return False

        if current_loss < self._best_loss_since_checkpoint:
            self._best_loss_since_checkpoint = current_loss
            self._steps_without_improvement = 0
            return False

        self._steps_without_improvement += 1
        if self._steps_without_improvement >= self._rollback_patience:
            _log.warning("自动回滚: %d 步未改善 (best=%.6f, current=%.6f)",
                         self._steps_without_improvement,
                         self._best_loss_since_checkpoint, current_loss)
            return self._revert_to_checkpoint()

        return False


# ═══════════════════════════════════════════════════════════════
#  P1-1: 训练度量 Mixin
# ═══════════════════════════════════════════════════════════════

class TrainingMetricsMixin:
    """效果量化评估"""

    def _init_training_metrics(self, cfg):
        tm = cfg.training_metrics
        self._metrics_window = tm.window
        self._improvement_history: List[float] = []
        self._training_efficiency: float = 0.0
        self._loss_trend: str = "initializing"
        self._metrics_improving_ratio = tm.improving_ratio
        self._metrics_degrading_ratio = tm.degrading_ratio

    def _update_training_metrics(self, current_loss: float):
        """更新训练效果指标：趋势、效率、改进量"""
        if not self._loss_history:
            return

        if len(self._loss_history) >= 2:
            prev_loss = self._loss_history[-2].get("total_loss", current_loss)
            improvement = prev_loss - current_loss
            self._improvement_history.append(improvement)
            if len(self._improvement_history) > self._metrics_window:
                self._improvement_history.pop(0)

        if len(self._improvement_history) >= 5:
            self._training_efficiency = sum(self._improvement_history[-20:]) / min(20, len(self._improvement_history))

        if len(self._loss_history) >= self._metrics_window:
            first_half = [h["total_loss"] for h in self._loss_history[-self._metrics_window:
                           -self._metrics_window // 2] if h.get("total_loss", 0) > 0]
            second_half = [h["total_loss"] for h in self._loss_history[-self._metrics_window // 2:]
                           if h.get("total_loss", 0) > 0]
            if first_half and second_half:
                avg_first = sum(first_half) / len(first_half)
                avg_second = sum(second_half) / len(second_half)
                ratio = avg_second / avg_first if avg_first > 0 else 1.0
                if ratio < self._metrics_improving_ratio:
                    self._loss_trend = "improving"
                elif ratio > self._metrics_degrading_ratio:
                    self._loss_trend = "degrading"
                else:
                    self._loss_trend = "stable"

    def get_training_report(self) -> Dict[str, Any]:
        """生成训练效果量化报告"""
        recent_losses = [h.get("total_loss", 0) for h in self._loss_history[-100:]
                         if isinstance(h.get("total_loss"), (int, float))]
        return {
            "step": self._step,
            "best_loss": self._best_loss,
            "loss_trend": self._loss_trend,
            "training_efficiency": round(self._training_efficiency, 8),
            "loss_recent_avg": round(sum(recent_losses) / len(recent_losses), 6) if recent_losses else 0,
            "loss_recent_min": round(min(recent_losses), 6) if recent_losses else 0,
            "loss_recent_max": round(max(recent_losses), 6) if recent_losses else 0,
            "loss_recent_std": round(
                (sum((l - sum(recent_losses)/len(recent_losses))**2 for l in recent_losses) / len(recent_losses))**0.5, 6
            ) if len(recent_losses) > 1 else 0,
            "total_steps": self._step,
            "total_updates": self._step - sum(1 for h in self._loss_history if h.get("skipped", False)),
            "skipped_steps": sum(1 for h in self._loss_history if h.get("skipped", False)),
            "gate_rejects": self._gate_consecutive_rejects,
            "rollback_count": sum(1 for h in self._loss_history if h.get("reason") == "rollback"),
            "checkpoints_stored": len(self._checkpoint_buffer),
            "adaptive_lr_enabled": self._adaptive_lr_enabled,
            "improvement_20avg": round(sum(self._improvement_history[-20:]) / min(20, len(self._improvement_history)), 8)
                if self._improvement_history else 0,
        }


# ═══════════════════════════════════════════════════════════════
#  P1-2: 快速适应 Mixin
# ═══════════════════════════════════════════════════════════════

class FastAdaptMixin:
    """推理时轻量适配（快速适应模式）"""

    def _init_fast_adapt(self, cfg):
        fa = cfg.fast_adapt
        self._fast_adapt_enabled = fa.enabled
        self._fast_adapt_lr_multiplier = fa.lr_multiplier
        self._fast_adapt_steps = fa.steps
        self._fast_adapt_active = False
        self._fast_adapt_step_count = 0
        self._fast_adapt_trigger_loss_ratio = fa.trigger_loss_ratio
        self._fast_adapt_trigger_min_steps = fa.trigger_min_steps
        self._fast_adapt_trigger_window = fa.trigger_window

    def enable_fast_adapt(self, steps: Optional[int] = None, lr_mult: Optional[float] = None):
        """启用快速适应模式"""
        self._fast_adapt_active = True
        self._fast_adapt_step_count = 0
        if steps is not None:
            self._fast_adapt_steps = steps
        if lr_mult is not None:
            self._fast_adapt_lr_multiplier = lr_mult
        _log.info("快速适应模式启用: %d 步, LR×%.1f",
                  self._fast_adapt_steps, self._fast_adapt_lr_multiplier)

    def disable_fast_adapt(self):
        """退出快速适应模式"""
        self._fast_adapt_active = False
        self._fast_adapt_step_count = 0
        _log.info("快速适应模式退出")

    def _check_fast_adapt_trigger(self, current_loss: float):
        """检查是否需要自动触发快速适应（配置驱动）"""
        if not self._fast_adapt_enabled or self._fast_adapt_active:
            return
        if self._step < self._fast_adapt_trigger_min_steps:
            return

        window = self._fast_adapt_trigger_window
        recent = [h["total_loss"] for h in self._loss_history[-window:]
                  if isinstance(h.get("total_loss"), (int, float)) and h.get("total_loss", 0) > 0]
        if len(recent) < max(5, window // 2):
            return

        baseline = sum(recent) / len(recent)
        if current_loss > baseline * self._fast_adapt_trigger_loss_ratio:
            _log.warning("快速适应触发: loss=%.6f > baseline=%.6f×%.1f",
                         current_loss, baseline, self._fast_adapt_trigger_loss_ratio)
            self.enable_fast_adapt()

    def _apply_fast_adapt_lr(self):
        """快速适应模式下临时提升学习率"""
        if not self._fast_adapt_active or self._optimizer is None:
            return
        for pg in self._optimizer.param_groups:
            if "original_lr" not in pg:
                pg["original_lr"] = pg["lr"]
            pg["lr"] = pg["original_lr"] * self._fast_adapt_lr_multiplier

    def _restore_normal_lr(self):
        """恢复常规学习率"""
        if self._optimizer is None:
            return
        for pg in self._optimizer.param_groups:
            if "original_lr" in pg:
                pg["lr"] = pg.pop("original_lr")

    def _update_fast_adapt(self):
        """更新快速适应状态（每步调用）"""
        if not self._fast_adapt_active:
            return
        self._fast_adapt_step_count += 1
        if self._fast_adapt_step_count >= self._fast_adapt_steps:
            self.disable_fast_adapt()


# ═══════════════════════════════════════════════════════════════
#  P1-3: 训练锁 Mixin
# ═══════════════════════════════════════════════════════════════

class TrainingLockMixin:
    """训练-推理资源隔离"""

    def _init_training_lock(self, cfg):
        tl = cfg.training_lock
        self._training_lock = False
        self._max_training_wait_s = tl.max_wait_s
        self._async_training_enabled = False

    def acquire_training_lock(self, timeout_s: Optional[float] = None) -> bool:
        """获取训练锁"""
        if self._training_lock:
            return False
        self._training_lock = True
        return True

    def release_training_lock(self):
        """释放训练锁"""
        self._training_lock = False

    @property
    def is_training(self) -> bool:
        return self._training_lock


# ═══════════════════════════════════════════════════════════════
#  P1-4: 自适应学习率 Mixin
# ═══════════════════════════════════════════════════════════════

class AdaptiveLearningMixin:
    """服务级学习策略 — 自适应 LR + 动态跳步"""

    def _init_adaptive_learning(self, cfg):
        al = cfg.adaptive_learning
        self._adaptive_lr_enabled = al.enabled
        self._lr_boost_factor = al.lr_boost_factor
        self._lr_reduce_factor = al.lr_reduce_factor
        self._lr_boost_threshold = al.boost_threshold
        self._lr_degrade_threshold = al.degrade_threshold
        self._skip_training_threshold = al.skip_threshold
        self._skip_counter = 0
        self._skip_max = al.skip_max
        self._scheduler_T0_min = al.scheduler_T0_min
        self._scheduler_T0_max = al.scheduler_T0_max
        self._scheduler_T0_step = al.scheduler_T0_step
        self._scheduler_T0_recover = al.scheduler_T0_recover

    def _should_skip_training(self, current_loss: float) -> bool:
        """判断是否应跳过此步训练"""
        if not self._adaptive_lr_enabled:
            return False
        if self._step < 10:
            return False
        if self._skip_counter >= self._skip_max:
            self._skip_counter = 0
            return False

        recent = [h["total_loss"] for h in self._loss_history[-5:]
                  if isinstance(h.get("total_loss"), (int, float)) and h.get("total_loss", 0) > 0]
        if len(recent) < 3:
            return False

        avg_recent = sum(recent) / len(recent)
        delta = abs(current_loss - avg_recent) / avg_recent if avg_recent > 0 else 1.0

        if delta < self._skip_training_threshold:
            self._skip_counter += 1
            return True

        self._skip_counter = 0
        return False

    def _adapt_learning_rate(self, current_loss: float):
        """根据 loss 趋势自适应调整学习率（配置驱动）"""
        if not self._adaptive_lr_enabled or self._optimizer is None:
            return
        if self._step < self._gate_warmup_steps:
            return

        recent = [h["total_loss"] for h in self._loss_history[-10:]
                  if isinstance(h.get("total_loss"), (int, float)) and h.get("total_loss", 0) > 0]
        if len(recent) < 5:
            return

        avg_recent = sum(recent) / len(recent)

        if current_loss < avg_recent * self._lr_boost_threshold:
            if self._scheduler and hasattr(self._scheduler, 'T_0'):
                self._scheduler.T_0 = max(self._scheduler_T0_min,
                                          self._scheduler.T_0 - self._scheduler_T0_step)
        elif current_loss > avg_recent * self._lr_degrade_threshold:
            if self._scheduler and hasattr(self._scheduler, 'T_0'):
                self._scheduler.T_0 = min(self._scheduler_T0_max,
                                          self._scheduler.T_0 + self._scheduler_T0_recover)


# ═══════════════════════════════════════════════════════════════
#  P2-1: EWC Mixin
# ═══════════════════════════════════════════════════════════════

class EWCMixin:
    """EWC 灾难性遗忘防护"""

    def _init_ewc(self, cfg):
        ew = cfg.ewc
        self._ewc_enabled = ew.enabled
        self._ewc_lambda = ew.lambda_
        self._ewc_fisher: Dict[str, torch.Tensor] = {}
        self._ewc_optimal_params: Dict[str, torch.Tensor] = {}
        self._ewc_samples_collected = 0
        self._ewc_sample_interval = ew.sample_interval
        self._ewc_fisher_clamp_min = ew.fisher_clamp_min

    def _collect_ewc_fisher(self):
        """收集 Fisher 信息矩阵"""
        if not self._ewc_enabled:
            return

        self._ewc_fisher.clear()
        self._ewc_optimal_params.clear()

        for name, comp in self.registry.components:
            if not isinstance(comp.module, nn.Module):
                continue
            for pname, param in comp.module.named_parameters():
                if not param.requires_grad:
                    continue
                full_name = f"{name}.{pname}"
                self._ewc_optimal_params[full_name] = param.detach().clone()
                _p = param.detach()
                # [P875-5] complex 参数（Hilbert/量子类）不支持 clamp：Fisher 用模平方（实数）
                _fisher = (_p.abs() ** 2) if torch.is_complex(_p) else (_p ** 2)
                self._ewc_fisher[full_name] = _fisher.clamp(min=self._ewc_fisher_clamp_min)

        self._ewc_samples_collected += 1
        _log.debug("EWC Fisher 收集完成 (%d 个参数，第 %d 次)",
                   len(self._ewc_fisher), self._ewc_samples_collected)

    def _compute_ewc_loss(self) -> torch.Tensor:
        """计算 EWC 正则化损失"""
        if not self._ewc_enabled or not self._ewc_fisher:
            return torch.tensor(0.0, device=self.device)

        ewc_loss = torch.tensor(0.0, device=self.device)
        count = 0

        for name, comp in self.registry.components:
            if not isinstance(comp.module, nn.Module):
                continue
            for pname, param in comp.module.named_parameters():
                if not param.requires_grad:
                    continue
                full_name = f"{name}.{pname}"
                if full_name not in self._ewc_fisher or full_name not in self._ewc_optimal_params:
                    continue

                fisher = self._ewc_fisher[full_name]
                optimal = self._ewc_optimal_params[full_name]
                # [P875-5] complex 参数同样用模平方（实数）防 complex 运算
                _diff = param - optimal
                _diff_sq = (_diff.abs() ** 2) if torch.is_complex(_diff) else (_diff ** 2)
                ewc_loss = ewc_loss + (fisher * _diff_sq).sum()
                count += 1

        if count > 0:
            ewc_loss = ewc_loss * (self._ewc_lambda / 2.0)

        # [P875-6] EWC 有限性保护：异常（NaN/Inf/超大）EWC 不参与总 loss——
        # 复数/漂移组件（热切换、未收敛初始化）产生的极端正则值会毁权重；
        # 异常即视为本次无 EWC 约束（禁假：异常分量不冒充真实正则需求）。
        try:
            import math as _m
            _ev = float(ewc_loss.item())
            if not _m.isfinite(_ev) or _ev >= 1000.0:
                _log.warning("EWC loss 异常=%s——按 0 处理（防权重污染，P875-6 有限性保护）", _ev)
                return torch.tensor(0.0, device=self.device)
        except Exception:
            return torch.tensor(0.0, device=self.device)

        return ewc_loss


# ═══════════════════════════════════════════════════════════════
#  P2-2: 回放缓冲区 Mixin
# ═══════════════════════════════════════════════════════════════

class ReplayMixin:
    """数据回放缓冲区"""

    def _init_replay(self, cfg):
        rp = cfg.replay
        self._replay_enabled = rp.enabled
        self._replay_buffer: List[Dict] = []
        self._replay_capacity = rp.capacity
        self._replay_batch_size = rp.batch_size
        self._replay_interval = rp.interval
        self._replay_weight = rp.weight
        self._replay_high_loss_ratio = rp.high_loss_ratio

    def store_experience(self, sensory: np.ndarray, text_tokens: torch.Tensor,
                         loss: float, coherence: float = 0.5):
        """存储训练经验到回放缓冲区"""
        if not self._replay_enabled:
            return

        entry = {
            "sensory": sensory.copy() if hasattr(sensory, 'copy') else sensory,
            "text_tokens": text_tokens.detach().clone() if isinstance(text_tokens, torch.Tensor) else text_tokens,
            "loss": loss,
            "coherence": coherence,
        }
        self._replay_buffer.append(entry)
        if len(self._replay_buffer) > self._replay_capacity:
            self._replay_buffer.pop(0)

    def _sample_replay_batch(self) -> Optional[List[Dict]]:
        """从缓冲区采样一批经验进行回放"""
        if not self._replay_enabled or len(self._replay_buffer) < self._replay_batch_size:
            return None

        sorted_buffer = sorted(self._replay_buffer, key=lambda e: e.get("loss", 0), reverse=True)
        sample_size = min(self._replay_batch_size, len(sorted_buffer))

        n_high = int(sample_size * self._replay_high_loss_ratio)
        n_random = sample_size - n_high

        high_loss_samples = sorted_buffer[:n_high]
        random_samples = _random.sample(sorted_buffer[n_high:], n_random) if n_random > 0 and len(sorted_buffer) > n_high else []
        return high_loss_samples + random_samples

    def _compute_replay_loss(self) -> torch.Tensor:
        """在回放数据上计算损失"""
        if not self._replay_enabled:
            return torch.tensor(0.0, device=self.device)

        batch = self._sample_replay_batch()
        if batch is None:
            return torch.tensor(0.0, device=self.device)

        total_replay_loss = torch.tensor(0.0, device=self.device)
        count = 0

        for exp in batch:
            try:
                sensory = exp["sensory"]
                text_tokens = exp["text_tokens"]
                if isinstance(text_tokens, torch.Tensor):
                    text_tokens = text_tokens.to(self.device)
                else:
                    text_tokens = torch.tensor(text_tokens, device=self.device)

                outputs = self.unified_forward(sensory, text_tokens)
                lm_loss = outputs.get("lm_loss", torch.tensor(0.0, device=self.device))
                total_replay_loss = total_replay_loss + lm_loss
                count += 1
            except Exception as e:
                _log.warning("_compute_replay_loss 操作失败: %s", e)

        if count > 0:
            return total_replay_loss / count * self._replay_weight

        return torch.tensor(0.0, device=self.device)


# ═══════════════════════════════════════════════════════════════
#  P2-3: 增量学习 Mixin
# ═══════════════════════════════════════════════════════════════

class IncrementalLearningMixin:
    """增量学习评估（任务边界检测）"""

    def _init_incremental_learning(self, cfg):
        il = cfg.incremental_learning
        self._incremental_eval_enabled = il.enabled
        self._task_boundary_detected = False
        self._task_count = 1
        self._task_boundary_threshold = il.task_boundary_threshold
        self._loss_distribution: List[float] = []
        self._distribution_window = il.distribution_window
        self._drift_detected_at_step: List[int] = []
        self._per_task_metrics: List[Dict] = []

    def _detect_task_boundary(self, current_loss: float):
        """检测任务边界 — 通过 loss 分布漂移识别新任务"""
        if not self._incremental_eval_enabled:
            return

        self._loss_distribution.append(current_loss)
        if len(self._loss_distribution) > self._distribution_window:
            self._loss_distribution.pop(0)

        if len(self._loss_distribution) < 30:
            return

        recent = self._loss_distribution[-20:]
        older = self._loss_distribution[-40:-20]

        if len(recent) < 10 or len(older) < 10:
            return

        recent_mean = sum(recent) / len(recent)
        recent_std = (sum((l - recent_mean)**2 for l in recent) / len(recent)) ** 0.5
        older_mean = sum(older) / len(older)

        if recent_std < 1e-8:
            return

        z_score = abs(recent_mean - older_mean) / recent_std
        if z_score > self._task_boundary_threshold:
            self._task_boundary_detected = True
            self._task_count += 1
            self._drift_detected_at_step.append(self._step)

            self._per_task_metrics.append({
                "task_id": self._task_count,
                "detected_at_step": self._step,
                "loss_before_drift": older_mean,
                "loss_after_drift": recent_mean,
                "z_score": round(z_score, 4),
            })

            _log.warning("任务边界检测: Step %d (任务 #%d), z=%.2f, loss %.6f→%.6f",
                         self._step, self._task_count, z_score, older_mean, recent_mean)

            self._loss_distribution = self._loss_distribution[-20:]
            if self._fast_adapt_enabled:
                self.enable_fast_adapt()

    def get_incremental_report(self) -> Dict[str, Any]:
        """获取增量学习评估报告"""
        return {
            "task_count": self._task_count,
            "drift_detected_at_steps": self._drift_detected_at_step,
            "boundary_detected": self._task_boundary_detected,
            "per_task_metrics": self._per_task_metrics,
            "distribution_samples": len(self._loss_distribution),
        }


# ═══════════════════════════════════════════════════════════════
#  P2-4: 多模态协同 Mixin
# ═══════════════════════════════════════════════════════════════

class MultimodalMixin:
    """多模态协同训练 — 动态权重平衡 + 跨模态一致性"""

    def _init_multimodal(self, cfg):
        mm = cfg.multimodal
        self._multimodal_enabled = mm.enabled
        self._modality_losses: Dict[str, List[float]] = {
            "language": [], "vision": [], "audio": [], "touch": [], "cross_modal": []
        }
        self._modality_weights: Dict[str, float] = dict(mm.modality_weights or {
            "language": 1.0, "vision": 1.0, "audio": 1.0, "touch": 1.0})
        # [P872] None 防御：unified_training.yaml 无 multimodal 段时 MultimodalConfig 默认全 None，
        # dict(None) 崩溃 → 训练桥懒加载编排器失败 'NoneType' object is not iterable → 真实数据集进不了训练。
        self._modality_weight_window = mm.weight_window or 20
        self._cross_modal_consistency_weight = mm.consistency_weight or 0.1
        self._modality_balance_target = mm.balance_target
        self._modality_grad_norms: Dict[str, float] = {}

    def report_modality_loss(self, modality: str, loss: float):
        """外部报告各模态损失"""
        if not self._multimodal_enabled:
            return
        if modality in self._modality_losses:
            self._modality_losses[modality].append(loss)
            if len(self._modality_losses[modality]) > self._modality_weight_window:
                self._modality_losses[modality].pop(0)

    def _update_modality_weights(self):
        """动态调整模态权重：学习快的模态降权"""
        if not self._multimodal_enabled:
            return
        if self._step < self._modality_weight_window:
            return

        improvements = {}
        for modality, losses in self._modality_losses.items():
            if modality == "cross_modal" or len(losses) < 10:
                continue
            first_half = losses[:len(losses)//2]
            second_half = losses[len(losses)//2:]
            if not first_half or not second_half:
                continue
            avg_first = sum(first_half) / len(first_half)
            avg_second = sum(second_half) / len(second_half)
            improvements[modality] = (avg_first - avg_second) / avg_first if avg_first > 0 else 0

        if len(improvements) < 2:
            return

        avg_improvement = sum(improvements.values()) / len(improvements)

        for modality, impr in improvements.items():
            if avg_improvement > 0:
                ratio = impr / avg_improvement
                adjustment = 1.0 / max(ratio, 0.1)
                self._modality_weights[modality] *= max(0.1, min(5.0, adjustment))

        total = sum(self._modality_weights.values())
        if total > 0:
            for m in self._modality_weights:
                self._modality_weights[m] /= total

    def _compute_cross_modal_consistency(self) -> float:
        """计算跨模态一致性指标"""
        if not self._multimodal_enabled:
            return 1.0

        active_modalities = []
        for m, losses in self._modality_losses.items():
            if m == "cross_modal" or len(losses) < 5:
                continue
            active_modalities.append(losses[-1])

        if len(active_modalities) < 2:
            return 1.0

        mean_loss = sum(active_modalities) / len(active_modalities)
        if mean_loss < 1e-8:
            return 1.0

        std_loss = (sum((l - mean_loss)**2 for l in active_modalities) / len(active_modalities)) ** 0.5
        cv = std_loss / mean_loss
        consistency = max(0.0, 1.0 - cv)
        return round(consistency, 4)

    def get_multimodal_report(self) -> Dict[str, Any]:
        """获取多模态协同训练报告"""
        modality_stats = {}
        for m, losses in self._modality_losses.items():
            if m == "cross_modal":
                continue
            if losses:
                modality_stats[m] = {
                    "recent_avg": round(sum(losses[-10:]) / len(losses[-10:]), 6),
                    "count": len(losses),
                    "weight": round(self._modality_weights.get(m, 0), 4),
                }

        return {
            "enabled": self._multimodal_enabled,
            "consistency": self._compute_cross_modal_consistency(),
            "modality_weights": dict(self._modality_weights),
            "modality_stats": modality_stats,
            "grad_norms": dict(self._modality_grad_norms),
        }


# ═══════════════════════════════════════════════════════════════
#  辅助损失 Mixin
# ═══════════════════════════════════════════════════════════════

class AuxiliaryLossMixin:
    """辅助损失计算 — 让所有 nn.Module 组件参与训练"""

    def _init_auxiliary_loss(self, cfg):
        pass  # 配置值直接从 self._cfg 读取

    def _compute_component_loss(self, name: str, module: nn.Module,
                                 batch_size: int = 4) -> Optional[torch.Tensor]:
        """为单个组件计算自监督辅助损失（配置驱动）"""
        # [P876] v3.7 数据真实性：默认禁止随机噪声冒充真实输入（禁假 L6）
        if not bool(getattr(self._cfg.auxiliary_loss, "random_input_enabled", False)):
            return None
        input_shape = self._cfg.auxiliary_loss.component_input_dims.get(name)
        if input_shape is None:
            return None
        _max = float(getattr(self._cfg.auxiliary_loss, "max_component_loss", 100.0))

        actual_shape = list(input_shape)

        try:
            x = torch.randn(*actual_shape, device=self.device)
            output = module(x)

            if isinstance(output, tuple):
                losses = []
                for o in output:
                    if isinstance(o, torch.Tensor) and o.requires_grad:
                        losses.append(o.pow(2).mean())
                if losses:
                    return torch.stack(losses).mean().clamp(max=_max)
                return None

            if isinstance(output, torch.Tensor) and output.requires_grad:
                l2_loss = output.pow(2).mean()
                if output.numel() > 1:
                    var_loss = -output.var(dim=0).mean().clamp(max=0) * 0.1
                else:
                    var_loss = torch.tensor(0.0, device=self.device)
                return (l2_loss + var_loss).clamp(max=_max)

            return None

        except Exception as e:
            _log.debug("TAG-UO-AUX %s: %s", name, str(e)[:80])
            return None

    def _compute_auxiliary_losses(self, components_to_skip: Optional[set] = None
                                   ) -> Dict[str, torch.Tensor]:
        """遍历所有注册的 nn.Module 组件，计算辅助损失"""
        if components_to_skip is None:
            components_to_skip = set(self._cfg.auxiliary_loss.components_to_skip)
        losses = {}

        for name, comp in self.registry.components:
            module = comp.module
            if name in components_to_skip:
                continue
            if not isinstance(module, nn.Module):
                continue

            try:
                aux_loss = self._compute_component_loss(name, module)
                if aux_loss is not None:
                    losses[name] = aux_loss
            except RuntimeError as e:
                _log.debug("TAG-UO-AUX-RT %s: %s", name, str(e)[:80])
            except Exception as e:
                _log.debug("TAG-UO-AUX %s: %s", name, str(e)[:80])

        return losses
