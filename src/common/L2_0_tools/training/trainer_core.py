"""
统一训练器核心 — 组件初始化、验证、检查点管理

通过 Mixin 继承组合前向传播与训练循环逻辑:
  - ForwardModelMixin: _lm_forward_hidden, _lm_forward, _get_lstm_hidden, 认知状态同步
  - TrainingLoopMixin: train_epoch, train_on_chunk, contrastive_pretrain_embeddings, train_sensory_epoch
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L2_0_tools.exception_handler import ExceptionHandler
from common.L2_0_tools.training.loss_computer import LossComputer
try:
    from common.L4_0_engines.infra.integration.integration_manager import IntegrationManager
except ImportError:
    class IntegrationManager:  # type: ignore
        """Fallback: L4 IntegrationManager 不可用时的空实现"""
        def __init__(self, device: str = "cpu"):
            self.device = device
            self._components = {}
        def register(self, name, component): self._components[name] = component
        def get(self, name): return self._components.get(name)
        def has(self, name): return name in self._components
        def list_registered(self): return list(self._components.keys())
        def set_finetune_engine(self, *a, **kw): pass
        def set_consciousness_bridge(self, *a, **kw): pass
        def set_triple_verifier(self, *a, **kw): pass
        def set_iit_system(self, *a, **kw): pass
        def set_moe(self, *a, **kw): pass
        def set_sparse_attn(self, *a, **kw): pass
        def set_world_model_bridge(self, *a, **kw): pass
        def set_meta_modulator(self, *a, **kw): pass
        def set_energy_model(self, *a, **kw): pass
        def set_active_learning(self, *a, **kw): pass
        def set_visual_sensory_provider(self, *a, **kw): pass
        def set_info_geo_optimizer(self, *a, **kw): pass
        def set_causal_discovery(self, *a, **kw): pass
        def set_training_pipeline_controller(self, *a, **kw): pass
from common.L4_0_engines.infra.training.optimizer_manager import OptimizerManager
from common.L2_0_tools.modeling.weights.core.exporter import WeightExporter
from common.L1_0_definitions.config.trainer_config import (
    BatchItem, EpochResult, TrainingHistory,
)
from common.L2_0_tools.training.trainer.data_pipeline import DataPipeline
from common.L2_0_tools.training.trainer_forward_mixin import ForwardModelMixin
from common.L3_0_base.mixins.trainer.loop.mixin import TrainingLoopMixin

_logger = logging.getLogger("UnifiedTrainer")


class UnifiedSingularTrainer(ForwardModelMixin, TrainingLoopMixin):
    """统一训练器核心实现。

    (P37 审计：此训练器为底层实现，由 WholeBrainTrainer 统一调用。不应直接实例化。)
    """

    def __init__(self, model: nn.Module, tokenizer, data_pipeline: DataPipeline,
                 lr: float = 0.001, weight_decay: float = 1e-5,
                 warmup_steps: int = 100, patience: int = 10,
                 device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.data_pipeline = data_pipeline
        self.device = device

        self._eh = ExceptionHandler.skip_on_error(_logger, "UnifiedTrainer")

        self._loss_computer = LossComputer(
            device=device,
            contrastive_temperature=0.07,
        )
        self._integrator = IntegrationManager(device=device)
        self._opt_manager = OptimizerManager(
            model=model, lr=lr, weight_decay=weight_decay,
            warmup_steps=warmup_steps, device=device,
        )
        self._weight_exporter = WeightExporter(device=device)

        self.optimizer = self._opt_manager.optimizer
        self.scheduler = self._opt_manager.scheduler
        self._warmup_steps = warmup_steps
        self._current_step = 0
        self._patience = patience
        self.history = TrainingHistory()
        self.lm_criterion = nn.CrossEntropyLoss(
            ignore_index=tokenizer.pad_token_id)
        self.recon_criterion = nn.MSELoss()
        self.contrastive_temperature = 0.07
        self._meta_tick_interval = 10

        d_model = 128
        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, tokenizer.vocab_size),
        ).to(self.device)

        self.finetune_engine = None
        self._consciousness_bridge: Any = None
        self._triple_verifier: Any = None
        self._iit_system: Any = None
        self._moe: Any = None
        self._sparse_attn: Any = None
        self._training_pipeline_controller: Any = None
        self._world_model_bridge: Any = None
        self._meta_modulator = None
        self._energy_model: Any = None
        self._active_learning: Any = None
        self._visual_sensory_provider: Any = None
        self._info_geo_optimizer: Any = None
        self._causal_discovery: Any = None
        self._triple_passed_count = 0
        self._triple_failed_count = 0
        self._meta_overlay_alpha = None

        self._eh.safe_execute(lambda: self.model.to(self.device))

    def set_finetune_engine(self, engine):
        self.finetune_engine = engine
        self._integrator.set_finetune_engine(engine)

    def set_consciousness_bridge(self, bridge):
        self._consciousness_bridge = bridge
        self._integrator.set_consciousness_bridge(bridge)
        if self._training_pipeline_controller is not None:
            self._training_pipeline_controller.attach_bridge(bridge)

    def set_triple_verifier(self, verifier):
        self._triple_verifier = verifier
        self._integrator.set_triple_verifier(verifier)

    def set_iit_system(self, iit_system):
        self._iit_system = iit_system
        self._integrator.set_iit_system(iit_system)

    def set_moe(self, moe):
        self._moe = moe
        self._integrator.set_moe(moe)

    def set_sparse_attention(self, sparse_attn):
        self._sparse_attn = sparse_attn
        self._integrator.set_sparse_attention(sparse_attn)

    def set_visual_sensory_provider(self, provider):
        self._visual_sensory_provider = provider
        self._integrator.set_visual_sensory_provider(provider)

    def set_world_model_bridge(self, bridge):
        self._world_model_bridge = bridge
        self._integrator.set_world_model_bridge(bridge)

    def set_meta_modulator(self, modulator):
        self._meta_modulator = modulator
        self._integrator.set_meta_modulator(modulator)

    def set_info_geo_optimizer(self, info_geo):
        self._info_geo_optimizer = info_geo
        self._integrator.set_info_geo_optimizer(info_geo)

    def set_energy_model(self, energy_model):
        self._energy_model = energy_model
        self._integrator.set_energy_model(energy_model)

    def set_active_learning(self, al_system):
        self._active_learning = al_system
        self._integrator.set_active_learning(al_system)

    def set_causal_discovery(self, causal):
        self._causal_discovery = causal
        self._integrator.set_causal_discovery(causal)

    def set_training_pipeline_controller(self, controller):
        self._training_pipeline_controller = controller
        self._integrator.set_training_pipeline_controller(controller)
        controller.attach_trainer(self)
        if self._consciousness_bridge is not None:
            controller.attach_bridge(self._consciousness_bridge)

    def _compute_contrastive_loss(self, lstm_out: torch.Tensor,
                                    token_ids: torch.Tensor) -> torch.Tensor:
        return self._loss_computer.compute_contrastive_loss(
            self.model.embedding, lstm_out, token_ids)

    def _compute_reconstruction_loss(self, lstm_out: torch.Tensor,
                                       token_ids: torch.Tensor) -> torch.Tensor:
        return self._loss_computer.compute_reconstruction_loss(
            self.reconstruction_head, lstm_out, token_ids)

    def _memory_weight(self, items: List[BatchItem]) -> List[float]:
        return self._loss_computer.memory_weight([it.text for it in items])

    def _token_contrastive_loss(self, tok_ids: torch.Tensor) -> torch.Tensor:
        return self._loss_computer.compute_token_contrastive_loss(
            self.model.embedding, tok_ids, self.tokenizer.pad_token_id)

    def _compute_pairwise_contrastive(self, tok_a: torch.Tensor,
                                       tok_b: torch.Tensor) -> torch.Tensor:
        return self._loss_computer.compute_pairwise_contrastive(
            self.model.embedding, tok_a, tok_b)

    def validate(self, val_items: List[BatchItem]) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total_tokens = 0

        with torch.no_grad():
            for start in range(0, len(val_items), self.data_pipeline._batch_size):
                items = val_items[start:start + self.data_pipeline._batch_size]
                token_ids, targets, _ = self.data_pipeline.get_batch(items)
                token_ids = token_ids.to(self.device)
                targets = targets.to(self.device)

                logits, _ = self._lm_forward(token_ids)
                loss = self.lm_criterion(logits, targets.reshape(-1))
                total_loss += loss.item()

                preds = logits.argmax(dim=-1)
                mask = targets.reshape(-1) != self.tokenizer.pad_token_id
                correct += (preds == targets.reshape(-1))[mask].sum().item()
                total_tokens += mask.sum().item()

        avg_loss = total_loss / max(1, len(val_items) // self.data_pipeline._batch_size + 1)
        accuracy = correct / max(total_tokens, 1)
        return avg_loss, accuracy

    def should_stop(self) -> bool:
        return self.history.should_stop(self._patience)

    @property
    def best_val_loss(self) -> float:
        return self.history.best_val_loss

    @property
    def current_step(self) -> int:
        return self._current_step

    def export_npy_weights(self, epoch: int):
        self._weight_exporter.export_npy_weights(
            self.model, epoch, self._current_step, self.history)

    def save_checkpoint(self, path: str):
        self._weight_exporter.save_checkpoint(
            path, self.model, self.reconstruction_head,
            self._opt_manager, self.history,
            self._loss_computer._token_freq)

    @staticmethod
    def _epoch_result_from_checkpoint(raw: Dict[str, Any]) -> EpochResult:
        return WeightExporter._epoch_result_from_checkpoint(raw)

    @staticmethod
    def _compatible_state_dict(
        ckpt_sd: Dict[str, torch.Tensor],
        target_sd: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return WeightExporter._compatible_state_dict(ckpt_sd, target_sd)

    def _optimizer_state_compatible(self, ckpt_opt_sd: Dict) -> bool:
        return self._opt_manager.is_compatible(ckpt_opt_sd)

    def load_checkpoint(self, path: str) -> bool:
        return self._weight_exporter.load_checkpoint(
            path, self.model, self.reconstruction_head,
            self._opt_manager, self.history,
            self._loss_computer._token_freq)

    def get_embedding_matrix(self) -> np.ndarray:
        return self._weight_exporter.get_embedding_matrix(self.model)


def evaluate_model(trainer: UnifiedSingularTrainer) -> Dict[str, Any]:
    if trainer.data_pipeline._split is None:
        return {"error": "no split"}
    test_items = trainer.data_pipeline._split.test
    val_loss, val_acc = trainer.validate(test_items)

    return {
        "test_loss": round(val_loss, 4),
        "test_accuracy": round(val_acc, 4),
        "perplexity": round(np.exp(val_loss), 2),
        "epochs_trained": len(trainer.history.epochs),
        "best_val_loss": round(trainer.history.best_val_loss, 4),
        "vocab_size": trainer.tokenizer.vocab_size,
    }
