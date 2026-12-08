"""
训练循环编排 Mixin

包含完整的训练循环逻辑：单 epoch 训练、分块训练、
对比预训练、感知训练等方法。作为 Mixin 被 UnifiedSingularTrainer 继承。
"""
from common.L3_0_base import BaseModule
import logging
import time
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from common.L1_0_definitions.config.trainer_config import EpochResult, BatchItem

_logger = logging.getLogger("UnifiedTrainer")


class TrainingLoopMixin(BaseModule):
    """训练循环方法集 — epoch 训练、分块训练、预训练"""

    model: Any
    device: Any
    tokenizer: Any
    data_pipeline: Any
    reconstruction_head: nn.Module
    optimizer: Any
    scheduler: Any
    lm_criterion: Any
    recon_criterion: Any
    history: Any
    _eh: Any
    _consciousness_bridge: Any
    _training_pipeline_controller: Any
    _meta_modulator: Any
    _integrator: Any
    _loss_computer: Any
    _opt_manager: Any
    _weight_exporter: Any
    _current_step: int
    _warmup_steps: int
    _patience: int
    _meta_tick_interval: int
    _info_geo_optimizer: Any
    _world_model_bridge: Any
    _triple_passed_count: int
    _triple_failed_count: int
    _meta_overlay_alpha: Any

    def _lm_forward_hidden(self, token_ids: torch.Tensor, sensory_context=None):
        raise NotImplementedError

    def _sync_cognitive_state(self, coherence: float, entropy: float, purity: float) -> None:
        raise NotImplementedError

    def _compute_convergence_impl(self, coherence: float, entropy: float, purity: float) -> torch.Tensor:
        raise NotImplementedError

    def _compute_contrastive_loss(self, lstm_out: torch.Tensor,
                                    token_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _compute_reconstruction_loss(self, lstm_out: torch.Tensor,
                                       token_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _memory_weight(self, items: List[BatchItem]) -> List[float]:
        raise NotImplementedError

    def train_epoch(self) -> EpochResult:

        import warnings as _w; _w.warn(f"[P360] train_epoch() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        return self._train_epoch_whole_brain()

    def _train_epoch_whole_brain(self) -> EpochResult:
        if self.data_pipeline._split is None:
            self.data_pipeline.split()
        self.data_pipeline.tokenize_all()

        uniform_len = max(
            len(it.token_ids) for it in self.data_pipeline._split.train
        ) if self.data_pipeline._split.train else 16
        uniform_len = min(uniform_len, self.data_pipeline._max_seq_len)
        uniform_len = max(uniform_len, 8)
        self.data_pipeline.pad_all_items(uniform_len)

        t0 = time.perf_counter()
        self.model.train()
        self.reconstruction_head.train()
        split = self.data_pipeline._split
        epoch = len(self.history.epochs) + 1

        total_lm = 0.0
        total_contrast = 0.0
        total_recon = 0.0
        total_combined = 0.0
        n_batches = 0

        rng = np.random.default_rng(42 + epoch)
        train_indices = rng.permutation(len(split.train))

        B = self.data_pipeline._batch_size
        for start in range(0, len(split.train), B):
            batch_idx_list = train_indices[start:start + B].tolist()
            items = [split.train[i] for i in batch_idx_list]
            token_ids, targets, _ = self.data_pipeline.get_batch(items)
            token_ids = token_ids.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            sensory_vec = None
            coherence = entropy = purity = 0.5
            if self._consciousness_bridge is not None:
                def _compute_sensory():
                    visual_provider = getattr(self, "_visual_sensory_provider", None)
                    cam_sensory = visual_provider() if visual_provider else None
                    if cam_sensory is not None and cam_sensory.sum() > 0:
                        sv = cam_sensory.astype(np.float32)
                        return sv / (sv.sum() + 1e-9)
                    else:
                        sample_text = " ".join(it.text[:20] for it in items[:1]) if items else ""
                        sv = np.zeros(256, dtype=np.float32)
                        for ch in sample_text[:64]:
                            sv[ord(ch) % 256] += 1.0
                        if sv.sum() > 0:
                            sv = sv / sv.sum()
                        return sv

                sensory_vec = self._eh.safe_execute(_compute_sensory)
                if sensory_vec is not None:
                    coherence, entropy, purity, _ = self._integrator.compute_hilbert_state(sensory_vec)

            sensory_context = None
            if sensory_vec is not None and hasattr(self.model, 'encode_sensory'):
                sensory_context = self._eh.safe_execute(
                    lambda: self.model.encode_sensory(
                        torch.tensor(sensory_vec[:256], device=self.device).float().unsqueeze(0)))

            lm_logits, _, lstm_hidden, sensory_injected = self._lm_forward_hidden(
                token_ids, sensory_context=sensory_context)
            lm_loss = self.lm_criterion(lm_logits, targets.reshape(-1))

            consciousness_loss = torch.tensor(0.0, device=self.device)
            fnd = {"lyapunov_ok": True}
            if self._consciousness_bridge is not None and sensory_vec is not None:
                self._eh.safe_execute(lambda: self._sync_cognitive_state(coherence, entropy, purity))

                lstm_hidden = self._integrator.inject_into_lstm(
                    lstm_hidden.clone(), coherence, entropy, purity)
                consciousness_loss = self._integrator.wave_delta_loss(
                    coherence, entropy, purity)

                check = self._integrator.run_triple_verification(
                    sensory_vec, coherence, entropy)
                if check is not None:
                    if check.passed:
                        self._triple_passed_count = getattr(self, '_triple_passed_count', 0) + 1
                    else:
                        self._triple_failed_count = getattr(self, '_triple_failed_count', 0) + 1

                phi_val = self._integrator.compute_iit_phi(lstm_hidden)
                consciousness_loss = consciousness_loss + 0.1 * (1.0 - min(float(phi_val), 1.0))

            convergence_loss = torch.tensor(0.0, device=self.device)
            if self._consciousness_bridge is not None:
                convergence_loss = self._eh.safe_execute(
                    lambda: self._compute_convergence_impl(coherence, entropy, purity),
                    default_return=torch.tensor(0.0, device=self.device))

            brain_fluid_loss = 0.0
            if self._training_pipeline_controller is not None:
                pipe_state = self._training_pipeline_controller.on_batch(
                    lm_loss=float(lm_loss.item()),
                    batch_size=len(items),
                    coherence=coherence,
                    entropy=entropy,
                    purity=purity,
                )
                fnd = pipe_state.foundation_state
                brain_fluid_loss = pipe_state.brain_fluid_loss

            mem_w = self._memory_weight(items)
            w_lm = lm_loss * torch.tensor(mem_w, device=self.device).mean()

            contrast_loss = self._compute_contrastive_loss(lstm_hidden, token_ids)

            recon_loss = self._compute_reconstruction_loss(lstm_hidden, token_ids)

            total_loss = w_lm + 0.5 * contrast_loss + 0.15 * recon_loss + 0.2 * consciousness_loss + 0.1 * brain_fluid_loss

            wm_bridge = getattr(self, "_world_model_bridge", None)
            if wm_bridge is not None:
                wm_result = self._integrator.compute_world_model_loss(
                    lstm_hidden, token_ids)
                if wm_result is not None:
                    total_loss = total_loss + 0.05 * wm_result[0]

            total_loss.backward()
            params_to_clip = list(self.model.parameters()) + list(self.reconstruction_head.parameters())
            if self._consciousness_bridge is not None:
                params_to_clip += list(self._consciousness_bridge.parameters())
            torch.nn.utils.clip_grad_norm_(params_to_clip, 1.0)

            lyapunov_ok = fnd.get("lyapunov_ok", True)
            if lyapunov_ok:
                self.optimizer.step()
            else:
                self.optimizer.zero_grad()

            if self._meta_modulator is not None and n_batches % self._meta_tick_interval == 0:
                new_lr, overlay_alpha = self._integrator.tick_meta_modulator(
                    lstm_hidden, self.optimizer.param_groups[0]['lr'])
                for g in self.optimizer.param_groups:
                    g['lr'] = new_lr
                self._meta_overlay_alpha = overlay_alpha

            if getattr(self, '_info_geo_optimizer', None) is not None and n_batches % 5 == 0:
                self._integrator.step_info_geo(
                    self.model, float(lm_loss.item()), lstm_hidden)

                is_stagnant, stag_score = self._integrator.detect_cognitive_stagnation()
                if is_stagnant:
                    for g in self.optimizer.param_groups:
                        g['lr'] *= 0.5
                    _logger.info(
                        "[InfoGeo] 认知停滞检测 (score=%.6f), LR降至%.8f",
                        stag_score, self.optimizer.param_groups[0]['lr'])

            if self.scheduler and lyapunov_ok:
                self.scheduler.step()
            self._current_step += 1

            if self._consciousness_bridge is not None and consciousness_loss.item() > 0:
                pooled = lstm_hidden.detach().mean(dim=1).mean(dim=0)
                self._consciousness_bridge.update_preset_from_language(
                    pooled.cpu(), coherence, entropy, purity, lr=0.005)

            total_lm += lm_loss.item()
            total_contrast += contrast_loss.item()
            total_recon += recon_loss.item()
            total_combined += total_loss.item()
            n_batches += 1

        avg_lm = total_lm / max(n_batches, 1)
        avg_contrast = total_contrast / max(n_batches, 1)
        avg_recon = total_recon / max(n_batches, 1)
        avg_train = avg_lm + avg_contrast * 0.5 + avg_recon * 0.15

        val_loss, val_acc = self.validate(split.val)
        current_lr = self.optimizer.param_groups[0]["lr"]

        result = EpochResult(
            epoch=epoch,
            train_loss=round(avg_train, 4),
            val_loss=round(val_loss, 4),
            val_accuracy=round(val_acc, 4),
            lm_loss=round(avg_lm, 4),
            recon_loss=round(avg_recon, 4),
            lr=round(current_lr, 6),
            elapsed_s=round(time.perf_counter() - t0, 2),
        )
        self.history.record(result)

        if epoch == 1:
            _logger.info("[Epoch %d] train=%.4f lm=%.4f contrast=%.4f recon=%.4f val=%.4f acc=%.1f%%",
                         epoch, avg_train, avg_lm, avg_contrast, avg_recon, val_loss, val_acc * 100)
        else:
            _logger.info("[Epoch %d] train=%.4f val=%.4f acc=%.1f%% lr=%.6f",
                         epoch, avg_train, val_loss, val_acc * 100, current_lr)

        if self._consciousness_bridge is not None and self._consciousness_bridge._foundation is not None:
            audit = self._consciousness_bridge._foundation.audit()
            awake = audit.get("chaos", {}).get("edge_status", "?")
            V_val = audit.get("lyapunov", {}).get("V", 0)
            _logger.info("[Foundation] V=%.4f λ=%s rejection=%.1f%% | 开智: ~%.1fh",
                         V_val, awake,
                         audit.get("rejection_rate", 0) * 100,
                         audit.get("expected_time_to_awakening_h", 0))

        if self._training_pipeline_controller is not None:
            self._training_pipeline_controller.on_epoch_end(
                epoch=epoch,
                train_loss=avg_train,
                val_loss=val_loss,
                val_acc=val_acc,
            )

        return result

    def train_on_chunk(self, chunk_name: str, file_paths: List[str],
                       epochs: int = 3, max_items: int = None,
                       is_first_chunk: bool = True) -> List[EpochResult]:
        results: List[EpochResult] = []
        t_load = time.perf_counter()
        n = self.data_pipeline.load_from_files(
            file_paths, max_items=max_items, build_vocab=is_first_chunk)
        load_time = time.perf_counter() - t_load
        print(f"    [Data] {n} items loaded in {load_time:.1f}s", flush=True)

        _logger.info("[Chunk] %s: loaded %d samples in %.1fs, training %d epochs",
                      chunk_name, n, load_time, epochs)

        best_val = float('inf')
        no_improve = 0
        patience = max(3, epochs // 2)

        for e in range(epochs):
            r = self.train_epoch()
            results.append(r)
            print(f"    epoch {e+1}/{epochs}: train={r.train_loss:.4f} val={r.val_loss:.4f} acc={r.val_accuracy:.1%}", flush=True)

            if r.val_loss != r.val_loss:
                print(f"    [NaN detected] chunk={chunk_name} epoch={e+1}, skipping remaining")
                break

            if r.val_loss < best_val:
                best_val = r.val_loss
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= patience and e >= 2:
                print(f"    [Early stop] chunk={chunk_name} after {e+1} epochs")
                break

        self.data_pipeline.unload_data()
        return results

    def contrastive_pretrain_embeddings(self, n_steps: int = 800) -> None:
        _logger.info("[Contrastive] 嵌入预训练: %d steps (token级对比)", n_steps)
        if self.data_pipeline._split is None:
            self.data_pipeline.split()
        self.data_pipeline.tokenize_all()
        split = self.data_pipeline._split

        rng = np.random.default_rng(123)
        B = min(self.data_pipeline._batch_size, len(split.train))
        opt = optim.AdamW(self.model.embedding.parameters(), lr=0.01)

        emb_init_std = float(self.model.embedding.weight.std())
        _logger.info("[Contrastive] embedding初始std=%.4f", emb_init_std)

        for step in range(n_steps):
            idx = rng.choice(len(split.train), size=B, replace=False)
            items = [split.train[i] for i in idx]
            tok_ids, _, _ = self.data_pipeline.get_batch(items)
            tok_ids = tok_ids.to(self.device)

            opt.zero_grad()
            self.model.train()

            loss = self._loss_computer.compute_token_contrastive_loss(
                self.model.embedding, tok_ids, self.tokenizer.pad_token_id)

            loss.backward()
            opt.step()

            if step % 100 == 0 or step == n_steps - 1:
                with torch.no_grad():
                    emb = self.model.embedding.weight
                    emb_std = float(emb.std())
                _logger.info("[Contrastive] step=%d loss=%.4f embedding_std=%.4f",
                             step, loss.item(), emb_std)

    def train_sensory_epoch(self, n_steps: int = 100,
                            real_sensory: Optional[torch.Tensor] = None) -> float:
        self.model.train()
        total_loss = 0.0
        for i in range(n_steps):
            if real_sensory is not None and i % 4 == 0:
                sensory = real_sensory.expand(8, -1).to(self.device)
            else:
                sensory = torch.randn(8, 256, device=self.device)
            latent = self.model.encode_sensory(sensory)
            recon = self.model.decode_sensory(latent)
            loss = self.recon_criterion(recon, sensory)

            if self._consciousness_bridge is not None:
                def _coherence_loss():
                    sensory_np = sensory.flatten()[:256].detach().cpu().numpy()
                    coherence, _, purity, _ = self._integrator.compute_hilbert_state(sensory_np)
                    return 0.05 * (1.0 - coherence) + 0.05 * (1.0 - purity)

                cl = self._eh.safe_execute(_coherence_loss, default_return=0.0)
                loss = loss + cl

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()
            self._current_step += 1
            total_loss += loss.item()
        avg = total_loss / max(n_steps, 1)
        return avg
