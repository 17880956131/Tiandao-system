r"""
意识集合训练逻辑 (Consciousness Ensemble Training)

包含所有训练相关方法的混入类。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule, UnifiedTrainingLoop

from typing import Any, Dict, List, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from .consciousness_ensemble_core import ConsciousnessEnsemble


import logging
_logger = logging.getLogger(__name__)
class EnsembleTrainingMixin(UnifiedTrainingLoop):
    """
    训练逻辑混入类。
    使用组合而非继承，让 ConsciousnessEnsemble 通过组合使用这些方法。
    """

    def train_step(self, perception: np.ndarray, concept_embeddings: List[np.ndarray],
                   consciousness_epochs: int = 50) -> Dict[str, float]:
        step_losses = {}

        self._update_cognitive_core(perception)
        self._update_hilbert(perception)

        torch_losses = self._train_torch_layers(concept_embeddings, consciousness_epochs)
        step_losses.update(torch_losses)

        cross = self._compute_cross_consistency()
        step_losses.update(cross)

        self._run_numpy_layers()

        self._total_steps += 1
        self._loss_history.append(step_losses)
        return step_losses

    def _update_cognitive_core(self, perception: np.ndarray):
        layer = self.layers.get("cognitive_core")
        if not layer:
            return
        cm = layer.components.get("cognitive_consciousness_matrix")
        if cm:
            try:
                cm.update(perception, residual=True, residual_weight=0.3)
            except Exception as e:
                _logger.warning("_update_cognitive_core 操作失败: %s", e)

    def _update_hilbert(self, perception: np.ndarray):
        layer = self.layers.get("hilbert")
        if not layer:
            return
        hs = layer.components.get("hilbert_consciousness_space")
        if hs:
            try:
                weights = perception[:hs._dim] if hasattr(hs, '_dim') else perception[:64]
                hs.encode_superposition(weights.astype(np.complex64) if hasattr(
                    weights, 'astype') else np.array(weights, dtype=np.complex64))
                hs.evolve(dt=0.1)
            except Exception as e:
                _logger.warning("_update_hilbert 操作失败: %s", e)

    def _train_torch_layers(self, concept_embeddings: List[np.ndarray],
                            inner_epochs: int) -> Dict[str, float]:
        losses = {}
        if not concept_embeddings:
            return losses

        bridges = self.layers.get("bridges")
        if bridges:
            adapter = bridges.components.get("emergent_consciousness_adapter")
            if adapter and bridges.trainable_modules:
                adapter_idx = None
                for i, m in enumerate(bridges.trainable_modules):
                    if m is adapter:
                        adapter_idx = i
                        break
                if adapter_idx is not None and adapter_idx < len(bridges.optimizers):
                    opt = bridges.optimizers[adapter_idx]
                else:
                    opt = bridges.optimizers[0] if bridges.optimizers else None

                if opt is not None:
                    fd = getattr(adapter, 'frequency_dim', self._frequency_dim)
                    for e in range(inner_epochs):
                        tot = 0.0
                        for c_emb_np in concept_embeddings:
                            opt.zero_grad(set_to_none=True)
                            c_emb = torch.tensor(
                                c_emb_np[:128], dtype=torch.float32).unsqueeze(0)
                            out = adapter.forward(c_emb)
                            r = (fd + 127) // 128
                            tgt = torch.tensor(
                                np.tile(c_emb_np[:128], r)[:fd],
                                dtype=torch.float32).unsqueeze(0)
                            loss = F.mse_loss(out["frequency_spectrum"], tgt)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                            opt.step()
                            tot += loss.item()
                        if e % 10 == 0:
                            pass  # logging removed for size
                    losses["cs_adapter_loss"] = round(
                        tot / len(concept_embeddings), 5)

            tcb = bridges.components.get("trainable_consciousness_bridge")
            if tcb and bridges.trainable_modules:
                tcb_idx = None
                for i, m in enumerate(bridges.trainable_modules):
                    if m is tcb:
                        tcb_idx = i
                        break
                if tcb_idx is not None and tcb_idx < len(bridges.optimizers):
                    opt2 = bridges.optimizers[tcb_idx]
                    opt2.zero_grad(set_to_none=True)
                    try:
                        c_loss = tcb.wave_delta_loss(0.5, 0.3, 1.0)
                        if c_loss.item() > 0:
                            c_loss.backward()
                            opt2.step()
                            losses["cs_tcb_loss"] = round(c_loss.item(), 5)
                    except Exception as e:
                        _logger.warning("_train_torch_layers 操作失败: %s", e)

        return losses

    def _compute_cross_consistency(self) -> Dict[str, float]:
        losses = {}
        if not self._cross_consistency:
            return losses

        cross_cfg = self.config.get("cross_consistency", {})
        if not cross_cfg.get("enabled", True):
            return losses

        for check in cross_cfg.get("checks", []):
            try:
                sw = check.get("loss_weight", 0.02)
                parts_s = check["source"].split(".")
                parts_t = check["target"].split(".")

                src_layer = self.layers.get(
                    {"hilbert": "hilbert", "cognitive": "cognitive_core",
                     "bridges": "bridges", "quantum": "quantum",
                     "self_model": "self_model", "metacognition": "metacognition"
                     }.get(parts_s[0], parts_s[0]))
                tgt_layer = self.layers.get(
                    {"hilbert": "hilbert", "cognitive": "cognitive_core",
                     "bridges": "bridges", "quantum": "quantum",
                     "self_model": "self_model", "metacognition": "metacognition"
                     }.get(parts_t[0], parts_t[0]))

                if not src_layer or not tgt_layer:
                    continue

                src_comp = src_layer.components.get(parts_s[0])
                tgt_comp = tgt_layer.components.get(parts_t[0])

                if src_comp is None or tgt_comp is None:
                    continue

                sv = getattr(src_comp, parts_s[-1], None)
                tv = getattr(tgt_comp, parts_t[-1], None)

                if sv is not None and tv is not None:
                    sv = float(sv) if not isinstance(sv, (list, np.ndarray)) else sv
                    tv = float(tv) if not isinstance(tv, (list, np.ndarray)) else tv
                    if isinstance(sv, (int, float)) and isinstance(tv, (int, float)):
                        losses["cross_{}".format(check["name"])] = round(
                            abs(sv - tv) * sw * 100, 5)
            except Exception as e:
                _logger.warning("_compute_cross_consistency 操作失败: %s", e)

        return losses

    def _run_numpy_layers(self):
        for lname in ["metacognition", "self_model", "recursive",
                       "monitoring", "continuity"]:
            layer = self.layers.get(lname)
            if not layer:
                continue
            for name, comp in layer.components.items():
                try:
                    if hasattr(comp, "tick"):
                        comp.tick()
                    if hasattr(comp, "introspect"):
                        comp.introspect({})
                except Exception as e:
                    _logger.warning("_run_numpy_layers 操作失败: %s", e)

    def train_consciousness_batch(self, all_embeddings: List[np.ndarray],
                                 inner_epochs: int = 50) -> Dict[str, float]:
        results = {}

        bridge_loss = self._train_torch_layers(
            all_embeddings, inner_epochs).get("cs_adapter_loss", 0.0)
        results["bridge_loss"] = round(bridge_loss, 5)

        emg = self.layers.get("emergence")
        if emg and all_embeddings:
            results.update(self._train_emergence_triad(all_embeddings, 20))

        return results

    def _train_emergence_triad(self, embeddings: List[np.ndarray],
                                epochs: int = 5) -> Dict[str, float]:
        emg = self.layers.get("emergence")
        if not emg:
            return {}

        temporal = emg.components.get("temporal_accumulator")
        self_ref = emg.components.get("self_referential_loop")
        attractor = emg.components.get("attractor_dynamics")

        if not temporal or not self_ref or not attractor:
            return {}

        all_losses = {}
        for epoch in range(epochs):
            for opt in emg.optimizers:
                opt.zero_grad(set_to_none=True)

            if hasattr(temporal, 'reset'):
                temporal.reset()
            if hasattr(self_ref, 'reset'):
                self_ref.reset()
            if hasattr(attractor, 'reset'):
                attractor.reset()

            total_loss = torch.tensor(0.0, device=torch.device('cpu'))
            count = 0

            for emb in embeddings:
                s = torch.tensor(emb[:128], dtype=torch.float32).unsqueeze(0)
                count += 1

                temp_out = temporal.forward(s)
                temp_loss = temp_out["novelty"].mean()

                flow = temp_out["flow"]
                ref_loss = self_ref.compute_self_reference_loss(flow)

                cons = self_ref.get_current_consciousness()
                if cons is None:
                    cons = flow.detach()
                att_losses = attractor.compute_attractor_loss(cons)

                step_loss = temp_loss + ref_loss + att_losses["attractor_total"]
                total_loss = total_loss + step_loss / len(embeddings)

            total_loss.backward()

            for opt in emg.optimizers:
                torch.nn.utils.clip_grad_norm_(
                    [p for pg in opt.param_groups for p in pg["params"]
                     if p.grad is not None], 2.0)
                opt.step()

            if epoch == 0 or epoch == epochs - 1:
                lyap = attractor.get_lyapunov_estimate() if hasattr(
                    attractor, 'get_lyapunov_estimate') else 0.0

        all_losses["emergence_loss"] = round(
            float(total_loss.item() / max(1, count)), 5)
        return all_losses


__all__ = ["EnsembleTrainingMixin"]
