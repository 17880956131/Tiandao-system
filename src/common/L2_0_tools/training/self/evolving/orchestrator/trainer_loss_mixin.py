# -*- coding: utf-8 -*-
"""
天道自演化 — 辅助损失计算 Mixin
================================================
SelfEvolvingOrchestratorLossMixin: 辅助损失计算

提取自 trainer_step.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L2_0_tools/training/self/evolving/orchestrator/trainer_step.py 行 1186-1439
"""
import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

_logger = logging.getLogger("SelfEvolving")


class SelfEvolvingOrchestratorLossMixin:
    """辅助损失计算 Mixin

    负责计算各种辅助损失：
    - hilbert_space 能量辅助 loss
    - 语义对齐损失
    - multimodal_feat 辅助 loss
    - audio_encoded 辅助 loss
    - snn_output 辅助 loss
    - jepa_encoding 辅助 loss
    - 意识桥接损失
    - 视觉重建损失
    - 跨模态对齐损失
    - 扩展模块贡献损失
    - 概念对齐损失
    - 梦境体验损失
    """

    def _compute_auxiliary_losses(
        self,
        loss_total: torch.Tensor,
        sub_losses: Dict[str, float],
        hidden: torch.Tensor,
        phase_weights: Dict[str, float],
        _call_state: Dict[str, Any],
        _wb_state: Optional[Any],
        should_compute_aux: bool = True,
    ) -> tuple:
        """计算辅助损失并累加到总损失

        Args:
            loss_total: 当前总损失
            sub_losses: 子损失字典
            hidden: 隐藏状态
            phase_weights: 阶段权重
            _call_state: 调用状态字典
            _wb_state: 全脑状态
            should_compute_aux: 是否计算辅助损失

        Returns:
            (loss_total, sub_losses) 更新后的总损失和子损失字典
        """
        # [新增] hilbert_space 能量辅助 loss
        _hilbert_e = getattr(self, '_last_hilbert_energy', None)
        if _hilbert_e is not None and isinstance(_hilbert_e, torch.Tensor) and _hilbert_e.requires_grad:
            try:
                loss_hilbert = torch.abs(_hilbert_e).mean()
                w_hilbert = float(phase_weights.get('hilbert_energy', 0.15))
                loss_total = loss_total + w_hilbert * loss_hilbert
                sub_losses['hilbert_energy'] = float(loss_hilbert.item())
            except Exception as e:
                _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        # P0-1 参数扩散：语义对齐损失
        _semantic_align_loss = None
        if _wb_state is not None:
            _semantic_align_loss = _wb_state.get("_semantic_alignment_loss")
        if _semantic_align_loss is not None and isinstance(_semantic_align_loss, torch.Tensor) and _semantic_align_loss.requires_grad:
            try:
                _wb_cfg = getattr(self, '_yaml_config', {}).get('whole_brain_training', {})
                _w_semantic = float(_wb_cfg.get('semantic_alignment_loss_weight', 0.1))
                loss_total = loss_total + _w_semantic * _semantic_align_loss
                sub_losses['semantic_alignment'] = float(_semantic_align_loss.item())
            except Exception as _e:
                _logger.debug("[语义扩散] 语义对齐损失加入失败: %s", _e)

        # [新增] multimodal_feat 辅助 loss
        _mm_feat = _call_state.get("multimodal_feat") if isinstance(_call_state, dict) else None
        if _mm_feat is not None:
            if hasattr(_mm_feat, 'fused_features') and not isinstance(_mm_feat, torch.Tensor):
                _mm_feat = _mm_feat.fused_features
            if isinstance(_mm_feat, torch.Tensor) and _mm_feat.requires_grad:
                try:
                    loss_mm = torch.norm(_mm_feat, p=2) / max(_mm_feat.numel(), 1)
                    w_mm = float(phase_weights.get('multimodal_reg', 0.05))
                    loss_total = loss_total + w_mm * loss_mm
                    sub_losses['multimodal_reg'] = float(loss_mm.item())
                except Exception as e:
                    _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        # [新增] audio_encoded 辅助 loss
        _audio_enc = _call_state.get("audio_encoded") if isinstance(_call_state, dict) else None
        if _audio_enc is not None and isinstance(_audio_enc, torch.Tensor) and _audio_enc.requires_grad:
            try:
                loss_ae = torch.norm(_audio_enc, p=2) / max(_audio_enc.numel(), 1)
                w_ae = float(phase_weights.get('audio_reg', 0.05))
                loss_total = loss_total + w_ae * loss_ae
                sub_losses['audio_reg'] = float(loss_ae.item())
            except Exception as _e:
                _logger.debug("[ audio_encoder ] 辅助loss失败: %s", _e)

        # [新增] snn_output 辅助 loss
        _snn_out = _call_state.get("snn_output") if isinstance(_call_state, dict) else None
        if _snn_out is not None:
            if isinstance(_snn_out, torch.Tensor) and _snn_out.requires_grad:
                try:
                    loss_snn = torch.mean(torch.abs(_snn_out))
                    w_snn = float(phase_weights.get('snn_reg', 0.10))
                    loss_total = loss_total + w_snn * loss_snn
                    sub_losses['snn_reg'] = float(loss_snn.item())
                except Exception as _e:
                    _logger.debug("[ snn_processor ] 辅助loss失败: %s", _e)

        # [新增] jepa_encoding 辅助 loss
        _jepa_enc = _call_state.get("jepa_encoding") if isinstance(_call_state, dict) else None
        if _jepa_enc is not None and isinstance(_jepa_enc, torch.Tensor) and _jepa_enc.requires_grad:
            try:
                loss_jepa = torch.norm(_jepa_enc, p=2) / max(_jepa_enc.numel(), 1)
                w_jepa = float(phase_weights.get('jepa_reg', 0.05))
                loss_total = loss_total + w_jepa * loss_jepa
                sub_losses['jepa_reg'] = float(loss_jepa.item())
            except Exception as _e:
                _logger.debug("[ jepa_encoder ] 辅助loss失败: %s", _e)

        # 意识桥接损失
        if getattr(self, 'bridge', None) is not None and isinstance(hidden, torch.Tensor):
            try:
                bridge = self.bridge
                pooled_h = hidden.mean(dim=1)
                coh_pred = bridge.coherence_predictor(pooled_h).mean()
                ent_pred = bridge.entropy_predictor(pooled_h).mean()

                actual_coh = float(self.H.coherence()) if self.H is not None else 0.5
                actual_ent = float(self.H.entropy()) / max(getattr(self.H, 'dim', 64), 1) if self.H is not None else 0.3
                target_coh = torch.tensor(actual_coh, dtype=pooled_h.dtype, device=pooled_h.device)
                target_ent = torch.tensor(actual_ent, dtype=pooled_h.dtype, device=pooled_h.device)
                loss_bridge = F.mse_loss(coh_pred, target_coh) + F.mse_loss(ent_pred, target_ent)
                sub_losses['consciousness_loss'] = float(loss_bridge.item())
                w = float(phase_weights.get('consciousness_loss', 0.15))
                loss_total = loss_total + w * loss_bridge
            except Exception as e:
                _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        # 视觉重建损失 + 跨模态对齐损失
        if getattr(self, 'vision_model', None) is not None and should_compute_aux:
            try:
                img_size = self.vision_model.image_size
                target_img = torch.rand(1, 3, img_size, img_size,
                                         dtype=torch.float32, device=hidden.device)
                z_vis, recon = self.vision_model.encode(target_img)
                if recon is not None and recon.shape == target_img.shape:
                    loss_vis = F.mse_loss(recon, target_img)
                    sub_losses['vision_recon'] = float(loss_vis.item())
                    w = float(phase_weights.get('vision_recon', 0.1))
                    loss_total = loss_total + w * loss_vis

                if isinstance(hidden, torch.Tensor) and z_vis is not None:
                    z_h = hidden.mean(dim=1)
                    z_v = z_vis.reshape(1, -1)
                    min_dim = min(z_h.shape[-1], z_v.shape[-1])
                    if min_dim > 0:
                        hn = F.normalize(z_h[:, :min_dim], dim=-1)
                        vn = F.normalize(z_v[:, :min_dim], dim=-1)
                        sim = (hn * vn).sum(dim=-1).mean()
                        loss_align = -sim
                        sub_losses['cross_align'] = float(loss_align.item())
                        w = float(phase_weights.get('cross_align', 0.02))
                        loss_total = loss_total + w * loss_align
            except Exception as e:
                _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        # 扩展模块贡献损失
        ext = getattr(self, '_extension_modules', {})
        ext_contribs = []
        if isinstance(hidden, torch.Tensor) and should_compute_aux:
            for ext_name, ext_obj in ext.items():
                if ext_obj is None or not isinstance(ext_obj, torch.nn.Module):
                    continue
                first_layer = None
                for m in ext_obj.modules():
                    if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
                        first_layer = m
                        break
                if first_layer is None:
                    continue
                try:
                    if isinstance(first_layer, torch.nn.Linear):
                        in_dim = first_layer.in_features
                        if hidden.shape[-1] >= in_dim:
                            h_in = hidden.mean(dim=1)[:, :in_dim]
                        else:
                            h_in = torch.zeros(hidden.shape[0], in_dim,
                                                dtype=hidden.dtype, device=hidden.device)
                            h_in[:, :hidden.shape[-1]] = hidden.mean(dim=1)
                        out = first_layer(h_in)
                        loss_ext = F.mse_loss(out.mean(), torch.zeros_like(out.mean()))
                    else:
                        fake_img = torch.rand(1, first_layer.in_channels, 32, 32,
                                               device=hidden.device, dtype=hidden.dtype)
                        out = first_layer(fake_img)
                        loss_ext = F.mse_loss(out.flatten().mean(), hidden.mean())
                    ext_contribs.append(0.02 * loss_ext)
                except Exception as e:
                    _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        for lc in ext_contribs:
            loss_total = loss_total + lc

        # 概念对齐损失
        if getattr(self, 'concept_projector', None) is not None and self.H is not None and should_compute_aux:
            try:
                psi_abs = hidden.mean(dim=1).norm(dim=-1).mean()
                loss_concept_align = F.mse_loss(
                    psi_abs, torch.tensor(1.0, dtype=psi_abs.dtype, device=psi_abs.device))
                w = float(phase_weights.get('concept_alignment', 0.05))
                loss_total = loss_total + w * loss_concept_align
                sub_losses['concept_alignment'] = float(loss_concept_align.item())
            except Exception as e:
                _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        # 梦境体验损失
        dream_model = getattr(self, '_extension_modules', {}).get('dream_time_model')
        curiosity = getattr(self, '_curiosity_engine', None)

        if dream_model is not None and isinstance(dream_model, torch.nn.Module) \
                and self.H is not None and isinstance(hidden, torch.Tensor) \
                and should_compute_aux \
                and not self._is_module_executed('dream_time_model'):
            try:
                if curiosity is not None:
                    cur_state = curiosity.compute(current_concepts={}, sensory_signal=hidden.mean(dim=1))
                    curiosity_signal = float(getattr(cur_state, 'novelty_score', 0.0))
                else:
                    novelty = float(hidden.std(dim=1).mean().item())
                    curiosity_signal = min(1.0, novelty * 5.0)

                dream_state = dream_model.explore(
                    curiosity_signal=curiosity_signal,
                    hilbert=self.H,
                    real_seconds=1.0,
                    forced=False,
                )

                hilbert_stats = torch.tensor(
                    [[float(self.H.coherence()), float(self.H.entropy()),
                      float(len(self.H.concepts))]],
                    dtype=torch.float32, device=hidden.device
                )
                hidden_repr = hidden.mean(dim=1)
                d_model = hidden.shape[-1]
                if d_model >= 64:
                    h_stats = F.normalize(hidden_repr[:, :64], dim=-1)
                else:
                    h_stats = F.pad(F.normalize(hidden_repr, dim=-1), (0, 64 - d_model))

                cur_t = torch.tensor([[curiosity_signal]], dtype=torch.float32, device=hidden.device)
                exp_params = torch.tensor([[
                    1.0,
                    dream_state.neural_density,
                    dream_state.lucidity,
                ]], dtype=torch.float32, device=hidden.device)

                h_stats_b = h_stats.unsqueeze(0) if h_stats.dim() == 1 else h_stats
                dream_out = dream_model(
                    cur_t, h_stats_b, exp_params
                )
                dream_loss = dream_out.get('dream_loss',
                                           torch.tensor(0.0, device=hidden.device))
                w = float(phase_weights.get('dream_experience_loss', 0.1))
                loss_total = loss_total + w * dream_loss
                sub_losses['dream_experience_loss'] = float(dream_loss.item())
                sub_losses['dream_time_ratio'] = round(dream_state.dream_time_ratio, 2)
                sub_losses['subjective_minutes'] = round(dream_state.subjective_minutes, 2)
            except Exception as e:
                _logger.warning("_compute_auxiliary_losses 操作失败: %s", e)

        return loss_total, sub_losses

    def _get_loss_components(self) -> list:
        """[P608B] 桥接：从 unified_training.yaml consciousness_training.loss_components
        逐条解析并经 LossComponentRegistry 实例化已注册组件，返回组件实例列表。

        - weight 取条目 weight_range 保守下界（list/tuple 取 [0]，非 list/缺省用 0.1，P363 不硬编码）
        - 方法内 import loss_components 包（触发包 __init__ -> 触发各组件注册）
        - 未注册组件名（KeyError）静默跳过（其余 6 条暂无实现，不 crash）
        - 整体异常返回空列表（与 trainer_step.py 调用点 try/except 风格一致，零回归）
        """
        try:
            from common.L4_0_engines.training.strategies.loss_components import (
                LossComponentRegistry,
            )
            cfg = getattr(self, '_yaml_config', {}) or {}
            loss_comp_cfg = (
                cfg.get('consciousness_training', {}).get('loss_components', {}) or {}
            )
            components = []
            for name, entry in loss_comp_cfg.items():
                if not isinstance(entry, dict):
                    continue
                wr = entry.get('weight_range')
                if isinstance(wr, (list, tuple)) and len(wr) > 0:
                    w = float(wr[0])
                else:
                    w = 0.1
                try:
                    comp = LossComponentRegistry.create(name, weight=w, enabled=True)
                    components.append(comp)
                except KeyError:
                    # 未注册组件（其余 6 条暂无 LossComponent 实现）静默跳过
                    continue
            return components
        except Exception as e:
            _logger.debug("[P608B] _get_loss_components 桥接异常: %s", e)
            return []
