# -*- coding: utf-8 -*-
"""认知矩阵 端到端训练 + 意识训练 Mixin — P752 matrix 断裂恢复工程

背景（P750 清点实证 → P752 恢复）：
  commit 768aa141（2026-10-05）将 matrix 4 个训练 mixin 移出 src，导致
  public 方法 compute_end_to_end_loss / train_consciousness_step 在全 src
  无 def，但 4 处活代码仍在调用：
    - hilbert/matrix_bridge.py:211   compute_end_to_end_loss(input_semantic=, target_token_ids=)
    - vision/dual_camera_learner.py:359  compute_end_to_end_loss(info_feat, target_tensor)
    - vision/adapter_dual_camera_learner.py:489  compute_end_to_end_loss(feat_a, target_tokens)
    - whole_brain/interfaces/brain_soul.py:600   train_consciousness_step(target_features=)
  → 调用点悬空 + serve_train_coordinator 注释自述 e2e 全项目未实现（空转根因）。

本 mixin 恢复上述缺失方法（恢复源：git 768aa141^ 快照
matrix_e2e_train_mixin.py / matrix_consciousness_mixin.py）。

恢复范围（仅缺失方法，不重复 core.py 已内联的 generate_concept_stream /
decode_consciousness / predict_consciousness_features / _decode_tokens_to_text）：
  - compute_end_to_end_loss        （3 处调用点依赖；纯损失，backward 由调用方驱动）
  - train_end_to_end_step          （单步封装，原形态保留）
  - _refresh_inference_backend_after_training （P1-3 Δdiff 推理后端刷新）
  - compute_consciousness_loss      （train_consciousness_step 内部依赖）
  - train_consciousness_step        （brain_soul:600 依赖）

[P752 诚实修复] 原提取文件头部仅 `import torch`，却使用 F.cross_entropy /
  F.mse_loss → 直接恢复会 NameError。本文件补 `import torch.nn.functional as F`。

[P363 配置化] 损失权重经 config_router 读取（配置段 p752_matrix_e2e），
  读取失败回退代码默认值，不硬编码在调用链深处。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("CognitiveMatrixCore")

# [P363] 损失权重默认值（config_router 读取失败时回退）
_DEFAULT_WEIGHTS: Dict[str, float] = {
    "semantic_loss": 0.1,       # 语义对齐 MSE 权重
    "predictor_loss": 0.05,     # 意识预测器自监督权重
}


def _resolve_e2e_weights() -> Dict[str, float]:
    """[P363] 从配置读取 e2e 损失权重；失败回退默认值。"""
    w = dict(_DEFAULT_WEIGHTS)
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("p752_matrix_e2e", required=False) or {}
        seg = cfg.get("p752_matrix_e2e") or cfg.get("weights") or {}
        for k in w:
            if k in seg and isinstance(seg[k], (int, float)):
                w[k] = float(seg[k])
    except Exception as e:  # noqa: BLE001 — L8 配置不可用回退默认
        logger.debug("_resolve_e2e_weights 执行失败: %s", e)
    return w


class MatrixE2EConsciousnessMixin:
    """认知矩阵端到端训练 + 意识训练 Mixin（P752 恢复）。

    依赖主类已存在的属性/方法（均经 P752 核实）：
      entity_dim / state_dim / relation_dim / _state_param
      forward(visual_feat=) -> dict{compact,prediction}   (CompressionCompatMixin)
      _get_compact_state() -> (2*S,) tensor
      concept_decoder(input_ids, condition) -> (logits, hidden)  [LSTM/TF 两变体均返回元组]
      concept_decoder.vocab_size
      consciousness_decoder / consciousness_predictor (nn.Module)
    """

    # ── 端到端 token 交叉熵损失（恢复自 matrix_e2e_train_mixin.py）──

    def compute_end_to_end_loss(self,
                                input_semantic: torch.Tensor,
                                target_token_ids: torch.Tensor) -> torch.Tensor:
        """计算端到端训练损失。

        训练闭环：
          输入语义 → 矩阵深度网络(9层) → 状态调制 → 概念流解码器 → 输出token
                                                                      ↓
          损失 ← 交叉熵 ← 与目标token对比 ←──────────────────────────┘

        Args:
            input_semantic: 输入语义向量 (B, input_dim)
            target_token_ids: 目标token序列 (B, seq_len)

        Returns:
            交叉熵损失（可反向传播，带 grad_fn）
        """
        weights = _resolve_e2e_weights()
        batch_size = target_token_ids.size(0)

        # 将 input_semantic 适配到 forward 期望的 visual_feat 维度
        _feat = input_semantic
        if _feat.dim() > 1:
            _feat = _feat.reshape(-1)
        if _feat.shape[-1] > self.entity_dim:
            _feat = _feat[:self.entity_dim]
        elif _feat.shape[-1] < self.entity_dim:
            _pad = torch.zeros(self.entity_dim - _feat.shape[-1], device=_feat.device)
            _feat = torch.cat([_feat, _pad])

        forward_out = self.forward(visual_feat=_feat)

        # forward() 返回 dict {state, compact, prediction}，提取 compact 作为 processed
        if isinstance(forward_out, dict):
            processed = forward_out.get('compact', forward_out.get('prediction'))
            if processed is None:
                _s = forward_out.get('state')
                if _s is not None:
                    processed = _s.reshape(-1)
                else:
                    processed = torch.zeros(self.state_dim, device=_feat.device)
        else:
            processed = forward_out

        if not isinstance(processed, torch.Tensor):
            raise RuntimeError(f"processed 不是 tensor: {type(processed)}")

        if processed.dim() == 1:
            processed = processed.unsqueeze(0)
        processed = processed.expand(batch_size, -1)

        state_compact = self._get_compact_state()
        state_compact = state_compact.unsqueeze(0).expand(batch_size, -1)

        _pdim = min(processed.size(-1), state_compact.size(-1))
        combined = torch.cat([processed[:, :_pdim], state_compact[:, :_pdim]], dim=-1)
        combined_mean = combined.mean(dim=0, keepdim=True).expand(batch_size, -1)

        compact_full = self._get_compact_state()
        condition = compact_full.unsqueeze(0).expand(batch_size, -1)
        condition = 0.7 * condition + 0.3 * torch.cat([
            combined_mean,
            condition[:, combined_mean.size(-1):]
        ], dim=-1)[:, :condition.size(-1)]

        input_ids = target_token_ids[:, :-1]
        target_ids = target_token_ids[:, 1:]

        # [P752] 兼容 freq_prob/旧版解码器：forward_compat 优先；两变体均返回 (logits, hidden)
        if hasattr(self.concept_decoder, 'forward_compat'):
            logits, _ = self.concept_decoder.forward_compat(input_ids, condition)
        else:
            logits, _ = self.concept_decoder(input_ids, condition)
        loss = F.cross_entropy(
            logits.reshape(-1, self.concept_decoder.vocab_size),
            target_ids.reshape(-1)
        )

        semantic_pred = self.consciousness_decoder(
            self._get_compact_state().unsqueeze(0)
        )
        semantic_target = processed.mean(dim=0, keepdim=True)
        min_dim = min(semantic_pred.size(-1), semantic_target.size(-1))
        semantic_loss = F.mse_loss(
            semantic_pred[:, :min_dim],
            semantic_target[:, :min_dim]
        )
        loss = loss + weights["semantic_loss"] * semantic_loss

        # [P126-4] 意识预测器自监督损失：让预测器输出非平凡（避免退化为常数）
        if hasattr(self, 'consciousness_predictor') and self.consciousness_predictor is not None:
            compact_for_pred = self._get_compact_state()
            pred_features = self.consciousness_predictor(compact_for_pred.unsqueeze(0))
            state_flat = self._state_param.reshape(-1)
            state_entropy = -torch.mean(state_flat * torch.log(state_flat.abs() + 1e-8))
            target_eci = torch.sigmoid(state_entropy * 0.1)
            active_ratio = (state_flat.abs() > 0.01).float().mean()
            target_activation = active_ratio
            state_var = torch.var(state_flat)
            target_phi = torch.sigmoid(state_var * 10)
            target_features = torch.tensor(
                [[target_eci.detach(), target_phi.detach(), 0.1,
                  target_activation.detach(), 0.5, 0.0, 0.5]],
                device=pred_features.device, dtype=pred_features.dtype
            )
            predictor_loss = F.mse_loss(pred_features, target_features)
            loss = loss + weights["predictor_loss"] * predictor_loss

        # [P759] 投影层解冻学习项：可微自发演化轨迹并入损失图。
        # 无独立优化器/独立 backward——投影参数经本总损失反传，由本函数调用方
        # train_end_to_end_step 的统一 Adam（覆盖 self.parameters()）更新。
        # enabled=false / trainable=false 时本方法返回 None，零回归。
        if hasattr(self, 'compute_consciousness_feedback_train_loss'):
            _fb_loss = self.compute_consciousness_feedback_train_loss()
            if _fb_loss is not None:
                loss = loss + _fb_loss

        # [P767] O2: 柱1 WholeBrainAE 重建 MSE 并入主 loss（仿 P759 先例）。
        # 无 AE 引用（_p767_ae_ref 未注入）/recon_enabled=false 时返回 None，零回归。
        if hasattr(self, 'compute_whole_brain_recon_train_loss'):
            _p767_loss = self.compute_whole_brain_recon_train_loss()
            if _p767_loss is not None:
                loss = loss + _p767_loss

        return loss

    def train_end_to_end_step(self,
                              input_semantic: torch.Tensor,
                              target_token_ids: torch.Tensor,
                              lr: float = 0.001) -> float:
        """端到端单步训练 — 损失反向传播到认知矩阵核心（原形态恢复）。

        [P759] 统一优化器参数组：投影层（_cons_feedback_proj， ConsciousnessFeedbackMixin
        lazy 创建）若存在且 P759.trainable=true，单独成组按 lr_scale 缩放学习率；
        其余参数统一 lr。同一个 Adam、同一次 backward——无第二优化器（P145）。
        trainable=false 时行为与原形态完全一致（单组 lr）。
        """
        # [P759] lazy 守卫：投影层可能在首次建优化器之后才经 spontaneous_evolve
        # lazy 创建——若已建优化器但投影参数不在其中，重建纳入（Adam 动量重置一次，可接受）。
        _proj = getattr(self, '_cons_feedback_proj', None)
        _need_build = self._concept_decoder_optimizer is None
        if not _need_build and _proj is not None:
            _opt_ids = {id(p) for g in self._concept_decoder_optimizer.param_groups
                        for p in g['params']}
            if any(id(p) not in _opt_ids for p in _proj.parameters()):
                _need_build = True

        if _need_build:
            _lr_scale = 1.0
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                _c = load_yaml_config(
                    "services_training_unified_unified_training", required=False) or {}
                _fb = (_c.get("p757") or {}).get("consciousness_feedback") or {}
                if bool(_fb.get("trainable", False)):
                    _lr_scale = float(_fb.get("lr_scale", 0.5))
            except Exception as e:  # noqa: BLE001 — L8 配置不可用回退单组
                logger.debug("train_end_to_end_step 执行失败: %s", e)
                _lr_scale = 1.0

            if _proj is not None and abs(_lr_scale - 1.0) > 1e-12:
                _proj_ids = {id(p) for p in _proj.parameters()}
                _groups = [
                    {"params": [p for p in self.parameters() if id(p) not in _proj_ids],
                     "lr": lr},
                    {"params": list(_proj.parameters()), "lr": lr * _lr_scale},
                ]
            else:
                _groups = [{"params": list(self.parameters()), "lr": lr}]
            self._concept_decoder_optimizer = torch.optim.Adam(_groups)

        self._concept_decoder_optimizer.zero_grad()
        loss = self.compute_end_to_end_loss(input_semantic, target_token_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self._concept_decoder_optimizer.step()

        self._refresh_inference_backend_after_training()
        return float(loss.item())

    def _refresh_inference_backend_after_training(self) -> None:
        """P1-3: 训练后刷新 OpenVINO 推理后端（分片Δdiff延迟刷新，失败静默降级）。"""
        try:
            ov_dispatcher = getattr(self.concept_decoder, '_ov_dispatcher', None)
            if ov_dispatcher is None:
                return
            if 'concept_decoder_step' not in ov_dispatcher._backends:
                return

            need_refresh = ov_dispatcher.mark_dirty('concept_decoder_step')
            if need_refresh:
                compiled = ov_dispatcher.refresh_if_needed('concept_decoder_step')
                backend = ov_dispatcher._backends['concept_decoder_step']
                if compiled:
                    logger.info(
                        "P1-3 Δdiff: 触发刷新 (设备=%s, 编译次数=%d, dirty=%d, pending=%d)",
                        backend.device, backend._compile_count,
                        len(backend._dirty_params), backend._pending_steps
                    )
        except Exception as e:
            logger.debug("P1-3: 推理后端刷新失败（不影响训练）: %s", e)

    # ── 意识解码器训练损失（恢复自 matrix_consciousness_mixin.py）──

    def compute_consciousness_loss(self,
                                   target_semantic: Optional[torch.Tensor] = None,
                                   target_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算意识解码器/预测器的训练损失。

        Args:
            target_semantic: 目标语义向量（教师模型编码）
            target_features: 目标意识特征（7维：eci/phi/gwt/activation/coherence/valence/arousal）
        Returns:
            总损失（带 grad_fn）
        """
        losses = []
        compact = self._get_compact_state()

        if target_semantic is not None:
            pred_semantic = self.consciousness_decoder(compact)
            losses.append(F.mse_loss(pred_semantic, target_semantic))

        if target_features is not None:
            pred_features = self.consciousness_predictor(compact)
            losses.append(F.mse_loss(pred_features, target_features))

        # 正则化：语义向量应有非零方差（避免退化为常数）
        semantic = self.consciousness_decoder(compact)
        variance_reg = -torch.std(semantic) * 0.01
        losses.append(variance_reg)

        if not losses:
            return torch.tensor(0.0, requires_grad=True)

        return sum(losses) / len(losses)

    def train_consciousness_step(self,
                                 target_semantic: Optional[torch.Tensor] = None,
                                 target_features: Optional[torch.Tensor] = None,
                                 lr: float = 0.001) -> float:
        """意识解码器单步训练（brain_soul:600 调用，原形态恢复）。

        Returns:
            损失值（float）
        """
        optimizer = torch.optim.Adam(
            list(self.consciousness_decoder.parameters()) +
            list(self.consciousness_predictor.parameters()),
            lr=lr
        )

        optimizer.zero_grad()
        loss = self.compute_consciousness_loss(target_semantic, target_features)
        loss.backward()
        optimizer.step()

        self._decoder_trained = True
        return float(loss.item())
