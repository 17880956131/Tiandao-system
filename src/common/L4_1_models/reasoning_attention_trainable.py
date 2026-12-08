# -*- coding: utf-8 -*-
"""
推理+注意力可训练适配器 — P147阶段3.2

为reasoning和attention脑区创建可训练组件，
复用已有架构，不重复实现（P145/P146合规）。

reasoning: CausalReasoningNetwork — 可微因果推理前端
  - 复用已有CausalGraph作为非可微后端
  - 可微前端：状态嵌入→因果关系强度预测
  - 训练：因果预测损失 + 反事实一致性损失

attention: AttentionNetwork — 独立注意力组件
  - 复用已有FourHeadAttention（语言模型已使用，不重复实现）
  - 多模态特征注意力加权
  - 训练：注意力重建损失 + 稀疏性正则
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    ComponentRegistry,
    TrainStepResult,
)

logger = logging.getLogger("ReasoningAttentionTrainable")


# ==================================================================
# 推理脑区：可微因果推理网络
# ==================================================================

class CausalReasoningNetwork(nn.Module):
    """可微因果推理网络 — 推理脑区核心

    架构：
      - state_encoder: 状态嵌入编码
      - causal_predictor: 因果关系强度预测（A→B的强度）
      - counterfactual_head: 反事实推理（如果A不同，B会怎样）

    复用已有CausalGraph作为非可微后端（知识存储），
    可微前端负责梯度训练。
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128, n_concepts: int = 32):
        super().__init__()
        # [P177] 脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）
        self._state_embedding = None

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_concepts = n_concepts

        # 概念嵌入表（可训练）
        self.concept_embeddings = nn.Embedding(n_concepts, hidden_dim)

        # 状态编码器
        self.state_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 因果关系预测器：(concept_A, concept_B, state) → 强度
        self.causal_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # 反事实推理头
        self.counterfactual_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # [P726] Phase A 感知预测头：推理链 → 预测真实感知特征（可微推理链最小监督）。
        # 目标 = batch["vision"]（P564 感知直进后为真实视觉编码特征 (B,128)，非合成）。
        # 非恒等映射：认知态 → 感知特征跨空间预测；预测误差对真实感知下降即任务生效。
        self.next_state_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self._predict_out_proj = None  # 目标维度 ≠ hidden_dim 时懒创建（P721：必须注册到 self）
        self._predict_cfg = None

        # [P726 Phase B] 多步可微展开：状态推进器 + 感知误差校正投影。
        # 认知链：h_k = h_{k-1} + transition(h_{k-1}) + corr(pred_{k-1} - target_h)。
        # 第 1 步对齐真实感知（teacher forcing），后续步自回归推进，
        # 梯度经整条链回传到推进器/校正器/预测头/编码器（可微推理链本质）。
        self.transition_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self._corr_proj = nn.Linear(hidden_dim, hidden_dim)  # 感知误差校正（hidden 空间）
        self._target_to_hidden_proj = None  # 懒创建（target 维 ≠ hidden 时），P721 注册到 self
        self._rollout_cfg = None

        # 非可微后端：因果图（延迟初始化）
        self._causal_graph = None

    def _get_causal_graph(self):
        """获取或创建因果图后端"""
        if self._causal_graph is None:
            try:
                from common.L4_1_models.reasoning.causal_inference import CausalGraph
                self._causal_graph = CausalGraph()
            except Exception as e:
                logger.debug("CausalGraph初始化失败: %s", e)
        return self._causal_graph

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播：状态→因果推理结果

        Args:
            state: 状态嵌入 (B, input_dim)

        Returns:
            dict: state_encoding, causal_strengths, counterfactual_state
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        # 动态维度投影
        if state.size(-1) != self.input_dim:
            if not hasattr(self, '_input_proj') or self._input_proj.in_features != state.size(-1):
                self._input_proj = nn.Linear(state.size(-1), self.input_dim, device=state.device)
            state = self._input_proj(state)

        # 状态编码
        state_enc = self.state_encoder(state)  # (B, hidden_dim)

        # 因果关系强度预测（对所有概念对）
        B = state.size(0)
        concept_embs = self.concept_embeddings.weight  # (N, hidden_dim)

        # 采样部分概念对进行预测（避免O(n^2)）
        n_sample = min(self.n_concepts, 8)
        idx_a = torch.randint(0, self.n_concepts, (n_sample,), device=state.device)
        idx_b = torch.randint(0, self.n_concepts, (n_sample,), device=state.device)

        emb_a = concept_embs[idx_a]  # (n_sample, hidden_dim)
        emb_b = concept_embs[idx_b]  # (n_sample, hidden_dim)

        # 扩展到batch
        state_exp = state_enc.unsqueeze(1).expand(-1, n_sample, -1)  # (B, n_sample, hidden_dim)
        emb_a_exp = emb_a.unsqueeze(0).expand(B, -1, -1)  # (B, n_sample, hidden_dim)
        emb_b_exp = emb_b.unsqueeze(0).expand(B, -1, -1)  # (B, n_sample, hidden_dim)

        causal_input = torch.cat([emb_a_exp, emb_b_exp, state_exp], dim=-1)  # (B, n_sample, 3*hidden)
        causal_strengths = self.causal_predictor(causal_input).squeeze(-1)  # (B, n_sample)

        # 反事实推理
        cf_input = torch.cat([state_enc, emb_a.mean(dim=0, keepdim=True).expand(B, -1)], dim=-1)
        counterfactual_state = self.counterfactual_head(cf_input)  # (B, hidden_dim)

        return {
            "state_encoding": state_enc,
            "causal_strengths": causal_strengths,
            "counterfactual_state": counterfactual_state,
        }

    # ── TrainableComponent 接口 ──

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        # [P726] 与装配配置 id 对齐：此前返回 "causal_reasoning"（≠ trainable_components.yaml
        # 与 module_registry 分片的 id "causal_reasoning_network"），导致注册 key 与配置 id
        # 不一致 → 装配实例表查找不到（P366 80 优化器组缺失根因之一）。已对齐。
        return "causal_reasoning_network"

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        if not hasattr(self, '_train_config'):
            self._train_config = ComponentTrainConfig(
                name="causal_reasoning",
                enabled=True,
                learning_rate=1e-4,
                weight_decay=1e-5,
                freeze=False,
                grad_clip=1.0,
                loss_weight=0.2,
                train_every_n_steps=1,
            )
        return self._train_config

    def is_trainable(self) -> bool:
        cfg = self.get_train_config()
        return cfg.enabled and not cfg.freeze

    def _predict_next_weight(self) -> float:
        """[P726] 感知预测损失权重（配置化 causal_reasoning.predict_next_weight，默认 0.5）"""
        if self._predict_cfg is None:
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                self._predict_cfg = load_yaml_config("unified_training").get("causal_reasoning", {})
            except Exception as e:  # noqa: BLE001 — L8 回退默认值
                logger.debug("_predict_next_weight 执行失败: %s", e)
                self._predict_cfg = {}
        return float(self._predict_cfg.get("predict_next_weight", 0.5))

    def _rollout_steps(self) -> int:
        """[P726 Phase B] 多步展开步数（配置化 causal_reasoning.rollout_steps，默认 2；
        1 = 退化为 Phase A 单步行为）"""
        if self._rollout_cfg is None:
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                self._rollout_cfg = load_yaml_config("unified_training").get("causal_reasoning", {})
            except Exception as e:  # noqa: BLE001 — L8 回退默认值
                logger.debug("_rollout_steps 执行失败: %s", e)
                self._rollout_cfg = {}
        return max(1, int(self._rollout_cfg.get("rollout_steps", 2)))

    def forward_rollout(self, state: torch.Tensor,
                        target: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """[P726 Phase B] 多步可微展开：预测-校正认知链。

        链式动力学（K=rollout_steps）：
          h_0 = state_encoder(state)
          第 1 步：pred_0 = next_state_predictor(h_0)；感知误差注入
                   h_1 = h_0 + transition(h_0) + corr_proj(pred_0 - target_h)
          后续步：pred_k = next_state_predictor(h_{k})，自回归推进
                   h_{k+1} = h_k + transition(h_k)
          链尾监督：pred_{K-1} 对齐真实感知 target —— 梯度必须经整条链
          （transition×K + corr + predictor×K + state_encoder）回传，链上全部可训练。

        返回：state_encoding（链尾 h_K）+ 每步预测列表 + 链上中间状态。
        K=1 时退化为单步（与 Phase A 等价）。
        """
        steps = self._rollout_steps()
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if state.size(-1) != self.input_dim:
            if not hasattr(self, '_input_proj') or self._input_proj.in_features != state.size(-1):
                self._input_proj = nn.Linear(state.size(-1), self.input_dim, device=state.device)
            state = self._input_proj(state)

        h = self.state_encoder(state)  # (B, hidden_dim)
        preds = []
        states = [h]

        tdim = target.size(-1) if (target is not None and torch.is_tensor(target)) else None
        if tdim is not None and tdim != self.hidden_dim:
            if (self._target_to_hidden_proj is None
                    or self._target_to_hidden_proj.in_features != tdim):
                self._target_to_hidden_proj = nn.Linear(tdim, self.hidden_dim, device=h.device)
            target_h = self._target_to_hidden_proj(target.float())
        else:
            target_h = target.float() if target is not None else None

        for k in range(steps):
            pred_k = self.next_state_predictor(h)
            preds.append(pred_k)
            if k == 0 and target_h is not None:
                correction = self._corr_proj(pred_k - target_h)
            else:
                correction = 0.0
            h = h + self.transition_layer(h) + correction
            states.append(h)

        return {
            "state_encoding": h,          # 链尾状态（供下游/反事实）
            "preds": preds,               # 每步感知预测
            "chain_states": states,       # 链上全部状态
        }

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """标准训练接口：因果预测损失 + 反事实一致性损失 + [P726] 感知预测损失"""
        state = batch.get("brain_state")
        if state is None:
            state = batch.get("hidden_state")
        if state is None:
            state = batch.get("latent_state")
        if state is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )

        result = self.forward(state)

        # 因果预测损失：强度应在合理范围（自监督：均值0.5）
        causal_loss = nn.functional.mse_loss(
            result["causal_strengths"],
            torch.full_like(result["causal_strengths"], 0.5),
        )

        # 反事实一致性：反事实状态应与原状态不同但接近
        cf_diff = (result["counterfactual_state"] - result["state_encoding"]).norm(dim=-1)
        cf_loss = torch.mean((cf_diff - 0.5) ** 2)  # 期望差异约0.5

        # 稀疏性正则：概念嵌入应稀疏
        sparsity_loss = torch.mean(torch.abs(self.concept_embeddings.weight))

        total_loss = causal_loss + 0.3 * cf_loss + 0.01 * sparsity_loss

        # [P726] 感知预测目标：推理链 → 预测真实感知特征（可微推理链最小监督）。
        # 目标 = batch["vision"]（P715 修正后 vision=visual_features 编码特征 (B,128)，真实感知）。
        # Phase B（多步）：K=rollout_steps 步预测-校正链；第 1 步对齐真实感知（teacher forcing），
        # 后续步自回归推进（梯度经整条链回传）；K=1 退化为 Phase A 单步。
        # 无真实感知目标（合成回退/感知源空）→ 如实降级，原损失路径，metrics 标记 no_vision_target。
        predict_next_loss = None
        rollout_steps = self._rollout_steps()
        target = batch.get("vision")
        if target is None:
            target = batch.get("visual_features")
        if target is not None and torch.is_tensor(target):
            target = target.detach().float()
            if target.dim() == 1:
                target = target.unsqueeze(0)
            if rollout_steps <= 1:
                # 退化路径（Phase A 行为）：单步预测
                pred = self.next_state_predictor(result["state_encoding"])
                tdim = target.size(-1)
                if pred.size(-1) != tdim:
                    if (self._predict_out_proj is None
                            or self._predict_out_proj.out_features != tdim):
                        self._predict_out_proj = nn.Linear(
                            pred.size(-1), tdim, device=pred.device)
                    pred = self._predict_out_proj(pred)
                predict_next_loss = nn.functional.mse_loss(pred, target)
            else:
                # Phase B 多步 rollout：预测-校正认知链，链尾监督。
                # 梯度必须经整条链（transition×K + corr + predictor×K + state_encoder）回传，
                # 链上全部参数可训练（可微推理链本质）。
                chain = self.forward_rollout(result["state_encoding"], target)
                tdim = target.size(-1)
                pred_final = chain["preds"][-1]  # 链尾预测（依赖全部链步骤）
                p = pred_final
                if p.size(-1) != tdim:
                    if (self._predict_out_proj is None
                            or self._predict_out_proj.out_features != tdim):
                        self._predict_out_proj = nn.Linear(
                            p.size(-1), tdim, device=p.device)
                    p = self._predict_out_proj(p)
                predict_next_loss = nn.functional.mse_loss(p, target)
            if predict_next_loss is not None:
                total_loss = total_loss + self._predict_next_weight() * predict_next_loss

        metrics = {
            "causal_loss": float(causal_loss.item()),
            "counterfactual_loss": float(cf_loss.item()),
            "sparsity_loss": float(sparsity_loss.item()),
            "mean_causal_strength": float(result["causal_strengths"].mean().item()),
            "n_concepts": float(self.n_concepts),
            "predict_next_loss": float(predict_next_loss.item()) if predict_next_loss is not None else None,
            "rollout_steps": float(rollout_steps),
            "status": "trained",
        }
        if predict_next_loss is None:
            metrics["status"] = "no_vision_target"

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "causal_prediction": causal_loss,
                "counterfactual_consistency": cf_loss,
            },
        )


# ==================================================================
# 注意力脑区：独立注意力网络
# ==================================================================

    def get_state(self, batch_size: int = 2) -> "torch.Tensor":
        """[P177] 返回脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）"""
        import torch
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            device = next(self.parameters()).device if any(True for _ in self.parameters()) else "cpu"
            self._state_embedding = torch.nn.Parameter(
                torch.randn(1, 256, device=device) * 0.02
            )
        return self._state_embedding.expand(batch_size, -1)


class AttentionNetwork(nn.Module):
    """注意力网络 — 注意力脑区核心

    复用已有FourHeadAttention（语言模型已使用，不重复实现），
    作为独立的多模态注意力组件。

    架构：
      - input_proj: 多模态特征投影到d_model
      - four_head_attention: 四头注意力（复用）
      - output_proj: 注意力输出投影
    """

    def __init__(self, input_dim: int = 256, d_model: int = 512, num_heads: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_heads = num_heads

        # 输入投影
        self.input_proj = nn.Linear(input_dim, d_model)

        # 复用已有FourHeadAttention
        try:
            from common.L4_1_models.transformer.four.head.compat import FourHeadAttention
            self.four_head_attention = FourHeadAttention(
                d_model=d_model,
                d_k=d_model // num_heads,
                num_heads=num_heads,
                dropout=0.1,
            )
            self._use_four_head = True
        except Exception as e:
            logger.debug("FourHeadAttention加载失败，使用标准注意力: %s", e)
            self.four_head_attention = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=0.1,
                batch_first=True,
            )
            self._use_four_head = False

        # 输出投影
        self.output_proj = nn.Linear(d_model, input_dim)

        # 注意力门控
        self.attention_gate = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播：多模态特征→注意力加权

        Args:
            x: 输入特征 (B, seq_len, input_dim) 或 (B, input_dim)

        Returns:
            dict: attended_output, attention_weights, gate
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, input_dim)

        # 动态维度投影
        if x.size(-1) != self.input_dim:
            if not hasattr(self, '_dynamic_proj') or self._dynamic_proj.in_features != x.size(-1):
                self._dynamic_proj = nn.Linear(x.size(-1), self.input_dim, device=x.device)
            x = self._dynamic_proj(x)

        # 投影到d_model
        x_proj = self.input_proj(x)  # (B, seq_len, d_model)

        # 四头注意力
        if self._use_four_head:
            attn_result = self.four_head_attention(x_proj)  # 返回 (output, info) 元组
            if isinstance(attn_result, tuple):
                attn_output = attn_result[0]
            else:
                attn_output = attn_result
            attn_weights = None  # FourHeadAttention可能不返回weights
        else:
            attn_output, attn_weights = self.four_head_attention(
                x_proj, x_proj, x_proj,
            )

        # 注意力门控
        gate = self.attention_gate(attn_output)  # (B, seq_len, 1)
        gated_output = attn_output * gate

        # 输出投影
        output = self.output_proj(gated_output)  # (B, seq_len, input_dim)

        return {
            "attended_output": output.squeeze(1) if output.size(1) == 1 else output,
            "attention_weights": attn_weights,
            "gate": gate.squeeze(-1),
        }

    # ── TrainableComponent 接口 ──

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        return "attention_network"

    def get_state(self, batch_size: int = 2):
        """[P177] 返回注意力脑区状态（优先用最近forward输出，否则用可学习嵌入）"""
        import torch
        if hasattr(self, "_last_attended_output") and self._last_attended_output is not None:
            out = self._last_attended_output
            if out.dim() == 3:
                out = out.mean(dim=1)
            if out.shape[0] != batch_size:
                out = out[:1].expand(batch_size, -1)
            return out
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            device = next(self.parameters()).device
            self._state_embedding = torch.nn.Parameter(torch.randn(1, 256, device=device) * 0.02)
        return self._state_embedding.expand(batch_size, -1)

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        if not hasattr(self, '_train_config'):
            self._train_config = ComponentTrainConfig(
                name="attention_network",
                enabled=True,
                learning_rate=1e-4,
                weight_decay=1e-5,
                freeze=False,
                grad_clip=1.0,
                loss_weight=0.2,
                train_every_n_steps=1,
            )
        return self._train_config

    def is_trainable(self) -> bool:
        cfg = self.get_train_config()
        return cfg.enabled and not cfg.freeze

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """标准训练接口：注意力重建损失 + 门控稀疏性 + Q/K 梯度保障"""
        x = batch.get("multimodal_features")
        if x is None:
            x = batch.get("brain_state")
        if x is None:
            x = batch.get("hidden_state")
        if x is None:
            return TrainStepResult(
                loss=torch.tensor(0.0, requires_grad=True),
                metrics={"status": "no_input"},
                auxiliary_losses={},
            )

        # 构造多 token 序列输入，确保 Q/K 注意力路径有梯度
        # （seq_len=1 时 softmax 输出恒为 1.0，Q/K 梯度为 0）
        if x.dim() == 2:
            x_input = torch.stack([x, x + 0.01 * torch.randn_like(x)], dim=1)  # (B, 2, D)
        else:
            x_input = x

        result = self.forward(x_input)

        # 重建损失：注意力输出应接近输入（自监督）
        attended = result["attended_output"]
        if attended.dim() == 3:
            target = x_input.mean(dim=1) if x.dim() == 2 else x.mean(dim=1)
            attended = attended.mean(dim=1)
            # [P714] 投影空间对齐：2D 输入 stack 后经动态投影（5→128），target 须映射到同空间
            # （此前 target 停留在原始 5 维 → mse_loss (128) vs (5) 崩）
            if hasattr(self, '_dynamic_proj') and target.shape[-1] != attended.shape[-1]:
                target = self._dynamic_proj(target)
        else:
            target = x if x.dim() == 2 else x.squeeze(1) if x.size(1) == 1 else x.mean(dim=1)
        recon_loss = nn.functional.mse_loss(attended, target)

        # 门控稀疏性：注意力应选择性关注
        gate_sparsity = torch.mean(result["gate"])

        # 多样性正则：输出应有变化
        output_std = torch.std(result["attended_output"])
        diversity_loss = -output_std  # 最大化多样性

        total_loss = recon_loss + 0.1 * gate_sparsity + 0.01 * diversity_loss

        metrics = {
            "reconstruction_loss": float(recon_loss.item()),
            "gate_sparsity": float(gate_sparsity.item()),
            "output_diversity": float(output_std.item()),
            "mean_gate": float(result["gate"].mean().item()),
            "use_four_head": float(self._use_four_head),
            "status": "trained",
        }

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "attention_reconstruction": recon_loss,
                "gate_sparsity": gate_sparsity,
            },
        )


# ==================================================================
# 注册函数
# ==================================================================

def register_reasoning_network(
    input_dim: int = 256,
    hidden_dim: int = 128,
    n_concepts: int = 32,
) -> CausalReasoningNetwork:
    """创建并注册因果推理网络到全脑训练引擎"""
    component = CausalReasoningNetwork(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_concepts=n_concepts,
    )
    registry = ComponentRegistry.get_instance()
    try:
        registry.register(component)
        params = sum(p.numel() for p in component.parameters())
        logger.info("因果推理网络已注册: concepts=%d, params=%d", n_concepts, params)
    except ValueError as e:
        logger.warning("register_reasoning_network 执行失败: %s", e)
        logger.debug("因果推理网络已注册，跳过")
    return component


def register_attention_network(
    input_dim: int = 256,
    d_model: int = 512,
    num_heads: int = 4,
) -> AttentionNetwork:
    """创建并注册注意力网络到全脑训练引擎"""
    component = AttentionNetwork(
        input_dim=input_dim,
        d_model=d_model,
        num_heads=num_heads,
    )
    registry = ComponentRegistry.get_instance()
    try:
        registry.register(component)
        params = sum(p.numel() for p in component.parameters())
        logger.info("注意力网络已注册: heads=%d, params=%d", num_heads, params)
    except ValueError as e:
        logger.warning("register_attention_network 执行失败: %s", e)
        logger.debug("注意力网络已注册，跳过")
    return component
