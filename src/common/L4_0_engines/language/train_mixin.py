# -*- coding: utf-8 -*-
"""TrainMixin — FourHeadLanguageModel 训练接口

从 FourHeadLanguageModel 拆分（2026-09-18），负责：
- get_trainable_params / get_component_name：TrainableComponent 接口
- get_default_train_config / get_train_config / is_trainable / set_train_config：训练配置
- train_step：单步训练（由 WholeBrainTrainingEngine 调用）
- _gate_warmup_loss / _load_balance_loss：辅助损失

依赖主类持有：forward() / cognitive_gate / awareness_gate / awareness_matrix / _train_config
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

_logger = logging.getLogger("FourHeadLanguageModel.Train")


class TrainMixin:
    """训练接口 Mixin

    用法：主类继承本 Mixin，即可获得 TrainableComponent 协议能力。
    依赖主类持有 forward() / cognitive_gate / awareness_gate 等实例属性。
    """

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "language_four_head"

    def get_default_train_config(self) -> ComponentTrainConfig:
        """获取默认训练配置（TrainableComponent协议要求）"""
        return ComponentTrainConfig(
            name="language_four_head",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        return self._train_config

    def is_trainable(self) -> bool:
        """检查组件是否可训练"""
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0

    def set_train_config(self, config: ComponentTrainConfig):
        """设置训练配置"""
        self._train_config = config

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """
        执行单步训练（由WholeBrainTrainingEngine调用）

        Args:
            batch: 训练数据批次，包含：
                - input_ids: (batch, seq_len)
                - labels: (batch, seq_len)
                - head_signals: 四头监督信号（可选）
                - prefix: (batch, prefix_len, d_model) 多模态感知前缀（可选）
            global_step: 全局训练步数

        Returns:
            TrainStepResult
        """
        # [P646] 缺 input_ids 容错：原硬下标 batch["input_ids"] 缺键即 KeyError，被外层
        # training_step_mixin 记 WARNING「训练失败」（异常形态）。现与 bridge 一致——
        # 缺键时返回零 loss 优雅跳过（metrics 带 status=skipped），不再抛异常。
        # 有 input_ids 时后续逻辑完全不变（非零 loss 路径不动）。
        input_ids = batch.get("input_ids")
        if input_ids is None:
            return TrainStepResult(
                loss=torch.tensor(0.0),
                metrics={"lm_loss": 0.0, "status": "skipped", "reason": "no_input_ids"},
                auxiliary_losses={},
            )
        labels = batch.get("labels")
        prefix = batch.get("prefix")  # 多模态感知前缀
        multi_source_inputs = batch.get("multi_source_inputs")  # [P177] 全脑多源输入

        # [P427] 总线回退组装：batch 未显式携带多源输入时，尝试从共享潜空间组装
        # （读各脑区 language_branch 配置 → SharedLatentSpace → 维度校验 → multi_source_inputs）
        # L8：任何失败静默降级为 None，不影响原有训练逻辑；无启用源时返回 {}（等价 None）
        # [P714] 张量歧义修复：multi_source_inputs 为多元素 Tensor 时 `not` 直接报 Boolean 歧义
        # （合成管线批次喂入 (B,seq,D) 张量），显式判空：None / 空 tensor / 空 list/dict 均视为缺
        if multi_source_inputs is None or (
            isinstance(multi_source_inputs, torch.Tensor) and multi_source_inputs.numel() == 0
        ) or multi_source_inputs == [] or multi_source_inputs == {}:
            try:
                from common.L4_1_models.multimodal.multimodal_input_assembler import (
                    assemble_multimodal_inputs,
                )
                multi_source_inputs = assemble_multimodal_inputs() or None
            except Exception as e:
                _logger.error("train_step 执行失败: %s", e)
                multi_source_inputs = None

        # [P739] 训练前后对比观测：训练前 no_grad 前向（CE 主 loss）——零训练行为回归（观测不参与梯度/优化）
        _p739_pre = None
        try:
            with torch.no_grad():
                _, _p739_pre, _ = self.forward(
                    input_ids, labels, prefix=prefix, multi_source_inputs=multi_source_inputs
                )
            if _p739_pre is not None:
                _p739_pre = _p739_pre.item()
        except Exception as _e:  # noqa: BLE001 — L8 观测失败不影响训练
            _p739_pre = None

        logits, loss, meta = self.forward(
            input_ids, labels, prefix=prefix, multi_source_inputs=multi_source_inputs
        )

        metrics = {
            "lm_loss": loss.item() if loss is not None else 0.0,
            "perplexity": torch.exp(loss).item() if loss is not None else 0.0,
            "prefix_used": meta.get("prefix_used", False),
            "prefix_len": meta.get("prefix_len", 0),
        }

        # 四头路由负载均衡损失
        if "router_probs" in meta["cognitive_outputs"]:
            router_probs = meta["cognitive_outputs"]["router_probs"]
            load_balance_loss = self._load_balance_loss(router_probs)
            metrics["load_balance_loss"] = load_balance_loss.item()
            if loss is not None:
                loss = loss + 0.01 * load_balance_loss

        # [P211] 门控预热损失：鼓励认知层和意识矩阵门控随训练逐渐增大
        gate_warmup_loss = self._gate_warmup_loss(global_step)
        metrics["gate_warmup_loss"] = gate_warmup_loss.item()
        metrics["cognitive_gate"] = torch.sigmoid(self.cognitive_gate).item()
        metrics["awareness_gate"] = torch.sigmoid(self.awareness_gate).item()
        if loss is not None:
            loss = loss + 0.05 * gate_warmup_loss

        # [P392] 知识蒸馏损失：学习逼近标准层 hidden states
        # 标准层（Qwen）是已冻结的知识源，四头层通过蒸馏把知识学过来
        distill_loss = None
        standard_hidden = batch.get("standard_hidden_states", None)
        if standard_hidden is not None:
            try:
                # 四头层自己的 hidden states
                four_head_hidden = meta["awareness_state"].get("focused", None)
                if four_head_hidden is not None:
                    # 维度对齐：如果 batch 维不匹配，取最后一个 token
                    if four_head_hidden.dim() == 3:
                        four_head_hidden = four_head_hidden[:, -1, :]
                    if standard_hidden.dim() == 3:
                        standard_hidden = standard_hidden[:, -1, :]
                    
                    # 计算 MSE 蒸馏损失
                    distill_loss = F.mse_loss(four_head_hidden, standard_hidden)
                    metrics["distill_loss"] = distill_loss.item()
                    if loss is not None:
                        loss = loss + 0.1 * distill_loss  # 蒸馏权重 0.1
            except Exception as _e:
                _logger.debug("[P392] 蒸馏损失计算失败: %s", str(_e)[:80])

        auxiliary_losses = {}
        if "load_balance_loss" in metrics:
            auxiliary_losses["load_balance"] = torch.tensor(metrics["load_balance_loss"], device=input_ids.device)
        auxiliary_losses["gate_warmup"] = gate_warmup_loss
        if distill_loss is not None:
            auxiliary_losses["knowledge_distillation"] = distill_loss

        # [P424] 品牌多代接入：GenerationCurriculum teacher 软标签蒸馏（子集空间 KL，L1 零成本对齐）
        # alpha=1.0 → 纯 KL（CE 已由 forward 主 loss 承担）；teacher 只读，weight 配置化
        # w_decay_steps>0 → KL 权重随 global_step 衰减（P424 9.10 组 F：800 衰减+后段纯 CE，
        # 吸收知识后释放拟合空间，留出集 PPL ÷3.8）；衰减到 0 后跳过蒸馏块（省 teacher 开销）
        # w_decay_mode: linear=线性衰减 | cosine=余弦衰减（末端平滑趋 0，P424 9.13 消除切换尖峰）
        gen_distill_loss = None
        decay = getattr(self, "_generation_distill_w_decay", 0)
        if decay > 0:
            t = min(int(global_step), decay)
            if getattr(self, "_generation_distill_w_mode", "cosine") == "linear":
                w_now = self._generation_distill_weight * (1.0 - t / decay)
            else:  # cosine：末端平滑趋 0，无切换尖峰
                import math as _math
                w_now = self._generation_distill_weight * 0.5 * (
                    1.0 + _math.cos(_math.pi * t / decay))
            if int(global_step) >= decay:
                w_now = 0.0
        else:
            w_now = self._generation_distill_weight
        if getattr(self, "_generation_distill_enabled", False) and w_now > 0:
            try:
                if self._gc is None:
                    # 默认读完整 curriculum 配置（登记三代）；覆盖参数由 _generation_distill_cfg 提供
                    from common.L2_0_tools.modeling.weights.generation_curriculum import GenerationCurriculum
                    self._gc = GenerationCurriculum()
                gen_id = str(self._generation_distill_cfg.get("teacher_gen", "qwen2.5-0.5b"))
                sub_ids = self._compact_map_ids(input_ids)                 # 原空间 → 子集
                sub_labels = (self._compact_map_ids(labels)
                              if labels is not None else sub_ids)
                gen_distill_loss = self._gc.distill_loss(
                    logits, gen_id, sub_ids, sub_labels,
                    temperature=float(self._generation_distill_cfg.get("temperature", 2.0)),
                    alpha=1.0)
                metrics["gen_distill_loss"] = gen_distill_loss.item()
                metrics["gen_distill_w"] = round(w_now, 4)
                if loss is not None:
                    loss = loss + w_now * gen_distill_loss
                auxiliary_losses["generation_distill"] = gen_distill_loss
            except Exception as _e:  # noqa: BLE001 — L8 teacher 缺失/加载失败不阻塞训练
                _logger.debug("[P424] 代际蒸馏损失跳过: %s", str(_e)[:100])

        # [P209/#4] 配置化统一步进驱动：已绑定且 step_hook_enabled 时调用 on_step_end
        _mgr = getattr(self, "_context_lifecycle", None)
        if _mgr is not None and getattr(self, "_lifecycle_step_hook", False):
            try:
                _mgr.on_step_end(
                    int(global_step),
                    float(loss.item()) if loss is not None else 0.0)
            except Exception as _e:  # noqa: BLE001 — L8 钩子失败不影响训练
                _logger.debug("上下文生命周期 step 钩子跳过: %s", str(_e)[:100])

        # [P739] 训练前后对比观测：训练后 no_grad 前向——净下降（pre−post）——日志证据（轮内净下降观测指标）
        _p739_post = None
        try:
            with torch.no_grad():
                _, _p739_post, _ = self.forward(
                    input_ids, labels, prefix=prefix, multi_source_inputs=multi_source_inputs
                )
            if _p739_post is not None:
                _p739_post = _p739_post.item()
        except Exception as _e:  # noqa: BLE001 — L8 观测失败不影响训练
            _p739_post = None
        if _p739_pre is not None and _p739_post is not None:
            metrics["p739_pre_loss"] = _p739_pre
            metrics["p739_post_loss"] = _p739_post
            metrics["p739_net_drop"] = _p739_pre - _p739_post

        return TrainStepResult(
            loss=loss if loss is not None else torch.tensor(0.0, device=input_ids.device),
            metrics=metrics,
            auxiliary_losses=auxiliary_losses,
            logits=logits.detach(),
            hidden_states=meta["awareness_state"].get("focused", torch.zeros(1, device=input_ids.device)).detach(),
        )

    def _gate_warmup_loss(self, global_step: int, warmup_steps: int = 500,
                          init_gate: float = 0.12, target_gate: float = 0.5) -> torch.Tensor:
        """[P211] 门控预热损失

        训练初期认知层和意识矩阵门控保持低值（不干扰标准层），
        随训练进行线性增长到目标值，确保认知通路逐渐参与梯度流动。

        Args:
            global_step: 当前训练步数
            warmup_steps: 预热步数，超过后目标值固定为target_gate
            init_gate: 初始目标门控值（sigmoid(-2)≈0.12）
            target_gate: 目标门控值
        Returns:
            门控预热损失（需最小化）
        """
        progress = min(global_step / max(warmup_steps, 1), 1.0)
        target = init_gate + (target_gate - init_gate) * progress
        cognitive_g = torch.sigmoid(self.cognitive_gate)
        awareness_g = torch.sigmoid(self.awareness_gate)
        # 鼓励两个门控向目标值靠近
        return (cognitive_g - target).pow(2) + (awareness_g - target).pow(2)

    @staticmethod
    def _load_balance_loss(router_probs: torch.Tensor) -> torch.Tensor:
        """计算MoE负载均衡损失"""
        # router_probs: (batch, seq_len, num_experts)
        num_experts = router_probs.shape[-1]
        # 每个专家的平均选择概率（加epsilon防止log(0)=-inf）
        avg_probs = router_probs.mean(dim=(0, 1)).clamp(min=1e-8)  # (num_experts,)
        # 目标：均匀分布
        target = torch.ones_like(avg_probs) / num_experts
        # KL散度
        return F.kl_div(avg_probs.log(), target, reduction="batchmean")
