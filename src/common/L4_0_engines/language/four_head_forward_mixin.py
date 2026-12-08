# -*- coding: utf-8 -*-
"""
FourHeadLanguageModel 前向 Mixin — P168 代码长度治理提取

从 four_head_model.py 提取：
  - _build_freq_cis / _compute_adaptive_loops / record_loop_loss / should_extend_dimensions / forward
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger("FourHeadLanguageModel")


def _stable_hard_target_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """[C1修复] 数值稳定 hard-target CE（arXiv 2610.31642 式(5)(6)）。

    数学上等价 ``F.cross_entropy(label_smoothing=0)``，但每样本损失写成：
        loss_i = log(1 + Σ_{j≠t} exp(z_j − z_t))
               = softplus(logsumexp_{j≠t}(z_j − z_t))
    其中 logsumexp 显式减 max（torch.logsumexp 内部实现）、目标槽 mask 为
    -inf 排除出 logsumexp；softplus 小分支用 ``log1p(exp(s))`` 而非
    ``log(1+exp(s))``。这样 margin m ≳ 16.6 时 fp32 不再把 ``1+e^{-m}``
    舍入为 1.0——损失值与目标梯度保持 e^{-m} 量级（Softmax Collapse 根除）；
    autodiff 自然给出目标梯度 −e^{-m}/(1+e^{-m})，整批梯度有符号和恒为 0。

    参数语义与 F.cross_entropy 对齐：reduction ∈ {mean, sum, none}，
    ignore_index 位置不计损失也不计入 mean 分母。
    """
    if label_smoothing and label_smoothing > 0.0:
        raise NotImplementedError(
            "stable hard-target CE: label_smoothing>0 未实装；"
            "当前全库实装 0.0（train_infer_loop.yaml L104-107），"
            "如需开启请补标准 label smoothing 公式并加隔离探针验证。"
        )
    logits = logits.float()
    num_classes = logits.size(-1)
    valid_mask = target != ignore_index  # [N]
    v_logits = logits[valid_mask]        # [V, C]
    v_target = target[valid_mask]        # [V]
    if v_logits.numel() == 0:
        return logits.sum() * 0.0
    z_t = v_logits.gather(-1, v_target.unsqueeze(-1)).squeeze(-1)  # [V]
    # logsumexp over j≠t：目标槽置 -inf 排除（torch.logsumexp 内部显式减 max）
    neg_inf = torch.finfo(v_logits.dtype).min
    slot_idx = torch.arange(num_classes, device=v_logits.device).unsqueeze(0)
    masked = v_logits.masked_fill(slot_idx == v_target.unsqueeze(-1), neg_inf)
    lse_other = torch.logsumexp(masked, dim=-1)  # [V]
    s = lse_other - z_t                          # [V]（margin = -s）
    # softplus(s) 稳定计算：s 大正值走恒等分支；否则 log1p(exp(s))（小量不与 1 相加）
    per_sample = torch.where(
        s > 20.0,
        s,
        torch.log1p(torch.exp(s)),
    )
    if reduction == "none":
        out = logits.new_zeros(target.shape[0])
        out[valid_mask] = per_sample
        return out
    if reduction == "sum":
        return per_sample.sum()
    return per_sample.mean()


class FourHeadForwardMixin:
    """四头语言模型前向 Mixin：freq_cis + 自适应循环 + forward + [P421] 循环权重注入器绑定"""

    def bind_loop_weight_injector(self, injector) -> None:
        """[P421] 绑定 P331 循环权重注入器（mapped 模式真加载）

        推理时（eval）：forward 每轮循环切换到第三方模型的对应权重组
        （6 层实例化 × 4 循环 = 24 虚拟层 = 24 第三方层，输出与直灌等价）。
        训练时（training）：忽略注入器，用本地层权重循环训练（P295 语义）。
        """
        self._loop_weight_injector = injector
        logger.info("[P421] 循环权重注入器已绑定（mapped 模式，推理切换第三方权重）")

    def unbind_loop_weight_injector(self) -> None:
        self._loop_weight_injector = None
        logger.info("[P421] 循环权重注入器已解绑")

    def _build_freq_cis(self, seq_len: int, head_dim: int) -> torch.Tensor:
        """构建RoPE频率张量（Qwen2.5: freq_base=1000000）"""
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(seq_len).float()
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        return torch.stack([freqs.cos(), freqs.sin()], dim=-1)

    def _compute_adaptive_loops(self, x):
        """[P169+P324] 计算自适应循环次数（多维：复杂度+硬件+阶段+Loss）"""
        if self.loop_controller is None:
            return self.num_loops

        # 训练step递增
        if self.training and self._current_step is not None:
            self._current_step += 1

        # [P324-1] 硬件资源因子（显存紧张则减少循环；[P421] 支持 CUDA + XPU，占用过半强减）
        hardware_factor = 1.0
        if self._hardware_aware:
            try:
                if torch.cuda.is_available():
                    mem_gb = torch.cuda.memory_allocated() / 1024**3
                    hardware_factor = max(0.3, 1.0 - (mem_gb / self.gpu_memory_threshold_gb) * 2)
                elif hasattr(torch, "xpu") and torch.xpu.is_available():
                    # [P421] Intel Arc XPU：占用过半 → 强减循环（硬件平衡点）
                    mem_gb = torch.xpu.memory_allocated() / 1024**3
                    hardware_factor = max(0.3, 1.0 - (mem_gb / self.gpu_memory_threshold_gb) * 2)
            except Exception as e:
                logger.warning("_compute_adaptive_loops 执行失败: %s", e)

        # [P324-2] 训练阶段因子（warmup少，后期多）
        stage_factor = 1.0
        if self._stage_aware and self._current_step is not None:
            step = self._current_step
            if step < self.loop_warmup_steps:
                stage_factor = self._warmup_loops / self.max_loops
            elif step < self._late_start_step:
                stage_factor = self._mid_loops / self.max_loops
            else:
                stage_factor = self._late_loops / self.max_loops

        # [P324-3] Loss因子（平台期加循环，下降快减循环）
        loss_factor = 1.0
        if self._loss_aware and len(self._loss_history) >= 20:
            recent = self._loss_history[-10:]
            old = self._loss_history[-20:-10]
            old_avg = sum(old) / len(old)
            new_avg = sum(recent) / len(recent)
            if old_avg > 0:
                decrease_rate = (old_avg - new_avg) / old_avg
                if decrease_rate < 0.01:
                    loss_factor = 1.2  # 平台期加循环
                elif decrease_rate > 0.05:
                    loss_factor = 0.8  # 下降快减循环

        # 输入复杂度评估（[P421] 启发式兜底 + controller 学习调优）
        # 未训练时 controller 输出≈0.5 无区分度 → 用统计量启发式保证有区分度
        pooled_mean = x.mean(dim=1)
        pooled_max = x.max(dim=1).values
        pooled_std = x.std(dim=1)
        complexity_features = pooled_mean + pooled_max + pooled_std
        ctrl = self.loop_controller(complexity_features).mean().item()
        # [P421] 启发式：用跨 token 差异范数（重复 token→0，随机 token→大）
        # baseline = 随机初始化 embedding 的单 token 向量范数期望（std=0.02, d_model）
        baseline = 0.02 * (self.d_model ** 0.5)
        diff = 0.0
        try:
            diff = (x[:, 1:] - x[:, :-1]).norm(dim=-1).mean().item()
        except Exception as e:
            logger.warning("_compute_adaptive_loops 执行失败: %s", e)
        heuristic = float(torch.clamp(torch.tensor(diff / (baseline * 2 + 1e-8)), 0.0, 1.0).item())
        complexity_factor = 0.6 * heuristic + 0.4 * ctrl

        # 综合加权（[P421] 协调：复杂度35% + 硬件30% + 阶段20% + Loss15%）
        combined_factor = (
            0.35 * complexity_factor +
            0.30 * hardware_factor +
            0.20 * stage_factor +
            0.15 * min(1.0, loss_factor * 0.8)
        )

        raw_num_loops = int(torch.ceil(torch.tensor(combined_factor) * self.max_loops).item())
        raw_num_loops = max(1, min(raw_num_loops, self.max_loops))

        # [P324-4] 维度扩展计数器
        if self._dim_extension_enabled and self.training:
            # [P421] 放宽触发：接近上限（max_loops-2）即计数（原始 max_loops 太难达到）
            if raw_num_loops >= self.max_loops - 2:
                self._dim_extension_counter += 1
            else:
                self._dim_extension_counter = max(0, self._dim_extension_counter - 1)

        # 循环次数平滑（[P421] 0.5 + round：int截断导致 4.6→4 死锁，round 才收敛到 raw）
        if self.training and self._last_num_loops is not None:
            smoothed_num_loops = int(
                round(self.loop_smoothing_factor * self._last_num_loops +
                      (1 - self.loop_smoothing_factor) * raw_num_loops)
            )
            smoothed_num_loops = max(1, min(smoothed_num_loops, self.max_loops))
            self._last_num_loops = smoothed_num_loops
            return smoothed_num_loops

        self._last_num_loops = raw_num_loops
        return raw_num_loops

    def record_loop_loss(self, loss: float):
        """[P324] 记录训练Loss（供Loss自适应使用）"""
        self._loss_history.append(loss)
        if len(self._loss_history) > self._loss_history_size:
            self._loss_history.pop(0)

    def should_extend_dimensions(self, current_d_model: int, max_d_model: int = 512):
        """[P324] 判断是否需要扩展维度"""
        if not self._dim_extension_enabled:
            return False, current_d_model
        if self._dim_extension_counter >= self._dim_extension_threshold and current_d_model < max_d_model:
            new_dim = min(current_d_model * 2, max_d_model)
            return True, new_dim
        return False, current_d_model
    
    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None,
                prefix: Optional[torch.Tensor] = None,
                multi_source_inputs: Optional[Dict[str, torch.Tensor]] = None,
                past_kv: Optional[List] = None, use_cache: bool = False,
                return_past: bool = False
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """
        I头旁路架构：
          输入 → Embedding → [感知前缀拼接] → 标准Transformer骨干 → ┬→ lm_head → 生成文本
                                                                       └→ I头 → 意图向量 → 认知意识矩阵 → 意识反馈（门控反哺）

        Args:
            input_ids: (batch, seq_len)
            labels: (batch, seq_len) 可选，用于计算损失
            prefix: (batch, prefix_len, d_model) 可选，多模态感知前缀（来自感知引擎）
            multi_source_inputs: 可选，全脑多源输入字典 {源名: (batch, dim)}
                传入认知意识矩阵作为全局工作空间输入
        Returns:
            logits: (batch, seq_len, vocab_size) 仅文本部分的logits
            loss: 可选，语言建模损失
            meta: 包含意图输出和意识状态的字典
        """
        batch_size, seq_len = input_ids.shape
        prefix_len = prefix.shape[1] if prefix is not None else 0

        # [P423] 维度扩展执行器（列轴）：训练时检查判定器 → 触发残差流扩展
        #   head_dim 固定（RoPE 几何不变），扩展后循环机制继续工作
        if getattr(self, "_dim_extension_enabled", False) and self.training:
            self._maybe_extend_dimensions()

        # [T5/P423] 活跃子词表：原 BPE 空间 → 子集索引（labels 同映射，-100 保留）
        if getattr(self, "_compact_enabled", False):
            input_ids = self._compact_map_ids(input_ids)
            if labels is not None:
                labels = self._compact_map_ids(labels)

        # [P223] 阶段异构精度调度：根据序列长度判断 Prefill/Decode 阶段
        try:
            total_len = prefix_len + seq_len
            # 简单判断：序列长度 > 1 就是 Prefill，=1 就是 Decode
            phase = "prefill" if total_len > 1 else "decode"
            if hasattr(self, 'apply_phase_policy'):
                self.apply_phase_policy(phase)
        except Exception as e:
            logger.warning("forward 执行失败: %s", e)

        # Embedding
        x = self.embedding(input_ids)
        x = self.dropout(x)

        # 拼接感知前缀（多模态上下文注入）
        if prefix is not None:
            x = torch.cat([prefix, x], dim=1)  # (batch, prefix_len + seq_len, d_model)

        total_len = prefix_len + seq_len

        # 因果掩码（必须是float类型，上三角为-inf，下三角和对角线为0）
        mask = torch.triu(torch.full((total_len, total_len), float("-inf"), device=input_ids.device), diagonal=1)

        # [P169] 确定循环次数（支持自适应循环）
        # [P223] 联动 PhaseAdaptiveMixin：Prefill 少循环，Decode 多循环
        if self.adaptive_loops and self.training:
            current_num_loops = self._compute_adaptive_loops(x)
            # [P223] Prefill 阶段（长序列）少循环（省算力），Decode 阶段（短序列）多循环（保准确率）
            try:
                phase = getattr(self, '_current_phase', 'prefill')
                # 从配置读循环次数缩放因子，默认 prefill=0.5, decode=2.0
                loop_factor = getattr(self, '_phase_loop_factors', {}).get(phase, 1.0)
                if phase == 'prefill':
                    # Prefill：理解输入，少循环几次就够了
                    current_num_loops = max(1, int(current_num_loops * loop_factor))
                elif phase == 'decode':
                    # Decode：生成输出，多循环几次保准确率
                    current_num_loops = min(self.max_loops, int(current_num_loops * loop_factor))
            except Exception as e:
                logger.warning("forward 执行失败: %s", e)
        else:
            current_num_loops = self.num_loops
        
        # [P169] 标准Transformer骨干（支持循环Transformer：同一组层反复循环使用）
        # [P170] VWN虚拟宽度：每次循环访问不同的状态slots
        # [P418] 增量 KV 容器：每轮循环 × 每层一份新段 KV（use_cache 时收集）
        new_kv = [[None] * len(self.layers) for _ in range(current_num_loops)]

        for loop_idx in range(current_num_loops):
            # [P421] mapped 模式：推理时每轮循环切换到第三方权重组
            # （P331 语义：6层实例化×4循环 = 24虚拟层 = 24第三方层；P295 跳过随机PE/gate保真）
            # [P418] use_cache 时跳过 mapped（KV 与权重切换组合复杂，先保正确性）
            injector = getattr(self, "_loop_weight_injector", None)
            if injector is not None and not self.training and not use_cache:
                for layer_idx, layer in enumerate(self.layers):
                    w = injector.get_loop_layer_weights(loop_idx, layer_idx)
                    if not w:
                        x = layer(x, self.freq_cis.to(x.device), mask)
                        continue
                    saved = {}
                    for pname, wten in w.items():
                        for name, param in layer.named_parameters():
                            if name == pname:
                                saved[name] = param.data.clone()
                                param.data.copy_(wten)
                    x = layer(x, self.freq_cis.to(x.device), mask)
                    for name, orig in saved.items():
                        layer.get_parameter(name).data.copy_(orig)
                continue  # mapped 推理：跳过 VWN/PE/gate（第三方权重保真）

            # [P170] VWN：从状态空间读取slots并注入到隐藏状态
            if self.use_virtual_width and self.virtual_width_state is not None:
                x = self._vwn_read_slots(x, loop_idx)

            # 添加循环位置编码（区分不同轮次）
            if self.loop_position_encoding is not None and loop_idx > 0:
                loop_pe = self.loop_position_encoding[loop_idx].unsqueeze(0).unsqueeze(0)
                x = x + loop_pe

            # 前向传播所有层（[P418] 增量 KV：每轮循环/每层独立 KV）
            for layer_idx, layer in enumerate(self.layers):
                if use_cache:
                    lp = None
                    if past_kv is not None and loop_idx < len(past_kv):
                        lkv = past_kv[loop_idx]
                        if lkv is not None and layer_idx < len(lkv):
                            lp = lkv[layer_idx]
                    x, kv = layer(x, self.freq_cis.to(x.device), mask,
                                  past_kv=lp, use_cache=True)
                    new_kv[loop_idx][layer_idx] = kv
                else:
                    x = layer(x, self.freq_cis.to(x.device), mask)

            # [P170] VWN：将计算结果写回到状态空间
            if self.use_virtual_width and self.virtual_width_state is not None:
                x = self._vwn_write_slots(x, loop_idx)

            # 循环间门控机制（防止梯度消失/爆炸）
            if self.loop_gate is not None and loop_idx < self.num_loops - 1:
                # 使用门控控制信息流动（修复bug：之前的实现等于x，没有效果）
                gate = self.loop_gate(x.mean(dim=1, keepdim=True))  # (batch, 1, d_model)
                # 门控残差：保留部分原始信息，加入门控变换
                x = self.loop_norm(x + gate * x)  # 门控增强 + 归一化

        # 保存标准层输出（用于残差连接）
        standard_output = x

        # [P211] 容错降级：四头认知层失败 → 跳过认知增强，保留标准输出
        try:
            cognitive_x, cognitive_outputs = self.cognitive_layer(x)
            gate_cognitive = torch.sigmoid(self.cognitive_gate)
            x = standard_output + gate_cognitive * (cognitive_x - standard_output)
        except Exception as e:
            logger.warning("forward 执行失败: %s", e)
            cognitive_outputs = {}
            x = standard_output

        # I头（意图提取头，旁路）—— 从标准层输出提取意图
        # 只使用文本部分（去掉prefix）
        text_standard_output = standard_output[:, prefix_len:, :] if prefix_len > 0 else standard_output
        intent_vec, intent_info = self.intent_head(text_standard_output)

        # [P211] 容错降级：认知意识矩阵失败 → 跳过意识反馈，保留现有输出
        awareness_feedback = None
        awareness_state = {}
        try:
            awareness_feedback, awareness_state = self.awareness_matrix(
                intent_vec, cognitive_outputs, multi_source_inputs=multi_source_inputs
            )
        except Exception as e:
            logger.debug("forward 执行失败: %s", e)
            awareness_state = {"degraded": True, "aux_loss": torch.tensor(0.0, device=input_ids.device)}

        if awareness_feedback is not None:
            gate_awareness = torch.sigmoid(self.awareness_gate)
            # 意识反馈反哺语言层（广播到所有token，门控控制）
            awareness_signal = self.awareness_proj(awareness_feedback)  # (batch, d_model)
            awareness_signal = awareness_signal.unsqueeze(1).expand(-1, total_len, -1)  # (batch, total_len, d_model)
            x = x + gate_awareness * awareness_signal

        # 输出
        x = self.output_norm(x)
        logits = self.lm_head(x)

        # 只取文本部分的logits（去掉prefix部分）
        if prefix_len > 0:
            logits = logits[:, prefix_len:, :]

        # 计算损失
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # [C1修复] 数值稳定 CE（arXiv 2610.31642 式(5)(6)），替代裸 F.cross_entropy
            loss = _stable_hard_target_ce(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            # [P177] 认知矩阵辅助loss加入总loss，确保多源门控梯度回传
            if isinstance(awareness_state, dict) and "aux_loss" in awareness_state:
                loss = loss + self.awareness_matrix.aux_loss_weight * awareness_state["aux_loss"]

        meta = {
            "intent_vec": intent_vec,
            "intent_info": intent_info,
            "cognitive_outputs": cognitive_outputs,
            "awareness_state": awareness_state,
            "prefix_used": prefix is not None,
            "prefix_len": prefix_len,
        }

        if return_past:
            return logits, loss, meta, new_kv
        return logits, loss, meta
