# -*- coding: utf-8 -*-
"""
自适应循环Transformer Mixin

P182: 为SelfAssemblingModel提供循环Transformer机制 + 运行时自适应维度/层数/循环扩展。

功能：
1. 循环Transformer：同一组StandardTransformerBlock反复循环使用，等效深度=n_layers×num_loops
2. 自适应循环：根据输入复杂度动态调整循环次数
3. 运行时自适应扩展：expand_dimensions/expand_layers/expand_loops
4. 统一标准骨干：使用StandardTransformerBlock（Qwen2.5架构对齐）

使用方式（P168 Mixin扩展模式）：
    class SelfAssemblingModel(nn.Module, AdaptiveLoopTransformerMixin, ...):
        def __init__(self, ...):
            super().__init__()
            self._init_loop_transformer(num_loops=4, adaptive_loops=True, max_loops=8)
            # core_encoder使用StandardTransformerBlock
            self.layers["core_encoder"] = self._build_standard_layers(...)

        def forward(self, x, ...):
            hidden = self.layers["embedding"](x)
            hidden = self._forward_loop(hidden, freq_cis, mask)  # 循环前向
            ...
"""
from __future__ import annotations

import inspect
import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

_logger = logging.getLogger(__name__)


class AdaptiveLoopTransformerMixin:
    """自适应循环Transformer Mixin

    为模型提供循环Transformer机制和运行时自适应扩展能力。
    假设主类具有：self.d_model, self.n_heads, self.layers(ModuleDict)
    """

    # ------------------------------------------------------------------ #
    #  循环Transformer初始化
    # ------------------------------------------------------------------ #

    def _init_loop_transformer(
        self,
        num_loops: int = 4,
        adaptive_loops: bool = True,
        max_loops: int = 8,
    ) -> None:
        """初始化循环Transformer机制。

        Args:
            num_loops: 循环次数（默认4，等效深度=n_layers×num_loops）
            adaptive_loops: 是否启用自适应循环
            max_loops: 最大循环次数
        """
        self.num_loops = num_loops
        self.adaptive_loops = adaptive_loops
        self.max_loops = max_loops
        # [P295] 标准层可控循环：默认1×（保持原行为），设为K>1时纯多遍推理
        # （不叠加随机循环PE、不经过随机loop_gate，第三方权重语义不被破坏）
        self._standard_loop_k = 1

        # 循环间门控机制（只有num_loops>1时才创建）
        if num_loops > 1:
            self.loop_gate = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.Sigmoid(),
            )
            # 循环位置编码（区分不同循环轮次）
            pe_size = max_loops if adaptive_loops else num_loops
            self.loop_position_encoding = nn.Parameter(
                torch.randn(pe_size, self.d_model) * 0.02
            )
            # 单独的循环归一化层
            from common.L4_1_models.transformer.components.components import RMSNorm
            self.loop_norm = RMSNorm(self.d_model, eps=1e-6)

            # 自适应循环控制器
            if adaptive_loops:
                self.loop_controller = nn.Sequential(
                    nn.Linear(self.d_model, self.d_model // 2),
                    nn.LayerNorm(self.d_model // 2),
                    nn.GELU(),
                    nn.Linear(self.d_model // 2, self.d_model // 4),
                    nn.LayerNorm(self.d_model // 4),
                    nn.GELU(),
                    nn.Linear(self.d_model // 4, 1),
                    nn.Sigmoid(),
                )
                self.loop_smoothing_factor = 0.9
                self._last_num_loops = num_loops
                self.loop_warmup_steps = 100
                self._current_loop_step = 0
            else:
                self.loop_controller = None
                self._last_num_loops = None
        else:
            self.loop_gate = None
            self.loop_position_encoding = None
            self.loop_norm = None
            self.loop_controller = None

        _logger.info(
            "[P182] 循环Transformer初始化: num_loops=%d, adaptive=%s, max_loops=%d, 等效深度=%d",
            num_loops, adaptive_loops, max_loops,
            getattr(self, 'n_layers', 0) * num_loops,
        )

    # ------------------------------------------------------------------ #
    #  标准Transformer层构建
    # ------------------------------------------------------------------ #

    def _build_standard_layers(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        num_kv_heads: int = 2,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
    ) -> nn.ModuleList:
        """构建标准Transformer层（使用StandardTransformerBlock，Qwen2.5架构对齐）。

        Args:
            n_layers: 层数
            d_model: 模型维度
            n_heads: 注意力头数
            num_kv_heads: KV头数（GQA）
            d_ff: 前馈维度，默认d_model*4
            dropout: dropout率

        Returns:
            nn.ModuleList of StandardTransformerBlock
        """
        from common.L4_0_engines.language.four_head_model import StandardTransformerBlock

        if d_ff is None:
            d_ff = d_model * 4

        layers = nn.ModuleList([
            StandardTransformerBlock(d_model, n_heads, num_kv_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        _logger.info(
            "[P182] 标准Transformer层构建: n_layers=%d, d_model=%d, n_heads=%d, d_ff=%d",
            n_layers, d_model, n_heads, d_ff,
        )
        return layers

    def _build_freq_cis(self, seq_len: int, head_dim: int) -> torch.Tensor:
        """构建RoPE频率张量（Qwen2.5: freq_base=1000000）。"""
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(seq_len).float()
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        return torch.stack([freqs.cos(), freqs.sin()], dim=-1)

    # ------------------------------------------------------------------ #
    #  循环前向传播
    # ------------------------------------------------------------------ #

    def _compute_adaptive_loops(self, x: torch.Tensor) -> int:
        """计算自适应循环次数（根据输入复杂度，带平滑和warmup）。"""
        if self.loop_controller is None:
            return self.num_loops

        # 训练warmup：初期使用固定循环次数
        if self.training and getattr(self, '_current_loop_step', None) is not None:
            self._current_loop_step += 1
            if self._current_loop_step < self.loop_warmup_steps:
                return self.num_loops

        # 综合复杂度特征
        pooled_mean = x.mean(dim=1)
        pooled_max = x.max(dim=1).values
        pooled_std = x.std(dim=1)
        complexity_features = pooled_mean + pooled_max + pooled_std
        complexity = self.loop_controller(complexity_features)

        raw_num_loops = int(torch.ceil(complexity.mean() * self.max_loops).item())
        raw_num_loops = max(1, min(raw_num_loops, self.max_loops))

        # 循环次数平滑
        if self.training and self._last_num_loops is not None:
            smoothed = int(
                self.loop_smoothing_factor * self._last_num_loops +
                (1 - self.loop_smoothing_factor) * raw_num_loops
            )
            smoothed = max(1, min(smoothed, self.max_loops))
            self._last_num_loops = smoothed
            return smoothed

        return raw_num_loops

    def _forward_loop(
        self,
        hidden: torch.Tensor,
        freq_cis: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[list] = None,
        use_cache: bool = False,
        past_len: int = 0,
    ) -> torch.Tensor:
        """执行循环Transformer前向传播。

        Args:
            hidden: 输入隐藏状态 (batch, seq_len, d_model)
            freq_cis: RoPE频率张量
            mask: 注意力掩码
            past_key_values: [P230] 每层已缓存 (K,V) 列表（长度=n_layers，不支持的层为 None）
            use_cache: [P230] 是否启用 KV 缓存增量推理
            past_len: [P230] 已处理 token 数（增量 RoPE 绝对位置）

        Returns:
            use_cache=True 时返回 (hidden, new_kv_list)，否则仅返回 hidden
        """
        # 确定循环次数
        # [P228-opt10] standard模式(加载第三方Qwen权重)默认单次前向：
        # Qwen权重是n_layers层单遍计算，num_loops>1会重复跑层并叠加随机循环位置编码，破坏权重语义
        # [P295] 标准层可控循环：_standard_loop_k>1时允许纯多遍推理（无随机PE/无随机gate）
        if getattr(self, '_use_standard_attention', False):
            current_num_loops = max(1, int(getattr(self, '_standard_loop_k', 1)))
        elif self.adaptive_loops and self.training:
            current_num_loops = self._compute_adaptive_loops(hidden)
        else:
            current_num_loops = self.num_loops

        core_encoder = self.layers["core_encoder"] if "core_encoder" in self.layers else None
        if core_encoder is None:
            return hidden

        for loop_idx in range(current_num_loops):
            # 添加循环位置编码（区分不同轮次）
            # [P295] 标准层可控循环时跳过随机PE（第三方权重单遍语义，PE是噪声）
            if (self.loop_position_encoding is not None and loop_idx > 0
                    and not getattr(self, '_use_standard_attention', False)):
                loop_pe = self.loop_position_encoding[loop_idx].unsqueeze(0).unsqueeze(0)
                hidden = hidden + loop_pe

            # 前向传播所有层（兼容StandardTransformerBlock和旧ModuleDict）
            new_kv_list: Optional[list] = [] if use_cache else None
            if isinstance(core_encoder, nn.ModuleList):
                for li, layer in enumerate(core_encoder):
                    if hasattr(layer, 'forward') and not isinstance(layer, nn.ModuleDict):
                        # [P418] StandardTransformerBlock 增量 KV：
                        # 四头层 forward 支持 past_kv/use_cache（同 four_head_model 类），
                        # use_cache 时返回 (hidden, new_seg_kv)；旧版层不支持则退化为全量并置 None
                        _pkv = past_key_values[li] if (use_cache and past_key_values is not None) else None
                        try:
                            if use_cache:
                                hidden, _kv = layer(
                                    hidden, freq_cis.to(hidden.device), mask,
                                    past_kv=_pkv, use_cache=True)
                                new_kv_list.append(_kv)
                            else:
                                hidden = layer(hidden, freq_cis.to(hidden.device), mask)
                        except TypeError as e:
                            _logger.warning("_forward_loop 执行失败: %s", e)
                            hidden = layer(hidden, freq_cis.to(hidden.device), mask)
                            if use_cache:
                                new_kv_list.append(None)
                    else:
                        # 旧的ModuleDict层
                        _pkv = past_key_values[li] if (use_cache and past_key_values is not None) else None
                        _res = self._forward_legacy_layer(
                            hidden, layer, past_kv=_pkv, use_cache=use_cache, past_len=past_len)
                        if use_cache:
                            hidden, _kv = _res
                            new_kv_list.append(_kv)
                        else:
                            hidden = _res
            else:
                # 兼容旧的单层ModuleDict
                _pkv = past_key_values[0] if (use_cache and past_key_values is not None) else None
                _res = self._forward_legacy_layer(
                    hidden, core_encoder, past_kv=_pkv, use_cache=use_cache, past_len=past_len)
                if use_cache:
                    hidden, _kv = _res
                    new_kv_list.append(_kv)
                else:
                    hidden = _res

            # 循环间门控机制
            # [P295] 标准层可控循环时跳过随机gate（纯残差多遍，不引入未训练的门控参数）
            if (self.loop_gate is not None and loop_idx < current_num_loops - 1
                    and not getattr(self, '_use_standard_attention', False)):
                gate = self.loop_gate(hidden.mean(dim=1, keepdim=True))
                hidden = self.loop_norm(hidden + gate * hidden)

        if use_cache:
            return hidden, new_kv_list
        return hidden

    def _forward_legacy_layer(self, hidden: torch.Tensor, enc: nn.ModuleDict,
                              past_kv=None, use_cache=False, past_len=0) -> torch.Tensor:
        """兼容旧的ModuleDict层前向传播。

        [P228-opt10] Pre-LN 修正：Qwen权重按Pre-LN(先归一化再注意力)训练，
        原实现是Post-LN(先注意力后归一化)，导致权重语义不匹配、logits分布平坦。
        [P230] KV缓存：use_cache=True 时返回 (hidden, kv)，否则仅返回 hidden。
        """
        fha = enc["fha"]
        # Pre-LN: 先归一化再注意力（Qwen标准）
        normed_x = enc["norm1"](hidden)
        # [P293] compat 兼容包装 FourHeadAttention / EnhancedFourHeadAttention
        # (L4_1_models/transformer/four/head/compat.py) 专用分支:
        # 其 forward 签名含 working_memory_slot, 不接受 return_residual/past_kv/past_len,
        # **kwargs 会原样透传给内部 ModularAttention, 抛
        # "ModularAttention.forward() got an unexpected keyword argument 'return_residual'",
        # 使整条语言模型树生成路径A失败。该包装同样带 _inner 属性,
        # 必须先于下面 _inner/return_residual 分支拦截, 以 forward 签名而非类名判定。
        _attn_params = None
        try:
            _attn_params = inspect.signature(fha.forward).parameters
        except (TypeError, ValueError) as e:
            _logger.warning("_forward_legacy_layer 执行失败: %s", e)
            _attn_params = None
        if _attn_params is not None and "working_memory_slot" in _attn_params:
            _wrapped = fha(normed_x)
            attn_out = (_wrapped[0] if isinstance(_wrapped, tuple)
                        else getattr(_wrapped, "output", _wrapped))
            kv = None
        # [P274] ModularAttention 兼容: 单输入 + (output, info) tuple 返回
        # 该类同时有 W_Q 属性, 必须先于 W_Q 分支判断, 避免误走 QKV 调用
        elif "ModularAttention" in type(fha).__name__:
            _ma_out, _ma_info = fha(normed_x)
            attn_out = _ma_out
            kv = None
        elif hasattr(fha, "W_Q"):
            attn_res = fha(normed_x, return_residual=False, past_kv=past_kv,
                           use_cache=use_cache, past_len=past_len)
            if use_cache:
                attn_out, kv = attn_res
            else:
                attn_out = attn_res.output if hasattr(attn_res, "output") else attn_res

        elif hasattr(fha, "_inner") or "FourHeadAttention" in type(fha).__name__:
            # [P228-opt13] return_residual=False: fha内部已自带残差, 外部层管理残差时
            # 必须取纯增量, 否则双重残差导致逐层激活爆炸
            fha_result = fha(normed_x, return_residual=False, past_kv=past_kv,
                             use_cache=use_cache, past_len=past_len)
            if use_cache:
                attn_out, kv = fha_result
            else:
                attn_out = fha_result[0] if isinstance(fha_result, tuple) else fha_result
        else:
            attn_out = fha(normed_x, normed_x, normed_x)
            kv = None
            if isinstance(attn_out, tuple):
                attn_out = attn_out[0]

        hidden = hidden + enc["dropout"](attn_out)

        # SwiGLU FFN（Pre-LN: norm2 后再 FFN）
        normed_x = enc["norm2"](hidden)
        gate = enc["act"](enc["gate_proj"](normed_x))
        ff_out = enc["ff2"](gate * enc["ff1"](normed_x))
        hidden = hidden + enc["dropout"](ff_out)
        if use_cache:
            return hidden, kv
        return hidden
        return hidden

    # ------------------------------------------------------------------ #
    #  运行时自适应扩展
    # ------------------------------------------------------------------ #

    def expand_loops(self, target_loops: int) -> Dict[str, Any]:
        """运行时增加循环次数（无需重建层，权重共享）。

        Args:
            target_loops: 目标循环次数

        Returns:
            扩展报告
        """
        old_loops = self.num_loops
        target_loops = max(1, min(target_loops, self.max_loops))

        if target_loops <= old_loops:
            return {"expanded": False, "reason": "target_loops <= current",
                    "old_loops": old_loops, "new_loops": old_loops}

        self.num_loops = target_loops

        # 如果循环机制未初始化，现在初始化
        if self.loop_gate is None and target_loops > 1:
            self._init_loop_transformer(
                num_loops=target_loops,
                adaptive_loops=self.adaptive_loops,
                max_loops=self.max_loops,
            )

        report = {
            "expanded": True,
            "old_loops": old_loops,
            "new_loops": target_loops,
            "equivalent_depth": getattr(self, 'n_layers', 0) * target_loops,
            "note": "循环次数增加无需重建层，权重共享",
        }
        _logger.info("[P182] 循环次数扩展: %d → %d (等效深度=%d)",
                     old_loops, target_loops, report["equivalent_depth"])
        return report

    def expand_layers(self, target_layers: int) -> Dict[str, Any]:
        """运行时增加Transformer层数（新层随机初始化，旧权重保留）。

        Args:
            target_layers: 目标层数

        Returns:
            扩展报告
        """
        old_layers = self.n_layers
        if target_layers <= old_layers:
            return {"expanded": False, "reason": "target_layers <= current",
                    "old_layers": old_layers, "new_layers": old_layers}

        core_encoder = self.layers["core_encoder"] if "core_encoder" in self.layers else None
        if core_encoder is None:
            return {"expanded": False, "reason": "core_encoder not found"}

        # 计算需要新增的层数
        new_layers_count = target_layers - old_layers

        # 判断当前层类型
        if isinstance(core_encoder, nn.ModuleList) and len(core_encoder) > 0:
            first_layer = core_encoder[0]
            # 检查是否为StandardTransformerBlock（有d_model属性且不是ModuleDict）
            is_standard = hasattr(first_layer, 'd_model') and not isinstance(first_layer, nn.ModuleDict)

            if is_standard:
                from common.L4_0_engines.language.four_head_model import StandardTransformerBlock
                d_model = first_layer.d_model
                n_heads = first_layer.n_heads
                num_kv_heads = getattr(first_layer, 'num_kv_heads', 2)
                d_ff = getattr(first_layer, 'd_ff', d_model * 4)
                dropout = getattr(first_layer, 'dropout_p', 0.1)

                for _ in range(new_layers_count):
                    new_layer = StandardTransformerBlock(d_model, n_heads, num_kv_heads, d_ff, dropout)
                    core_encoder.append(new_layer)
            else:
                # 旧的ModuleDict层（不支持动态扩展）
                _logger.warning("[P182] 旧版ModuleDict层不支持动态扩展，建议迁移到StandardTransformerBlock")
                return {"expanded": False, "reason": "legacy ModuleDict layers not supported, migrate to StandardTransformerBlock first"}
        else:
            # 旧的ModuleDict层（不支持动态扩展）
            _logger.warning("[P182] 旧版ModuleDict层不支持动态扩展，建议迁移到StandardTransformerBlock")
            return {"expanded": False, "reason": "legacy ModuleDict layers not supported, migrate to StandardTransformerBlock first"}

        self.n_layers = target_layers

        report = {
            "expanded": True,
            "old_layers": old_layers,
            "new_layers": target_layers,
            "new_layers_count": new_layers_count,
            "note": "新增层随机初始化，旧权重保留",
        }
        _logger.info("[P182] 层数扩展: %d → %d (新增%d层)",
                     old_layers, target_layers, new_layers_count)
        return report

    def expand_dimensions(self, target_dim: int) -> Dict[str, Any]:
        """运行时扩展d_model（通过线性投影层适配旧权重）。

        注意：扩展维度会导致embedding/lm_head/所有层的权重维度变化，
        需要通过维度适配投影层保留旧权重信息。

        Args:
            target_dim: 目标维度（必须是n_heads的整数倍）

        Returns:
            扩展报告
        """
        old_dim = self.d_model
        if target_dim <= old_dim:
            return {"expanded": False, "reason": "target_dim <= current",
                    "old_dim": old_dim, "new_dim": old_dim}

        # 验证维度可被n_heads整除
        if target_dim % self.n_heads != 0:
            target_dim = (target_dim // self.n_heads) * self.n_heads
            _logger.info("[P182] 维度调整为%d以被n_heads=%d整除", target_dim, self.n_heads)

        # 创建维度适配投影层（保留旧权重信息）
        self.dim_adapter = nn.Linear(old_dim, target_dim, bias=False)
        nn.init.eye_(self.dim_adapter.weight[:old_dim, :])
        if target_dim > old_dim:
            nn.init.normal_(self.dim_adapter.weight[old_dim:, :], std=0.02)

        report = {
            "expanded": True,
            "old_dim": old_dim,
            "new_dim": target_dim,
            "adapter_created": True,
            "note": "维度扩展通过投影层适配，旧权重信息保留；"
                    "完整层重建需调用rebuild_with_new_dim()",
        }
        _logger.info("[P182] 维度扩展(投影适配): %d → %d", old_dim, target_dim)
        return report

    def get_adaptive_config(self) -> Dict[str, Any]:
        """获取当前自适应配置。"""
        return {
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "vocab_size": self.vocab_size,
            "num_loops": self.num_loops,
            "adaptive_loops": self.adaptive_loops,
            "max_loops": self.max_loops,
            "equivalent_depth": self.n_layers * self.num_loops,
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def should_expand(self, metrics: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """根据训练指标判断是否需要扩展。

        Args:
            metrics: 训练指标字典，可包含：
                - loss: 当前损失
                - loss_plateau_steps: 损失平台持续步数
                - gradient_heatmap_norm: 梯度热度范数
                - hardware_utilization: 硬件利用率(0-1)
                - eval_perplexity: 评估困惑度

        Returns:
            扩展建议字典，或None表示不需要扩展
        """
        suggestions = {}

        # 损失平台 → 增加循环次数（最安全，权重共享）
        plateau = metrics.get("loss_plateau_steps", 0)
        if plateau > 500 and self.num_loops < self.max_loops:
            suggestions["expand_loops"] = min(self.num_loops + 1, self.max_loops)

        # 梯度热度高且硬件利用率低 → 增加层数
        grad_heat = metrics.get("gradient_heatmap_norm", 0)
        hw_util = metrics.get("hardware_utilization", 1.0)
        if grad_heat > 0.8 and hw_util < 0.7 and self.n_layers < 24:
            suggestions["expand_layers"] = self.n_layers + 1

        # 评估困惑度高且硬件利用率极低 → 扩展维度
        ppl = metrics.get("eval_perplexity", float("inf"))
        if ppl > 50 and hw_util < 0.5 and self.d_model < 2048:
            new_dim = min(self.d_model * 2, 2048)
            suggestions["expand_dimensions"] = new_dim

        return suggestions if suggestions else None
