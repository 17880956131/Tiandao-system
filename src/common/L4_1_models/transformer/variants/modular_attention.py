# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
统一模块化注意力 — 配置驱动替代 Attention 三代碎片

[P435] 正名：本模块的 FOUR_HEAD 注意力（Q+K+V+I）即"意图 Transformer（Intent Transformer）"——
"四头"指 Q/K/V/I 四个角色头，不是注意力头数，避免误读。

整合 three 代 FourHeadAttention 碎片：
  four_head_attention.py → optimized_four_head_attention.py → final_optimized_attention.py
+ 线性 O(N) 注意力（ReLU核）
+ 块稀疏注意力

用法:
    from common.L4_1_models.transformer.variants.modular_attention import (
        ModularAttention, AttentionVariant
    )
    attn = ModularAttention(d_model=256, variant=AttentionVariant.OPTIMIZED)
    output, info = attn(x, consciousness_state=cs)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

from common.L1_0_definitions.types.modeling.transformer.attention_variant import AttentionVariant
from common.L1_0_definitions.types.modeling.transformer.weight.balancing.strategy import WeightBalancingStrategy


class ModularAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        variant: AttentionVariant = AttentionVariant.FOUR_HEAD,
        dropout: float = 0.1,
        weight_strategy: WeightBalancingStrategy = WeightBalancingStrategy.HYBRID,
        base_intent_weight: float = 0.3,
        base_content_weight: float = 0.7,
        use_flash: bool = True,
        block_size: int = 32,
        intent_from_midline: bool = False,  # [补丁43] 三头概率中线注入第四头（自指，已弃）
        midline_layers: int = 2,             # [补丁43] I头多层级联加工（几层不一定）
        dual_path_midline: bool = True,      # [补丁43] 双路径并行：V→I直注 + V→K→I级联
        intent_gate_qkv: bool = True,        # [补丁43] 4头影响3头：I显式门控Q/K/V
        topo_aggregate: bool = True,         # [P43-v3] 拓扑化意图协议：I头位置间图卷积
        intent_from_condition: bool = False, # [P44-v1] 第三路径：I头从外部任务条件注入，不反哺
        intent_observe_only: bool = False,   # [P48-R21 方案A] I头仅观测：不叠加进注意力分数，
                                             #   scores 纯由 Q·K 决定（传统Transformer隐式意图），
                                             #   I 头输出仅作 attn_output 残差，绝不反哺 Q/K/V
    ):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self.variant = variant
        self.weight_strategy = weight_strategy
        self.base_intent_weight = base_intent_weight
        self.base_content_weight = base_content_weight
        self.use_flash = use_flash
        self.block_size = block_size
        self.intent_from_midline = intent_from_midline
        self.intent_from_condition = intent_from_condition
        self.intent_observe_only = intent_observe_only
        self.midline_layers = max(1, int(midline_layers))
        self.dual_path_midline = dual_path_midline
        self.intent_gate_qkv = intent_gate_qkv
        self.topo_aggregate = topo_aggregate
        self._inner_dim = d_k * num_heads
        # [P43-v4] 保护期：I 头残差系数可调（训练期渐进接管，默认 2.0）
        self.residual_scale = 2.0

        if variant in (AttentionVariant.FOUR_HEAD,):
            self.W_Q = nn.Linear(d_model, self._inner_dim)
            self.W_K = nn.Linear(d_model, self._inner_dim)
            self.W_V = nn.Linear(d_model, self._inner_dim)
            self.W_I = nn.Linear(d_model, self._inner_dim)
        else:
            self.W_QKV = nn.Linear(d_model, self._inner_dim * 3)
            self.W_I = nn.Linear(d_model, self._inner_dim)
            nn.init.xavier_uniform_(self.W_I.weight, gain=0.01)

        self.out_proj = nn.Linear(self._inner_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.intent_weight = nn.Parameter(torch.tensor(0.5))
        self.reflection_weight = nn.Parameter(torch.tensor(0.1))
        self.cognitive_weight = nn.Parameter(torch.tensor(0.1))
        # [P43-v2] 全局协议权重：整体三角形产出的注入强度
        self.protocol_weight = nn.Parameter(torch.tensor(0.5))

        if variant in (AttentionVariant.ENHANCED, AttentionVariant.OPTIMIZED):
            mlp_input_dim = self._inner_dim + 1
            self.intent_weight_net = nn.Sequential(
                nn.Linear(mlp_input_dim, d_k),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_k, 1),
                nn.Sigmoid(),
            )
            self.reflection_processor = nn.Sequential(
                nn.Linear(self._inner_dim, d_k),
                nn.GELU(),
                nn.Linear(d_k, 1),
            )

        if variant in (AttentionVariant.FOUR_HEAD,):
            self.intent_bias_mlp = nn.Sequential(
                nn.Linear(d_k * 2, d_k),
                nn.GELU(),
                nn.Linear(d_k, 1),
            )
            # [补丁43] I头多层级联加工（"几层不一定"）：输入=三头概率中线加权内容，
            # midline_layers 层 MLP 级联产生意图，每层带残差防退化。
            layers = []
            in_dim = self._inner_dim
            hidden_dim = self._inner_dim * 2
            for _ in range(self.midline_layers):
                layers.extend([
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, in_dim),
                ])
            self.midline_mlp = nn.Sequential(*layers)
            for m in self.midline_mlp.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.3)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            # [P44-v1] 第三路径：I 头从外部任务条件注入（不经注意力循环）。
            # 条件向量 → 投影为 I 头（可选用 midline_mlp 加工），仅作输出残差，
            # 不生成 W_gate_qkv / W_I_v_direct（消除 Q/K/V 自指反哺）。
            if self.intent_from_condition:
                self.cond_proj = nn.Linear(d_model, self._inner_dim)
                nn.init.xavier_uniform_(self.cond_proj.weight, gain=0.1)
                self.protocol_proj = nn.Linear(self._inner_dim, d_model)
                nn.init.xavier_uniform_(self.protocol_proj.weight, gain=0.1)
                self.cond_weight = nn.Parameter(torch.tensor(0.5))
            else:
                # [P43-v2] 双路径弱化：path_gate 初始 0.3（V→I直注占小比重，中央曲线为主）
                if self.dual_path_midline and self.intent_from_midline:
                    self.W_I_v_direct = nn.Linear(self._inner_dim, self._inner_dim)
                    nn.init.xavier_uniform_(self.W_I_v_direct.weight, gain=0.2)
                    self.path_gate = nn.Parameter(torch.tensor(0.3))  # 弱化双路径
                # [补丁43] 4头影响3头：I显式门控Q/K/V（4头→3头的显式调制，
                # 不只是输出层残差）。g = sigmoid(W_gate(I))，Q/K/V *= 1 + g*intent_gain
                if self.intent_gate_qkv and self.intent_from_midline:
                    self.W_gate_qkv = nn.Linear(self._inner_dim, self._inner_dim * 3)
                    nn.init.xavier_uniform_(self.W_gate_qkv.weight, gain=0.05)
                    # [P43-v2] intent_gain 初始 0.3（加性门控防坍缩，降低乘性影响）
                    self.intent_gain = nn.Parameter(torch.tensor(0.3))

        # [P43-v2] 全局协议层：整体三角形产出 → 投影到 d_model
            if self.intent_from_midline and not self.intent_from_condition:
                self.protocol_proj = nn.Linear(self._inner_dim, d_model)
                nn.init.xavier_uniform_(self.protocol_proj.weight, gain=0.1)
                # [P43-v3] 拓扑聚合权重：I 头位置间图卷积强度（0 = 关闭拓扑）
                self.topo_weight = nn.Parameter(torch.tensor(0.3))
                # [P48-B] I 头跨位置因果混合权重 (w0自身/w1前一/w2前二)，恒等初始化
                self.position_mix = nn.Parameter(torch.tensor([1.0, 0.0, 0.0]))

        if variant == AttentionVariant.OPTIMIZED and self.use_flash:
            self.flash_enabled = hasattr(F, "scaled_dot_product_attention")
        else:
            self.flash_enabled = False

    def grow_d_model(self, new_d_model: int) -> dict:
        """[P213-R4] SIOF 增长：扩展模型维度。

        安全策略：只增不减；输入投影扩展 in_features（保留前 d_model 列），
        输出投影/归一化扩展维度（保留前 d_model 行），新维度零初始化。
        注意：增长后调用方须传入 new_d_model 维输入（与语言区 embedding 联动）。
        """
        if new_d_model <= self.d_model:
            return {"status": "noop", "old": self.d_model, "new": self.d_model}
        import torch.nn as nn
        old = self.d_model
        device = self.out_proj.weight.device
        # 1) 输入投影（FOUR_HEAD: W_Q/K/V/I；其他: W_QKV + W_I）
        def grow_in(lin):
            new = nn.Linear(new_d_model, lin.out_features).to(device)
            with torch.no_grad():
                new.weight[:, :old] = lin.weight.data
                new.bias = lin.bias
                nn.init.zeros_(new.weight[:, old:])
            return new
        if self.variant == AttentionVariant.FOUR_HEAD:
            self.W_Q, self.W_K, self.W_V, self.W_I = (
                grow_in(self.W_Q), grow_in(self.W_K),
                grow_in(self.W_V), grow_in(self.W_I))
        else:
            self.W_QKV = grow_in(self.W_QKV)
            self.W_I = grow_in(self.W_I)
        # 2) 输出投影（inner → d_model）
        new_out = nn.Linear(self._inner_dim, new_d_model).to(device)
        with torch.no_grad():
            new_out.weight[:old] = self.out_proj.weight.data
            new_out.bias[:old] = self.out_proj.bias.data
            nn.init.zeros_(new_out.weight[old:])
            nn.init.zeros_(new_out.bias[old:])
        self.out_proj = new_out
        # 3) 归一化重建
        new_norm = nn.LayerNorm(new_d_model).to(device)
        with torch.no_grad():
            new_norm.weight[:old] = self.norm.weight.data
            new_norm.bias[:old] = self.norm.bias.data
        self.norm = new_norm
        # 4) 条件/协议投影（若存在）
        if hasattr(self, 'cond_proj'):
            self.cond_proj = grow_in(self.cond_proj)
        if hasattr(self, 'protocol_proj'):
            new_pp = nn.Linear(self._inner_dim, new_d_model).to(device)
            with torch.no_grad():
                new_pp.weight[:old] = self.protocol_proj.weight.data
                new_pp.bias[:old] = self.protocol_proj.bias.data
                nn.init.zeros_(new_pp.weight[old:])
                nn.init.zeros_(new_pp.bias[old:])
            self.protocol_proj = new_pp
        self.d_model = new_d_model
        self._param_version = getattr(self, '_param_version', 0) + 1
        return {"status": "grown", "old": old, "new": new_d_model}

    def grow_midline_layers(self, new_layers: int) -> dict:
        """[P273] SIOF 增长：I 头中线级联 MLP 层数扩展（只增不减）。

        安全策略：追加层组按初始化规则生成（xavier gain=0.3），
        旧层权重逐层保留；noop 保护（目标 ≤ 当前）。
        """
        new_layers = max(1, int(new_layers))
        if new_layers <= self.midline_layers:
            return {"status": "noop", "old": self.midline_layers,
                    "new": self.midline_layers}
        old = self.midline_layers
        device = self.out_proj.weight.device
        in_dim = self._inner_dim
        hidden_dim = self._inner_dim * 2
        for _ in range(old, new_layers):
            import torch.nn as nn
            self.midline_mlp.add_module(f"{len(self.midline_mlp)}",
                                        nn.Linear(in_dim, hidden_dim).to(device))
            self.midline_mlp.add_module(f"{len(self.midline_mlp)}", nn.GELU())
            self.midline_mlp.add_module(f"{len(self.midline_mlp)}",
                                        nn.Dropout(0.1))
            self.midline_mlp.add_module(f"{len(self.midline_mlp)}",
                                        nn.Linear(hidden_dim, in_dim).to(device))
            for m in list(self.midline_mlp.modules())[-4:]:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.3)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        self.midline_layers = new_layers
        self._param_version = getattr(self, '_param_version', 0) + 1
        return {"status": "grown", "old": old, "new": new_layers}

    def grow_num_heads(self, new_heads: int) -> dict:
        """[P273] SIOF 增长：注意力头数扩展（d_k 不变，_inner_dim = d_k×heads 增长）。

        安全策略：只增不减；W_Q/K/V/I 与 out_proj 扩展（旧块保留、新块零初始化）；
        midline_mlp 首层 in_features / 末层 out_features 同步扩展（旧块保留）。
        noop 保护（目标 ≤ 当前）。
        """
        new_heads = max(1, int(new_heads))
        if new_heads <= self.num_heads:
            return {"status": "noop", "old": self.num_heads,
                    "new": self.num_heads}
        import torch.nn as nn
        old = self.num_heads
        old_inner = self._inner_dim
        new_inner = self.d_k * new_heads
        device = self.out_proj.weight.device

        def _grow_out(lin: nn.Module) -> nn.Module:
            new = nn.Linear(lin.in_features, new_inner).to(device)
            with torch.no_grad():
                new.weight[:old_inner] = lin.weight.data
                new.bias[:old_inner] = lin.bias.data
                nn.init.zeros_(new.weight[old_inner:])
                nn.init.zeros_(new.bias[old_inner:])
            return new

        if self.variant == AttentionVariant.FOUR_HEAD:
            self.W_Q, self.W_K, self.W_V, self.W_I = (
                _grow_out(self.W_Q), _grow_out(self.W_K),
                _grow_out(self.W_V), _grow_out(self.W_I))
        else:
            self.W_QKV = _grow_out(self.W_QKV)
            self.W_I = _grow_out(self.W_I)
        # out_proj：new_inner → d_model（旧列保留——输入维扩展）
        new_out = nn.Linear(new_inner, self.d_model).to(device)
        with torch.no_grad():
            new_out.weight[:, :old_inner] = self.out_proj.weight.data
            new_out.bias = self.out_proj.bias
            nn.init.zeros_(new_out.weight[:, old_inner:])
        self.out_proj = new_out
        # midline_mlp：首层 in_features / 末层 out_features 扩展（旧块保留）
        if hasattr(self, "midline_mlp") and len(self.midline_mlp) > 0:
            _mods = list(self.midline_mlp)
            _first = _mods[0]
            _last = _mods[-1]
            if isinstance(_first, nn.Linear):
                _nf = nn.Linear(new_inner, _first.out_features).to(device)
                with torch.no_grad():
                    _nf.weight[:, :old_inner] = _first.weight.data
                    _nf.bias = _first.bias
                    nn.init.zeros_(_nf.weight[:, old_inner:])
                self.midline_mlp[0] = _nf
            if isinstance(_last, nn.Linear):
                # 末层 out_features = old_inner → new_inner（输出维扩展 → 行扩展）
                _nl = nn.Linear(_last.in_features, new_inner).to(device)
                with torch.no_grad():
                    _nl.weight[:old_inner] = _last.weight.data
                    _nl.bias[:old_inner] = _last.bias.data
                    nn.init.zeros_(_nl.weight[old_inner:])
                    nn.init.zeros_(_nl.bias[old_inner:])
                self.midline_mlp[-1] = _nl
        self._inner_dim = new_inner
        self.num_heads = new_heads
        self._param_version = getattr(self, '_param_version', 0) + 1
        return {"status": "grown", "old": old, "new": new_heads}

    def get_param_version(self) -> int:
        """[P213-R1] 参数版本号：结构增长后自增，供装配方重建优化器。"""
        return int(getattr(self, "_param_version", 0))

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reflection_bias: Optional[torch.Tensor] = None,
        consciousness_state: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        task_type: Optional[str] = None,
        intent_condition: Optional[torch.Tensor] = None,  # [P44-v1] 外部任务条件
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        batch_size, seq_len, _ = x.size()

        if self.variant == AttentionVariant.FOUR_HEAD:
            Q, K, V, I = self._split_four_head(x, batch_size, seq_len)
        else:
            Q, K, V, I = self._split_qkv_i(x, batch_size, seq_len)

        if self.variant == AttentionVariant.LINEAR:
            output, info = self._linear_forward(Q, K, V, mask)
            info["variant"] = "linear"
            return output, info

        if self.variant == AttentionVariant.SPARSE:
            output, info = self._sparse_forward(Q, K, V, mask)
            info["variant"] = "sparse"
            return output, info

        scores, intent_residual, (Q, K, V) = self._compute_scores(
            Q, K, V, I, reflection_bias, consciousness_state,
            intent_condition=intent_condition)
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, float("-inf"))

        if self.flash_enabled:
            attn_output = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask)
            attn_weights = None
        else:
            attn_weights = torch.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, V)

        # [P43-v2] I 头残差：中央曲线派生的意图作为输出偏置
        if intent_residual is not None:
            attn_output = attn_output + intent_residual
            # [P152优化] 反射调制：让reflection_weight获得梯度
            attn_output = attn_output + self.reflection_weight * intent_residual * 0.1

        output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self._inner_dim
        )
        output = self.out_proj(output)
        # [P152优化] 协议残差：让protocol_proj和protocol_weight获得梯度
        if hasattr(self, "_last_protocol_seq") and self._last_protocol_seq is not None:
            output = output + self.protocol_weight * self._last_protocol_seq * 0.1
        output = self.norm(output + x)

        info: Dict[str, Any] = {
            "variant": self.variant.value,
            "intent_weight": self.intent_weight.detach(),
            "reflection_weight": self.reflection_weight.detach(),
            "cognitive_weight": self.cognitive_weight.detach(),
            "attention_weights": None,
        }
        # [P43-v2] 暴露全局意图协议供 decoder 注入
        if hasattr(self, "_last_protocol"):
            info["intent_protocol"] = self._last_protocol
        if hasattr(self, "_last_protocol_seq"):
            info["intent_protocol_seq"] = self._last_protocol_seq
        if attn_weights is not None:
            info["attention_weights"] = attn_weights.detach()

        if return_loss and self.training and self.variant in (
            AttentionVariant.ENHANCED,
            AttentionVariant.OPTIMIZED,
        ):
            info["intent_loss"] = self._compute_intent_loss(I)

        return output, info

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：将向量输入转为序列，进行自注意力重建。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        D = sensory.shape[-1]

        # 将输入向量重塑为序列 [B, seq_len, d_model]
        seq_len = max(4, D // self.d_model) if self.d_model > 0 else 4
        if D >= self.d_model * seq_len and self.d_model > 0:
            x = sensory[:, :self.d_model * seq_len].reshape(B, seq_len, self.d_model)
        else:
            pad = torch.zeros(B, seq_len, self.d_model, device=device)
            use_dim = min(self.d_model, D) if self.d_model > 0 else D
            for i in range(seq_len):
                if i * use_dim + use_dim <= D:
                    pad[:, i, :use_dim] = sensory[:, i * use_dim:(i + 1) * use_dim]
            x = pad

        # 前向传播
        output, info = self.forward(x, consciousness_state=cognitive_state)

        # 重建损失：输出应接近输入
        recon_loss = F.mse_loss(output, x) * 0.1

        total_loss = recon_loss
        total_loss.backward()

        metrics = {
            "recon_loss": float(recon_loss.item()),
            "output_norm": float(torch.norm(output).item()),
            "pipeline": "modular_attention",
        }
        return metrics

    def _split_four_head(self, x, batch_size, seq_len):
        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        I = self.W_I(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        return Q, K, V, I

    def _split_qkv_i(self, x, batch_size, seq_len):
        qkv = self.W_QKV(x).view(batch_size, seq_len, self.num_heads, self.d_k * 3)
        Q = qkv[..., :self.d_k].transpose(1, 2)
        K = qkv[..., self.d_k:self.d_k * 2].transpose(1, 2)
        V = qkv[..., self.d_k * 2:].transpose(1, 2)
        I = self.W_I(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        I = I + Q * 0.1
        return Q, K, V, I

    def _compute_scores(self, Q, K, V, I, reflection_bias, consciousness_state,
                        intent_condition: Optional[torch.Tensor] = None):
        scale = self.d_k ** 0.5
        intent_residual = None

        if self.intent_from_condition:
            # ========== [P44-v1] 第三路径：I 头从外部任务条件注入 ==========
            # 条件向量（如任务指令/用户意图）→ cond_proj → I 头意图。
            # 关键：不生成 W_gate_qkv，I 头只做输出残差，绝不反哺 Q/K/V。
            B, H, S, D = Q.size()
            inner = H * D
            cond = intent_condition if intent_condition is not None else \
                Q.detach().mean(dim=(2, 3)) * 0.0  # 无条件时零意图（退化安全）
            if cond.dim() == 1:
                cond = cond.unsqueeze(0).expand(B, -1)
            if cond.size(-1) != self.d_model:
                # 维度适配：截断/补齐到 d_model（bridge 场景 d_model=64）
                cd = cond.size(-1)
                pad = torch.zeros(B, self.d_model, device=cond.device)
                pad[:, :min(cd, self.d_model)] = cond[:, :min(cd, self.d_model)]
                cond = pad
            cond_flat = self.cond_proj(cond)                    # (B, inner)
            # 经 midline_mlp 加工（可选），保持与其他模式一致的表达能力
            mid_out = cond_flat
            skip = cond_flat
            for i, layer in enumerate(self.midline_mlp):
                mid_out = layer(mid_out)
                if (i + 1) % 4 == 0:
                    mid_out = mid_out + skip
                    skip = mid_out
            I_eff = mid_out.view(B, H, D).unsqueeze(2)          # (B,H,1,d_k)

            # 全局协议（条件即意图本体，直接投影为 d_model）
            intent_protocol = self.protocol_proj(mid_out)       # (B, d_model)

            # 意识状态动态调制
            if consciousness_state is not None:
                dyn_w = self._compute_dynamic_weight(consciousness_state)
            else:
                dyn_w = self.cognitive_weight * torch.tensor(0.5, device=Q.device)
            intent_strength = self.cond_weight + dyn_w
            intent_residual = self.residual_scale * intent_strength * \
                I_eff.expand(B, H, S, D)

            scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
            self._last_protocol = intent_protocol.detach()
            return scores, intent_residual, (Q, K, V)

        if self.intent_from_midline:
            B, H, S, D = Q.size()
            inner = H * D

            # ========== [P43-v2] 严格因果链 ==========
            # Step 1: Q·K 生成中央曲线（概率中线）
            content_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

            # Step 2: 假序列检测与适配（S≤8 且 Q 各位置近似相同 → sigmoid 替代 softmax）
            with torch.no_grad():
                if S <= 8:
                    q_center = Q.mean(dim=2, keepdim=True)
                    q_diff = ((Q - q_center) ** 2).mean(dim=(1, 2, 3)).sqrt()
                    q_scale = Q.std(dim=(1, 2, 3), keepdim=False) + 1e-6
                    is_pseudo_seq = (q_diff / q_scale).mean() < 0.05
                else:
                    is_pseudo_seq = False

            # Step 3: 中央曲线加权 V → 意图源（I 头唯一来源）
            if is_pseudo_seq:
                # 假序列：sigmoid 保留原始区分度，不强制归一化
                midline_gate = torch.sigmoid(content_scores)
            else:
                # 真序列：softmax 概率中线
                midline_gate = torch.softmax(content_scores, dim=-1)

            mid_ctx = torch.matmul(midline_gate, V)  # (B,H,S,d_k) 中央曲线加权 V
            mid_flat = mid_ctx.transpose(1, 2).reshape(B, S, inner)
            # [P48-B] V→I 直注接线（用户手绘路径 3；此前 W_I_v_direct 定义未使用=死代码）：
            # V 各位置不同（per-position 信息源），直注使 I 头携带位置内容，
            # 弥补 softmax 均匀时中央曲线退化为集合平均的缺陷
            if hasattr(self, "W_I_v_direct"):
                V_flat = V.transpose(1, 2).reshape(B, S, inner)
                mid_flat = mid_flat + self.path_gate * self.W_I_v_direct(V_flat)

            # Step 4: I 头加工（多层 MLP 级联 + 每 4 层残差）
            mid_out = mid_flat
            skip = mid_flat
            for i, layer in enumerate(self.midline_mlp):
                mid_out = layer(mid_out)
                if (i + 1) % 4 == 0:
                    mid_out = mid_out + skip
                    skip = mid_out
            I_eff = mid_out.view(B, S, H, D).transpose(1, 2)  # (B,H,S,d_k)

            # [P43-v3] 拓扑化意图协议：I 头位置间图卷积聚合（多维拓扑重写意图流形）
            # 用三头中央曲线（相关性拓扑）作为邻接矩阵：adj[j,i] = P(j,i) 表示
            # 位置 i 对位置 j 的拓扑关联强度。图卷积 = 邻接加权邻居聚合，
            # 使每个 I 头位置携带"邻近意图流形"的结构信息（S≥2 生效，S=1 退化为自身）。
            if self.topo_aggregate and S >= 2 and hasattr(self, "topo_weight"):
                adj = torch.softmax(content_scores.detach(), dim=-1)  # (B,H,S,S)
                I_topo = torch.matmul(adj.transpose(-2, -1), I_eff)   # (B,H,S,d_k)
                tw = torch.clamp(self.topo_weight, 0.0, 1.0)
                I_eff = (1.0 - tw) * I_eff + tw * I_topo

            # [P48-B] I 头跨位置因果混合：吸收历史位置意图结构，
            # 使 I 头位置区分度不依赖 softmax 尖锐度（恒等初始化，训练渐进接管）
            if S >= 2 and hasattr(self, "position_mix"):
                w0, w1, w2 = self.position_mix
                prev1 = F.pad(I_eff[:, :, :-1], (0, 0, 1, 0))
                prev2 = F.pad(I_eff[:, :, :-2], (0, 0, 2, 0))
                I_eff = w0 * I_eff + w1 * prev1 + w2 * prev2

            # [P43-v2] 全局协议聚合（整体三角形产出）
            intent_protocol = I_eff.mean(dim=2)  # (B,H,d_k)
            intent_protocol = intent_protocol.reshape(B, H * D)  # 展平
            intent_protocol = self.protocol_proj(intent_protocol)  # (B, d_model)

            # Step 5: 意识状态动态调制 I 头残差强度
            if consciousness_state is not None:
                dyn_w = self._compute_dynamic_weight(consciousness_state)
            else:
                dyn_w = self.cognitive_weight * torch.tensor(0.5, device=Q.device)
            intent_strength = self.intent_weight + dyn_w
            # [P43-v4] 残差系数可调（保护期渐进接管：0.5→2.0）
            intent_residual = self.residual_scale * intent_strength * I_eff

            # Step 6: I→QKV 加性门控（[P43-v2] 加性调制，不乘性替换）
            if self.intent_gate_qkv and hasattr(self, "W_gate_qkv"):
                gate_flat = self.W_gate_qkv(
                    I_eff.transpose(1, 2).reshape(B, S, inner))
                gQ, gK, gV = gate_flat.chunk(3, dim=-1)
                gQ = torch.sigmoid(gQ).view(B, S, H, D).transpose(1, 2)
                gK = torch.sigmoid(gK).view(B, S, H, D).transpose(1, 2)
                gV = torch.sigmoid(gV).view(B, S, H, D).transpose(1, 2)
                gain = torch.clamp(self.intent_gain, min=0.0, max=1.0)
                # [P43-v2] 加性偏置：Q += gain·gate，不覆盖只调制
                Q = Q + gain * gQ
                K = K + gain * gK
                V = V + gain * gV
                # 重新计算中央曲线（Q/K 已被 I 头加性调制）
                content_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

            scores = content_scores
            # [P43-v2] 返回 intent_protocol 供 decoder 全局注入
            self._last_protocol = intent_protocol.detach()
            # [P48-V] 序列版意图协议：I_eff 保留位置结构，逐位置投影为 (B,S,d_model)
            # 供"意图序列流注入解码器"原型验证（不改变既有 mean 协议契约）
            if hasattr(self, "protocol_proj"):
                seq_flat = I_eff.transpose(1, 2).reshape(B, S, inner)
                # [P48-A1] 序列协议不带 detach：供"意图对齐损失"回传梯度驱动
                # I 头位置分辨（序列协议暂无生产注入方，mean 协议契约不变）
                self._last_protocol_seq = self.protocol_proj(seq_flat)
            return scores, intent_residual, (Q, K, V)

        # ========== 非概率中线模式（旧兼容逻辑，不改） ==========
        content_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        intent_scores = torch.matmul(I, I.transpose(-2, -1)) / scale

        if self.variant == AttentionVariant.FOUR_HEAD:
            if self.intent_observe_only:
                # ========== [P48-R21 方案A] I 头仅观测（零反哺） ==========
                # 传统 Transformer 的 Q·K 内容注意力已隐式携带意图（用户核心主张）；
                # 四头显式叠加 intent_scores + intent_bias 会扭曲 Q·K 注意力分布，
                # 是 R16-R18 训练退化根因之一。方案A：scores 纯由 Q·K 决定，
                # I 头输出仅作 attn_output 残差（forward L210-211 叠加），
                # 保留意图观测能力而不干预注意力计算。
                scores = content_scores
                intent_residual = None  # [2026-08-31 P0修复] I头仅观测完全零残差，随机W_I输出扭曲注意力是重复循环根因
                return scores, intent_residual, (Q, K, V)

            intent_bias = self._compute_intent_bias(I)
            
            content_scores = content_scores + self.cognitive_weight * torch.mean(content_scores, dim=-1, keepdim=True) * 0.01
            
            scores = content_scores + self.intent_weight * intent_scores + intent_bias
            
            if reflection_bias is not None:
                scores = scores + self.reflection_weight * reflection_bias
            else:
                avg_intent = intent_scores.mean(dim=-1, keepdim=True)
                scores = scores + self.reflection_weight * avg_intent * 0.01
            
            if consciousness_state is not None:
                dyn_w = self._compute_dynamic_weight(consciousness_state)
                scores = scores + dyn_w * intent_scores
            
            return scores, None, (Q, K, V)

        intent_w, content_w = self._get_balanced_weights(I, consciousness_state, task_type=None)
        intent_w = intent_w.view(-1, 1, 1, 1)
        content_w = content_w.view(-1, 1, 1, 1)
        scores = content_w * content_scores + intent_w * intent_scores

        if reflection_bias is not None:
            bias = self._process_reflection_bias(reflection_bias, I)
            scores = scores + bias

        return scores, None, (Q, K, V)

    def _compute_intent_bias(self, I):
        B, H, S, D = I.size()
        I_i = I.unsqueeze(3)
        I_j = I.unsqueeze(2)
        combined = torch.cat(
            [I_i.expand(-1, -1, -1, S, -1), I_j.expand(-1, -1, S, -1, -1)],
            dim=-1,
        )
        return self.intent_bias_mlp(combined).squeeze(-1)

    def _compute_dynamic_weight(self, consciousness_state):
        if consciousness_state.dim() > 1:
            energy = consciousness_state[..., 0].mean()
            focus = consciousness_state[..., 2].mean() if consciousness_state.size(-1) > 2 else 0.5
        else:
            energy = consciousness_state[0] if consciousness_state.size(0) > 0 else 0.5
            focus = consciousness_state[2] if consciousness_state.size(0) > 2 else 0.5
        return self.cognitive_weight * torch.sigmoid(energy + focus - 1.0)

    def _get_balanced_weights(self, I, consciousness_state, task_type):
        B, H, S, D = I.size()
        if self.weight_strategy == WeightBalancingStrategy.FIXED:
            iw = torch.full((B,), self.base_intent_weight, device=I.device, dtype=I.dtype)
        elif self.weight_strategy == WeightBalancingStrategy.TASK_AWARE:
            iw = torch.full(
                (B,),
                self.base_intent_weight,
                device=I.device,
                dtype=I.dtype,
            )
        else:
            flat = I.mean(dim=2).view(B, H * D)
            extra_dim = flat.size(-1)
            if self.intent_weight_net[0].in_features != extra_dim:
                pad = torch.zeros(B, 1, device=I.device, dtype=I.dtype)
                flat = torch.cat([flat, pad], dim=-1)
            iw = self.intent_weight_net(flat).squeeze(-1)
            if self.weight_strategy == WeightBalancingStrategy.HYBRID:
                iw = torch.full(
                    (B,),
                    self.base_intent_weight,
                    device=I.device,
                    dtype=I.dtype,
                ) + iw * 0.2
        iw = torch.clamp(iw, 0.1, 0.7)
        cw = 1.0 - iw

        if consciousness_state is not None:
            energy = consciousness_state[..., 0]
            entropy = consciousness_state[..., 1]
            focus = consciousness_state[..., 2] if consciousness_state.size(-1) > 2 else energy
            adjust = ((energy + focus) / 2 + (1.0 - entropy)) / 2
            if adjust.dim() > 0:
                adjust = adjust.mean(dim=-1) if adjust.dim() > 0 else adjust.squeeze(-1)
            iw = iw * (0.5 + 0.5 * adjust)
            cw = 1.0 - iw

        return iw, cw

    def _process_reflection_bias(self, bias, I):
        B, H, S, D = I.size()
        flat = I.transpose(1, 2).contiguous().view(B * S, H * D)
        extra_dim = flat.size(-1)
        if self.reflection_processor[0].in_features != extra_dim:
            bias_proj = torch.ones(B * S, 1, device=I.device, dtype=I.dtype)
        else:
            bias_proj = self.reflection_processor(flat)
        bias_proj = bias_proj.view(B, 1, 1, 1)
        return bias * bias_proj

    def _compute_intent_loss(self, I):
        B, H, S, D = I.size()
        flat = F.normalize(I.reshape(B * H, S, D), dim=-1)
        sim = torch.matmul(flat, flat.transpose(-2, -1)) / 0.05
        pos_mask = torch.eye(S, dtype=torch.bool, device=I.device)
        neg_mask = ~pos_mask
        pos = sim.masked_select(pos_mask).mean()
        neg = sim.masked_select(neg_mask).mean()
        loss = torch.clamp(neg - pos + 0.5, min=0.0)
        return loss * 0.5

    def _linear_forward(self, Q, K, V, mask):
        B, H, S, D = Q.size()
        Q = F.relu(Q)
        K = F.relu(K)
        if mask is not None:
            if mask.dim() == 4:
                mask_2d = mask[:, 0, 0, :]
            elif mask.dim() == 3:
                mask_2d = mask[:, 0, :]
            elif mask.dim() == 2:
                mask_2d = mask
            else:
                mask_2d = torch.ones(B, S, device=Q.device)
            K = K * mask_2d.unsqueeze(1).unsqueeze(-1)
            V = V * mask_2d.unsqueeze(1).unsqueeze(-1)
        KV = torch.einsum("bhsk,bhsd->bhkd", K, V)
        Z = 1.0 / (torch.einsum("bhsd,bhd->bhs", Q, K.sum(dim=2)) + 1e-6)
        attn_output = torch.einsum("bhsd,bhkd,bhs->bhsd", Q, KV, Z)
        output = attn_output.transpose(1, 2).contiguous().view(B, S, self._inner_dim)
        output = self.out_proj(output)
        output = self.norm(output) if hasattr(self, "norm") else output
        info = {"variant": "linear", "attention_weights": None}
        return output, info

    def _sparse_forward(self, Q, K, V, mask):
        B, H, S, D = Q.size()
        num_blocks = max(1, S // self.block_size)
        pad_len = num_blocks * self.block_size - S
        if pad_len > 0:
            Q = F.pad(Q, (0, 0, 0, pad_len))
            K = F.pad(K, (0, 0, 0, pad_len))
            V = F.pad(V, (0, 0, 0, pad_len))
        Q_b = Q.view(B, H, num_blocks, self.block_size, D)
        K_b = K.view(B, H, num_blocks, self.block_size, D)
        V_b = V.view(B, H, num_blocks, self.block_size, D)
        block_scores = torch.einsum("bhnid,bhnjd->bhnij", Q_b, K_b) / (D ** 0.5)
        block_attn = torch.softmax(block_scores, dim=-1)
        attn_output = torch.einsum("bhnij,bhnjd->bhnid", block_attn, V_b)
        attn_output = attn_output.view(B, H, num_blocks * self.block_size, D)
        attn_output = attn_output[:, :, :S, :]
        output = attn_output.transpose(1, 2).contiguous().view(B, S, self._inner_dim)
        output = self.out_proj(output)
        output = self.norm(output) if hasattr(self, "norm") else output
        info = {"variant": "sparse", "attention_weights": None}
        return output, info

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, d_k={self.d_k}, num_heads={self.num_heads}, "
            f"variant={self.variant.value}"
        )


class StackedModularAttention(nn.Module):
    """[P48-R23] 多层四头 Transformer（传统 Transformer 深度堆叠）

    用户校正：传统 Transformer 是 N 个同构 Block 堆叠（每层：多头自注意力 +
    FFN + 残差 + LayerNorm），不是单独一层；本项目四头此前只有单层
    （ModularAttention 一次 Q/K/V/I 投影 + 注意力），层数变量缺失。

    本类补齐层数变量 num_layers：
      - num_layers 个 ModularAttention 串联（每层独立 Q/K/V/I 投影 + 残差 + LN），
        每层后插入 FFN（hidden = 4×d_model）+ 残差 + LN —— 对齐传统 Block 结构；
      - num_layers=1 时等价单层 ModularAttention（零回归，行为一致）；
      - 前向/协议接口与 ModularAttention 完全一致（bridge 与脚本零改动接入）。

    用法:
        attn = StackedModularAttention(num_layers=4, d_model=64, d_k=16,
                                       num_heads=4, variant=AttentionVariant.FOUR_HEAD)
        output, info = attn(x, consciousness_state=cs)
    """

    def __init__(
        self,
        num_layers: int = 1,
        d_model: int = 512,
        d_k: int = 64,
        num_heads: int = 8,
        variant: AttentionVariant = AttentionVariant.FOUR_HEAD,
        dropout: float = 0.1,
        **attn_kwargs,
    ):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self.variant = variant

        if self.num_layers == 1:
            # 单层：直接复用 ModularAttention（行为与旧路径完全一致，零回归）
            self._attn_layers = nn.ModuleList([
                ModularAttention(d_model=d_model, d_k=d_k, num_heads=num_heads,
                                 variant=variant, dropout=dropout, **attn_kwargs)])
        else:
            self._attn_layers = nn.ModuleList([
                ModularAttention(d_model=d_model, d_k=d_k, num_heads=num_heads,
                                 variant=variant, dropout=dropout, **attn_kwargs)
                for _ in range(self.num_layers)])
            # 层间 FFN（传统 Transformer Block 的第二子层）
            self._ffns = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model),
                ) for _ in range(self.num_layers)])
            self._ffn_norms = nn.ModuleList([
                nn.LayerNorm(d_model) for _ in range(self.num_layers)])

        # 暴露关键属性（bridge 的 getattr 兼容：intent_from_condition 等）
        self.intent_from_condition = all(
            getattr(layer, "intent_from_condition", False)
            for layer in self._attn_layers)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        reflection_bias: Optional[torch.Tensor] = None,
        consciousness_state: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        task_type: Optional[str] = None,
        intent_condition: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """逐层堆叠前向：attn(残差+LN) → FFN(残差+LN) → 下一层。

        协议/意图信息取最后一层（info 逐层覆盖），接口与 ModularAttention 一致。
        """
        info: Dict[str, Any] = {}
        for i, layer in enumerate(self._attn_layers):
            x, info = layer(
                x, mask=mask, reflection_bias=reflection_bias,
                consciousness_state=consciousness_state,
                return_loss=return_loss, task_type=task_type,
                intent_condition=intent_condition)
            if self.num_layers > 1:
                h = self._ffns[i](x)
                x = self._ffn_norms[i](x + h)
        return x, info

    def extra_repr(self) -> str:
        return (
            f"num_layers={self.num_layers}, d_model={self.d_model}, "
            f"d_k={self.d_k}, num_heads={self.num_heads}"
        )


if __name__ == "__main__":
    print("=" * 70)
    print("ModularAttention — 统一模块化注意力")
    print("=" * 70)

    d, dk, h = 128, 16, 8
    x = torch.randn(2, 20, d)
    cs = torch.randn(2, 3)

    for variant in AttentionVariant:
        print(f"\n测试 variant={variant.value} ...")
        attn = ModularAttention(d_model=d, d_k=dk, num_heads=h, variant=variant)
        attn.train()
        try:
            out, info = attn(x, consciousness_state=cs, return_loss=True)
            print(f"  输入: {x.shape} -> 输出: {out.shape}")
            print(f"  变体: {info.get('variant', '?')}")
            if "intent_loss" in info:
                print(f"  意图损失: {info['intent_loss']:.4f}")
        except Exception as e:
            print(f"  FAIL: {e}")

    print("\n" + "=" * 70)
    print("测试完成")
