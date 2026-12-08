# -*- coding: utf-8 -*-
"""
意图 Transformer 语言模型（历史名 FourHead，全脑架构对齐版 P156）

[P435/P546 正名注记（2026-11-21 复核）]：
  - 本模型统一称谓「意图 Transformer（Intent Transformer）」。"四头"指 Q/K/V/I
    四个注意力角色头（三标准注意力角色 + 一个意图通道，I 头对接认知意识矩阵），
    不是 4 个注意力头（num_heads 默认 8，与"四头"无关），也不是 4 个输入头。
  - 注意区分另一处同名"四头"：下方 FourHeadCognitiveLayer 是
    Intent/Reflection/Cognitive/Protocol 四个并行认知专家（轻量 MoE），属认知
    功能分区，与 Q/K/V/I 意图通道不是同一概念；本文件类名/注册键为历史遗留，
    兼容保留，标识符重命名另立重构项。

对齐全脑模型架构：
  - 实现TrainableComponent接口，由WholeBrainTrainingEngine统一调度
  - 标准Transformer骨干 + 认知专家层（MoE）+ 认知意识矩阵
  - 支持知识蒸馏数据训练
  - 支持量化压缩（接入compression_hook）

架构：
  输入文本 → Embedding → 标准Transformer骨干 → 认知专家层（MoE）→ 认知意识矩阵 → LM Head
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (

# [P168] 训练接口 Mixin
    TrainableComponent,
    TrainStepResult,
    ComponentTrainConfig,
)

from common.L4_0_engines.language.train_mixin import TrainMixin
_logger = logging.getLogger(__name__)
# [T5/P423] 活跃子词表装配 Mixin（自训符号空间：embedding/lm_head 收敛 + 双向映射）
try:
    from common.L4_0_engines.language.vocab_compact_mixin import VocabCompactMixin
    COMPACT_AVAILABLE = True
except ImportError as e:
    _logger.debug("four_head_model 执行失败: %s", e)
    COMPACT_AVAILABLE = False


# P332 MLA潜空间注意力集成
try:
    from common.L4_0_engines.language.mla_attention import MLALatentCompressor
    MLA_AVAILABLE = True
except ImportError as e:
    _logger.debug("four_head_model 执行失败: %s", e)
    MLA_AVAILABLE = False

# P331 多层循环映射器集成
try:
    from common.L4_0_engines.language.multi_layer_loop_mapper import MultiLayerLoopMapper
    LOOP_MAPPER_AVAILABLE = True
except ImportError as e:
    _logger.debug("four_head_model 执行失败: %s", e)
    LOOP_MAPPER_AVAILABLE = False


from common.L4_0_engines.language.four_head_standard_block import RMSNorm, StandardTransformerBlock  # [P418] 拆出
class FourHeadCognitiveLayer(nn.Module):
    """四头认知层：Intent/Reflection/Cognitive/Protocol（轻量MoE，Top-2路由）"""

    def __init__(self, d_model: int, cognitive_dim: int = 128, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.d_model = d_model
        self.cognitive_dim = cognitive_dim
        self.num_experts = num_experts
        self.top_k = top_k

        # 降维投影
        self.down_proj = nn.Linear(d_model, cognitive_dim)

        # 路由器
        self.router = nn.Linear(cognitive_dim, num_experts)

        # 四头专家
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cognitive_dim, cognitive_dim),
                nn.GELU(),
                nn.Linear(cognitive_dim, cognitive_dim),
            ) for _ in range(num_experts)
        ])

        # 专家名称
        self.expert_names = ["intent", "reflection", "cognitive", "protocol"]

        # 升维投影 + 残差
        self.up_proj = nn.Linear(cognitive_dim, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
            cognitive_outputs: dict of (batch, seq_len, cognitive_dim)
        """
        reduced = self.down_proj(x)  # (batch, seq_len, cognitive_dim)

        # 路由
        router_logits = self.router(reduced)  # (batch, seq_len, num_experts)
        router_probs = F.softmax(router_logits, dim=-1)
        top_k_weights, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)

        # 初始化输出
        expert_outputs = torch.zeros_like(reduced)
        cognitive_outputs = {}

        # 计算每个专家的输出
        all_expert_outputs = []
        for i, expert in enumerate(self.experts):
            expert_out = expert(reduced)
            all_expert_outputs.append(expert_out)
            cognitive_outputs[self.expert_names[i]] = expert_out.detach()

        # Top-K加权组合
        for k in range(self.top_k):
            idx = top_k_indices[..., k:k+1]  # (batch, seq_len, 1)
            weight = top_k_weights[..., k:k+1]  # (batch, seq_len, 1)
            # 收集对应专家的输出
            selected = torch.zeros_like(reduced)
            for i in range(self.num_experts):
                mask = (idx == i).float()
                selected += mask * all_expert_outputs[i]
            expert_outputs += weight * selected

        # 升维 + 残差
        up = self.up_proj(expert_outputs)
        output = self.layer_norm(x + up)

        # 添加路由信息
        cognitive_outputs["router_probs"] = router_probs.detach()
        cognitive_outputs["top_k_indices"] = top_k_indices.detach()

        return output, cognitive_outputs


class ReadingEncoder(nn.Module):
    """文字认读编码器（类比视觉词形区 VWFA + 韦尼克区）

    功能：将文本 token 序列的隐藏状态编码为语义向量，实现"认读"通路。
    与 lm_head 生成通路分离，类比人脑"认字"与"写字"的独立神经通路。

    设计原则：
    - 使用全序列注意力池化（不只用最后一个token），充分利用上下文
    - 输出语义向量供 I 头提取意图
    - 参数量轻量，不干扰标准骨干
    """

    def __init__(self, d_model: int, semantic_dim: int = 256):
        super().__init__()
        self.d_model = d_model
        self.semantic_dim = semantic_dim

        # 注意力池化：为每个token学习权重，加权求和得到全局语义表示
        self.attention_pool = nn.Linear(d_model, 1)
        # 语义投影
        self.semantic_proj = nn.Linear(d_model, semantic_dim)
        self.semantic_norm = nn.LayerNorm(semantic_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, d_model) 标准层输出
        Returns:
            semantic_vec: (batch, semantic_dim) 语义向量
        """
        # 注意力加权池化：所有token参与语义提取
        attn_scores = self.attention_pool(hidden_states).squeeze(-1)  # (batch, seq_len)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (batch, seq_len)
        pooled = (hidden_states * attn_weights.unsqueeze(-1)).sum(dim=1)  # (batch, d_model)

        # 投影到语义空间
        semantic_vec = self.semantic_proj(pooled)  # (batch, semantic_dim)
        semantic_vec = self.semantic_norm(semantic_vec)
        return semantic_vec


class IntentHead(nn.Module):
    """意图提取头（I头）—— 从标准层隐藏状态旁路提取意图，注入认知意识矩阵

    设计原则：
    - 标准层完全不动，可直接加载第三方预训练权重
    - I头是轻量级旁路适配器，只负责意图提取
    - [P211优化] 优先使用 ReadingEncoder 的全序列语义向量，降级时回退到最后一个token
    - 参数量极小（semantic_dim → d_intent），训练快，不需要大量数据
    - 输出意图向量注入认知意识矩阵，实现意图→认知的信息流
    """

    def __init__(self, d_model: int = 896, d_intent: int = 256,
                 use_reading_encoder: bool = True, semantic_dim: int = 256):
        super().__init__()
        self.d_model = d_model
        self.d_intent = d_intent
        self.use_reading_encoder = use_reading_encoder

        # [P211] 认读编码器：全序列语义提取（类比VWFA+Wernicke区）
        if use_reading_encoder:
            self.reading_encoder = ReadingEncoder(d_model, semantic_dim)
            input_dim = semantic_dim
        else:
            self.reading_encoder = None
            input_dim = d_model

        # 意图投影（轻量级）
        self.intent_proj = nn.Linear(input_dim, d_intent)
        self.intent_norm = nn.LayerNorm(d_intent)

        # 意图类型分类（可选，用于监督训练）
        self.intent_classifier = nn.Linear(d_intent, 8)  # 8种意图类型

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            hidden_states: (batch, seq_len, d_model) 标准Transformer层输出
        Returns:
            intent_vec: (batch, d_intent) 意图向量
            intent_info: 包含意图分类等信息
        """
        # [P211] 优先使用认读编码器的全序列语义向量
        if self.reading_encoder is not None:
            try:
                semantic_vec = self.reading_encoder(hidden_states)  # (batch, semantic_dim)
            except Exception as e:
                _logger.debug("forward 执行失败: %s", e)
                # 降级：认读通路异常时回退到最后一个token
                semantic_vec = hidden_states[:, -1, :]
        else:
            semantic_vec = hidden_states[:, -1, :]

        # 投影到意图空间
        intent_vec = self.intent_proj(semantic_vec)  # (batch, d_intent)
        intent_vec = self.intent_norm(intent_vec)

        # 意图分类
        intent_logits = self.intent_classifier(intent_vec)  # (batch, 8)
        intent_probs = F.softmax(intent_logits, dim=-1)

        intent_info = {
            "intent_vec": intent_vec,
            "intent_logits": intent_logits,
            "intent_probs": intent_probs,
        }

        return intent_vec, intent_info


class CognitiveAwarenessMatrix(nn.Module):
    """认知意识矩阵：全局工作空间 + 时间循环更新 + 反哺语言层

    接收I头的意图向量作为主要输入，支持可选的四头认知输出作为补充。
    """

    def __init__(self, d_intent: int = 256, cognitive_dim: int = 128, workspace_dim: int = 256):
        super().__init__()
        self.d_intent = d_intent
        self.cognitive_dim = cognitive_dim
        self.workspace_dim = workspace_dim

        # 意图投影到工作空间
        self.intent_to_workspace = nn.Linear(d_intent, workspace_dim)

        # 全局工作空间
        self.workspace_state = None  # 运行时状态

        # 时间循环更新（GRU）
        self.gru = nn.GRUCell(workspace_dim, workspace_dim)
        # [P176] 工作空间LayerNorm，防止GRU训练中输出消失/爆炸
        self.workspace_norm = nn.LayerNorm(workspace_dim)

        # 意识焦点注意力
        self.attention_q = nn.Linear(workspace_dim, workspace_dim)
        self.attention_k = nn.Linear(workspace_dim, workspace_dim)
        self.attention_v = nn.Linear(workspace_dim, workspace_dim)

        # 反哺语言层
        self.feedback_proj = nn.Linear(workspace_dim, cognitive_dim)

        # [P177] 多源输入投影和门控（全脑全局工作空间）
        # 各脑区输出投影到workspace_dim，通过可学习门控决定各源重要性
        self._source_dims = {
            "uls": 256, "world_model": 8, "vision": 256, "auditory": 256,
            "memory": 256, "emotion": 256, "decision": 256, "reasoning": 256,
            "attention": 256,
            "glyph": 128,   # P932 项②：字形源（PictographicNeuralEncoder 128D），门控-2.0低权重不干扰
            "pinyin": 62,   # P939：拼音源（pinyin_multihot 声母/韵母/声调 62D），门控-2.0低权重
        }
        self.multi_source_proj = nn.ModuleDict({
            name: nn.Linear(dim, workspace_dim) for name, dim in self._source_dims.items()
        })
        self.multi_source_gate = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(-2.0)) for name in self._source_dims  # 初始门控低，不干扰
        })

        # [P177] 辅助loss投影：workspace_state预测intent_vec，确保梯度回传到门控
        self.aux_proj = nn.Linear(workspace_dim, d_intent)
        self.aux_loss_weight = 10.0  # [P177] 辅助loss权重，确保多源门控快速学习（200步无变化需提高）

    def forward(
        self,
        intent_vec: torch.Tensor,
        cognitive_outputs: Optional[Dict[str, torch.Tensor]] = None,
        multi_source_inputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Args:
            intent_vec: (batch, d_intent) I头提取的意图向量
            cognitive_outputs: 可选，四头认知层输出（兼容旧接口）
            multi_source_inputs: 可选，全脑多源输入字典 {源名: (batch, dim)}
                支持的源: uls, world_model, vision, auditory, memory, emotion, decision, reasoning
        Returns:
            feedback: (batch, cognitive_dim) 反哺信号
            awareness_state: 意识状态信息
        """
        batch_size = intent_vec.shape[0]

        # 意图投影到工作空间
        workspace_input = self.intent_to_workspace(intent_vec)  # (batch, workspace_dim)

        # [P177] 多源输入融合（全脑全局工作空间）
        # 将各脑区输出投影后门控融合到workspace_input
        active_sources = []
        if multi_source_inputs is not None:
            for src_name, src_tensor in multi_source_inputs.items():
                if src_name in self.multi_source_proj and src_tensor is not None:
                    try:
                        projected = self.multi_source_proj[src_name](src_tensor)  # (batch, workspace_dim)
                        gate = torch.sigmoid(self.multi_source_gate[src_name])
                        workspace_input = workspace_input + gate * projected
                        active_sources.append(src_name)
                    except Exception as e:
                        _logger.warning("forward 执行失败: %s", e)

        # 时间循环更新
        if self.workspace_state is None or self.workspace_state.shape[0] != batch_size:
            h = torch.zeros(batch_size, self.workspace_dim, device=intent_vec.device)
        else:
            h = self.workspace_state

        h_prev = h.clone() if h is not None else None
        h = self.gru(workspace_input, h)
        # [P176] LayerNorm归一化 + 残差连接，防止GRU训练中输出消失导致工作空间清零
        h = self.workspace_norm(h)
        if h_prev is not None:
            h = 0.3 * h + 0.7 * h_prev  # 残差：70%保留旧状态，30%注入新信息
        self.workspace_state = h.detach()  # 更新状态

        # 意识焦点注意力（单token自注意力，用历史状态扩展）
        # 为了支持注意力，维护一个简短的历史窗口
        if not hasattr(self, '_history') or self._history is None or self._history.shape[0] != batch_size:
            # 历史状态不存在或batch_size变化时重新初始化
            self._history = h.unsqueeze(1).detach()  # (batch, 1, workspace_dim) detach避免保存有梯度张量
        else:
            self._history = torch.cat([self._history, h.unsqueeze(1).detach()], dim=1)
            if self._history.shape[1] > 16:  # 保留最近16步
                self._history = self._history[:, -16:, :]

        history = self._history
        q = self.attention_q(h.unsqueeze(1))  # (batch, 1, workspace_dim)
        k = self.attention_k(history)
        v = self.attention_v(history)
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.workspace_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        focused = torch.matmul(attn, v).squeeze(1)  # (batch, workspace_dim)

        # 反哺语言层
        feedback = self.feedback_proj(focused)  # (batch, cognitive_dim)

        # [P177] 辅助loss：workspace_state预测intent_vec，确保梯度回传到多源门控
        aux_pred = self.aux_proj(h)
        aux_loss = nn.functional.mse_loss(aux_pred, intent_vec.detach())

        awareness_state = {
            "workspace": h.detach(),
            "focused": focused.detach(),
            "final_state": h.detach(),
            "intent_vec": intent_vec.detach(),
            "active_sources": active_sources,
            "num_active_sources": len(active_sources),
            "aux_loss": aux_loss,  # 保持梯度，需加入总loss
            "workspace_norm": h.norm(dim=-1).mean().detach(),  # [P306] detach，避免保存计算图
            "entropy": -(F.softmax(h, dim=-1) * F.log_softmax(h, dim=-1)).sum(dim=-1).mean().detach(),  # [P306] detach
        }

        return feedback, awareness_state

    def reset_state(self):
        """重置意识状态（新对话时调用）"""
        self.workspace_state = None
        self._history = None


from common.L4_0_engines.language.four_head_generate_mixin import FourHeadGenerateMixin
from common.L4_0_engines.language.four_head_vwn_mixin import FourHeadVwnMixin
from common.L4_0_engines.language.four_head_forward_mixin import FourHeadForwardMixin
from common.L4_0_engines.language.dimension_extension_mixin import DimensionExtensionMixin

class FourHeadLanguageModel(FourHeadForwardMixin, FourHeadGenerateMixin, FourHeadVwnMixin,
                            nn.Module, TrainMixin, VocabCompactMixin, DimensionExtensionMixin):
    """
    四头Transformer语言模型 — 全脑架构对齐版

    架构：
      Embedding → 标准Transformer骨干 → 四头认知层（MoE）→ 认知意识矩阵 → LM Head

    实现TrainableComponent接口，由WholeBrainTrainingEngine统一调度。
    """

    def __init__(
        self,
        vocab_size: int = 250000,
        d_model: int = 896,
        n_layers: int = 12,
        n_heads: int = 14,
        num_kv_heads: int = 2,
        d_ff: int = 4864,
        max_seq_len: int = 2048,
        head_dim: Optional[int] = None,  # [P189] 显式head_dim（Qwen3=128等）
        cognitive_dim: int = 128,
        d_intent: int = 256,
        workspace_dim: int = 256,
        dropout: float = 0.1,
        num_loops: int = 1,  # [P169] 循环Transformer：循环次数，默认1（不循环）
        adaptive_loops: bool = False,  # [P169] 自适应循环次数：根据输入复杂度动态调整
        max_loops: int = 8,  # [P169] 最大循环次数
        use_virtual_width: bool = False,  # [P170] VWN虚拟宽度：是否启用虚拟宽度状态空间
        num_virtual_slots: int = 8,  # [P170] VWN虚拟宽度：状态slot数量
        num_access_slots: int = 2,  # [P170] VWN虚拟宽度：每次访问的slot数量
        use_reading_encoder: bool = True,  # [P211] 文字认读通路：VWFA+Wernicke类比
        semantic_dim: int = 256,  # [P211] 认读编码器语义维度
        source_num_layers: int = 0,  # [P331] 第三方模型层数（0=不启用循环映射）
        loop_mode: str = "instance",  # [M1] 循环模式：instance=全实例化 / shared=1层共享循环 / mapped=P331循环映射承载第三方权重
        dim_extension_enabled: bool = False,  # [P421] 维度自适应扩展开关（P324-4，配置化：默认关）
        dim_extension_threshold: int = 5,  # [P421] 维度扩展触发阈值（循环次数连续达 max_loops 次数）
        max_d_model: int = 1024,  # [P421] 维度扩展上限
        mla_enabled: bool = False,  # [P332] 是否启用MLA
        mla_latent_dim: int = 64,  # [P332] MLA潜空间维度
        radix_cache_enabled: bool = False,  # [P417] 是否启用RadixCache前缀树缓存
        radix_cache_max_seq_len: int = 2048,  # [P417] RadixCache最大序列长度
        vocab_compact: Optional[Dict[str, Any]] = None,  # [T5/P423] 活跃子词表装配配置（None=不装配）
        generation_distill: Optional[Dict[str, Any]] = None,  # [P424] 品牌多代接入软标签蒸馏（None=关）
        fp16_resident_weights: bool = False,  # [P0-lm] fp16 权重驻留（P985 配方；默认关，训练精度保持 fp32）
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        # [P189] 显式head_dim：None=按d_model//n_heads推导（Qwen2.5兼容）
        self.head_dim = head_dim if head_dim is not None else d_model // n_heads
        self._hardware_aware = True  # [P324] 硬件感知开关
        self.gpu_memory_threshold_gb = 12.0  # [P324] 显存阈值
        self._stage_aware = True  # [P324-2] 训练阶段感知开关
        self._current_step = None  # 当前训练步
        self.loop_warmup_steps = 100  # 循环warmup步数
        self._warmup_loops = 2  # warmup期循环次数
        self._late_start_step = 500  # [P324-2] 后期阶段开始步数
        self._mid_loops = 3  # 中期循环次数
        self._late_loops = 4  # 后期循环次数
        self._loss_aware = True  # [P324-3] 损失感知开关
        self._loss_history = []  # 损失历史
        # [P423] 维度扩展执行器（列轴，P324-4 配置化 + Mixin 统一协议；原 :457-462 硬编码下沉）
        self._setup_dim_extension(enabled=dim_extension_enabled,
                                  threshold=dim_extension_threshold,
                                  max_d_model=max_d_model)
        self.cognitive_dim = cognitive_dim
        self.d_intent = d_intent
        self.num_loops = num_loops  # [P169] 循环次数
        self.adaptive_loops = adaptive_loops  # [P169] 自适应循环次数
        self.max_loops = max_loops  # [P169] 最大循环次数
        # [P331] 第三方模型层数
        self.source_num_layers = source_num_layers
        # [M1] 循环模式：instance/shared/mapped
        self.loop_mode = loop_mode
        # [P421] 循环权重注入器（mapped 模式推理切换第三方权重，默认无）
        self._loop_weight_injector = None
        if loop_mode == "shared":
            # [M1] 1 层 block 共享权重循环：n_layers 只实例化 1 份，深度由 num_loops 承载
            n_layers = 1
            _logger.info("[M1] 循环模式=shared：1 层共享权重循环 %d 次（省参 %dx）",
                         num_loops, num_loops)
        # [P332] MLA配置
        self.mla_enabled = mla_enabled
        self.mla_latent_dim = mla_latent_dim
        # [P170] VWN虚拟宽度配置
        self.use_virtual_width = use_virtual_width
        self.num_virtual_slots = num_virtual_slots
        self.num_access_slots = num_access_slots

        # Embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        # [P176] 权重绑定lm_head，需用小方差初始化（GPT标准std=0.02），否则logits爆炸
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(dropout)

        # RoPE频率
        self.register_buffer("freq_cis",
                             self._build_freq_cis(max_seq_len, self.head_dim))

        # 标准Transformer骨干（可加载第三方预训练权重）
        self.layers = nn.ModuleList([
            StandardTransformerBlock(d_model, n_heads, num_kv_heads, d_ff, dropout,
                                     head_dim=self.head_dim)
            for _ in range(n_layers)
        ])

        # [P331] 多层循环映射器（把第三方模型的多层权重映射到我们的循环层位置）
        self._loop_mapper = None
        if source_num_layers > 0 and LOOP_MAPPER_AVAILABLE:
            self._loop_mapper = MultiLayerLoopMapper(
                source_num_layers=source_num_layers,
                target_num_layers=n_layers,
                num_loops=num_loops,
            )
            _logger.info(
                '[P331] 多层循环映射器已启用：source=%d, target=%d, loops=%d, virtual=%d',
                source_num_layers, n_layers, num_loops,
                self._loop_mapper.total_virtual_layers,
            )

        # [P332] MLA自动启用（根据配置）
        if mla_enabled and MLA_AVAILABLE:
            for layer in self.layers:
                layer.enable_mla(latent_dim=mla_latent_dim)

        # [P169] 循环Transformer：循环间门控机制（只有num_loops>1时才创建）
        if num_loops > 1:
            self.loop_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid()
            )
            # 循环位置编码（区分不同循环轮次）
            # 使用max_loops作为大小，支持自适应循环时动态调整循环次数
            pe_size = max_loops if adaptive_loops else num_loops
            self.loop_position_encoding = nn.Parameter(
                torch.randn(pe_size, d_model) * 0.02
            )
            # 单独的循环归一化层（不复用output_norm，避免计算图问题）
            self.loop_norm = RMSNorm(d_model, eps=1e-6)
            # [P169] 自适应循环控制器（根据输入复杂度动态调整循环次数）
            if adaptive_loops:
                # 改进的loop_controller：使用更深的网络和LayerNorm提高稳定性
                self.loop_controller = nn.Sequential(
                    nn.Linear(d_model, d_model // 2),
                    nn.LayerNorm(d_model // 2),
                    nn.GELU(),
                    nn.Linear(d_model // 2, d_model // 4),
                    nn.LayerNorm(d_model // 4),
                    nn.GELU(),
                    nn.Linear(d_model // 4, 1),
                    nn.Sigmoid()
                )
                # 循环次数平滑参数（[P421] 0.5：int截断 4.6→4 死锁，0.5+round 收敛到 raw）
                self.loop_smoothing_factor = 0.5
                self._last_num_loops = num_loops
                # 训练warmup步数（训练初期使用固定循环次数）
                self.loop_warmup_steps = 100
                self._current_step = 0
            else:
                self.loop_controller = None
                self.loop_smoothing_factor = None
                self._last_num_loops = None
                self.loop_warmup_steps = None
                self._current_step = None
        else:
            self.loop_gate = None
            self.loop_position_encoding = None
            self.loop_norm = None
            self.loop_controller = None
        
        # [P170] VWN虚拟宽度状态空间
        if use_virtual_width:
            try:
                from common.L4_1_models.transformer.virtual_width_state_space import VirtualWidthStateSpace
                self.virtual_width_state = VirtualWidthStateSpace(
                    d_model=d_model,
                    num_slots=num_virtual_slots,
                    num_access_slots=num_access_slots,
                    dropout=dropout,
                )
            except ImportError as e:
                _logger.debug("__init__ 执行失败: %s", e)
                self.virtual_width_state = None
                self.use_virtual_width = False
        else:
            self.virtual_width_state = None

        # 四头认知层（MoE，保留作为可选认知增强，兼容旧权重）
        self.cognitive_layer = FourHeadCognitiveLayer(d_model, cognitive_dim)

        # I头（意图提取头，旁路）—— 核心创新
        # 从标准层隐藏状态提取意图，注入认知意识矩阵
        # [P211] 使用认读编码器进行全序列语义提取，降级回退最后一个token
        self.intent_head = IntentHead(
            d_model, d_intent,
            use_reading_encoder=use_reading_encoder,
            semantic_dim=semantic_dim,
        )

        # 认知意识矩阵（接收I头意图向量）
        self.awareness_matrix = CognitiveAwarenessMatrix(d_intent, cognitive_dim, workspace_dim)

        # 意识反馈投影（cognitive_dim → d_model）
        self.awareness_proj = nn.Linear(cognitive_dim, d_model)

        # 门控机制：初始为-10（sigmoid≈0），认知层和意识矩阵完全不干扰标准层
        # 随着训练进行，门控逐渐增大，认知层逐渐发挥作用
        self.cognitive_gate = nn.Parameter(torch.tensor(-2.0))  # 四头层门控
        self.awareness_gate = nn.Parameter(torch.tensor(-2.0))  # 意识矩阵门控

        # 输出层
        self.output_norm = RMSNorm(d_model, eps=1e-6)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 权重绑定
        self.lm_head.weight = self.embedding.weight

        # [T5/P423] 活跃子词表装配（cfg=None/关 → 零回归；失败回退原词表）
        if COMPACT_AVAILABLE:
            self._setup_vocab_compact(vocab_compact)

        # [P424] 品牌多代接入软标签蒸馏（GenerationCurriculum 挂点，配置化）
        self._generation_distill_enabled = bool(generation_distill
                                                and generation_distill.get("enabled", False))
        self._generation_distill_cfg = generation_distill or {}
        self._generation_distill_weight = float(
            (generation_distill or {}).get("weight", 0.1))
        self._generation_distill_w_decay = int(
            (generation_distill or {}).get("w_decay_steps", 0))
        self._generation_distill_w_mode = str(
            (generation_distill or {}).get("w_decay_mode", "linear"))
        self._gc = None
        if self._generation_distill_enabled:
            _logger.info("[P424] 代际蒸馏挂点启用: teacher=%s weight=%.2f temp=%.1f decay=%d mode=%s",
                         self._generation_distill_cfg.get("teacher_gen", "qwen2.5-0.5b"),
                         self._generation_distill_weight,
                         float(self._generation_distill_cfg.get("temperature", 2.0)),
                         self._generation_distill_w_decay,
                         self._generation_distill_w_mode)

        # 训练配置
        self._train_config = ComponentTrainConfig(
            name="language_four_head",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=1.0,
        )

        # [P417] RadixCache 前缀树缓存（配置化启用）
        self._radix_cache = None
        self._radix_cache_enabled = radix_cache_enabled
        if radix_cache_enabled:
            from common.L2_0_tools.kv_cache import create_kv_cache
            _kq = self._load_kv_quant_cfg()
            self._radix_cache = create_kv_cache(
                max_seq_len=radix_cache_max_seq_len,
                radix=True,
                quant=_kq,
            )
            _logger.info("[P417] RadixCache 已启用 (max_seq_len=%d, kv_quant=%s)",
                         radix_cache_max_seq_len, bool(_kq and _kq.get("enabled")))

        # [P0-lm] fp16 权重驻留（P985 配方：Linear 权重降 fp16 驻留，grad_dtype=fp32，
        # 前向 upcast 回 fp32 计算图；默认关。生产启用须配合 P985 引擎侧 fp32 Adam state 预填，
        # 否则首步 Adam 会按 fp16 参数分配 fp16 state → step dtype 报错）。
        self._fp16_resident = bool(fp16_resident_weights)
        if self._fp16_resident:
            self._apply_fp16_residency()

        _logger.info(
            f"FourHeadLanguageModel初始化(I头旁路架构): "
            f"vocab={vocab_size}, d_model={d_model}, layers={n_layers}, "
            f"heads={n_heads}, kv_heads={num_kv_heads}, "
            f"d_intent={d_intent}, workspace_dim={workspace_dim}, "
            f"radix_cache={self._radix_cache_enabled}, fp16_resident={self._fp16_resident}"
        )

    # ========================================================================
    # [P417] RadixCache 前缀树缓存接口
    # ========================================================================
    def enable_radix_cache(self, max_seq_len: int = 2048):
        """启用 RadixCache 前缀树缓存（推理时前缀复用）"""
        from common.L2_0_tools.kv_cache import create_kv_cache
        self._radix_cache = create_kv_cache(
            max_seq_len=max_seq_len,
            radix=True,
            quant=self._load_kv_quant_cfg(),
        )
        self._radix_cache_enabled = True
        _logger.info("[P417] RadixCache 已启用 (max_seq_len=%d)", max_seq_len)

    @staticmethod
    def _load_kv_quant_cfg():
        """[P453] 读 kv_quant 配置（失败降级 None，默认关闭不量化）。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            return (load_yaml_config("unified_training") or {}).get("kv_quant")
        except Exception as e:  # noqa: BLE001
            _logger.warning("_load_kv_quant_cfg 执行失败: %s", e)
            return None

    def disable_radix_cache(self):
        """禁用 RadixCache 前缀树缓存"""
        self._radix_cache = None
        self._radix_cache_enabled = False
        _logger.info("[P417] RadixCache 已禁用")

    # [P168] forward 组已提取到 four_head_forward_mixin.py

    # ========================================================================
    # 认读通路对外接口（[P2xx 语言区双通路] 与 generate 分离的"认读/理解"入口）
    # ========================================================================

    # [P168] generate/recognize 组已提取到 four_head_generate_mixin.py

    def count_parameters(self) -> Dict[str, int]:
        """统计参数量"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone = sum(p.numel() for p in self.layers.parameters())
        cognitive = sum(p.numel() for p in self.cognitive_layer.parameters())
        intent_head = sum(p.numel() for p in self.intent_head.parameters())
        awareness = sum(p.numel() for p in self.awareness_matrix.parameters())

        return {
            "total": total,
            "trainable": trainable,
            "backbone": backbone,
            "cognitive": cognitive,
            "intent_head": intent_head,
            "awareness": awareness,
        }

    # ========================================================================
    # [P0-lm] fp16 权重驻留（P985 配方，组件级 opt-in；默认关）
    # ========================================================================
    def _apply_fp16_residency(self) -> None:
        """把 nn.Linear 权重原地降 fp16 驻留（P985 同款四件套），省约一半权重驻留。

        机制（对齐 precision_governance_mixin，已 tmp 实证）：
          1. w.grad_dtype=fp32（torch 官方混合精度杠杆）→ backward 出 fp32 grad；
          2. w.data = w.data.half()（原地换数据，Parameter id 不变，优化器去重不破坏）；
          3. 实例级 forward 包装：计算时 weight.float() upcast 回 fp32，保持整张 fp32
             计算图契约（裸 cast 会在首个 matmul 崩 dtype）；
          4. 白名单：RMSNorm/LayerNorm/GroupNorm 仿射不 cast；
          5. 训练侧硬约束：生产启用必须由 P985 引擎在 Adam 首步前预填 fp32 state
             （本组件 __init__ 阶段优化器未建，不预填；默认关即不触发该路径）。
        """
        skip_types = ("LayerNorm", "GroupNorm", "RMSNorm")
        emb_ptr = self.embedding.weight.data_ptr()
        casted_mods = set()
        self._fp16_cast_param_ids: set = set()
        casted = 0
        for mod_name, mod in self.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if any(seg in mod_name for seg in skip_types):
                continue
            w = mod.weight
            if w is None or w.dtype != torch.float32:
                continue
            # [P0-lm] tied lm_head.weight == embedding.weight：跳过，否则 embedding 查表
            # 输出变 fp16，与被 upcast 到 fp32 的层权 first matmul dtype 错配。
            if w.data_ptr() == emb_ptr:
                continue
            w.grad_dtype = torch.float32
            w.data = w.data.half()
            self._fp16_cast_param_ids.add(id(w))
            if id(mod) not in casted_mods:
                def _upcast_forward(x, _m=mod):
                    # 权重存储 fp16，计算前 upcast 回 fp32（bias 同理）
                    return F.linear(
                        x,
                        _m.weight.float(),
                        _m.bias.float() if _m.bias is not None else None,
                    )
                mod.forward = _upcast_forward
                casted_mods.add(id(mod))
            casted += 1
        resid_mb = sum(p.numel() * p.element_size() for p in self.parameters()) / 1e6
        _logger.info(
            "[P0-lm] fp16 权重驻留启用: cast Linear %d 个, 权重驻留≈%.1fMB "
            "(grad/计算图保持 fp32; casted_param_ids=%d, 待引擎预填 fp32 Adam state)",
            casted, resid_mb, len(self._fp16_cast_param_ids),
        )

    def get_fp16_cast_param_ids(self) -> set:
        """[P0-lm] 暴露本组件 fp16 驻留参数 id 集合，供引擎 P985 收尾预填 fp32 Adam state。"""
        return getattr(self, "_fp16_cast_param_ids", set())


    
    def get_effective_depth(self) -> int:
        """[P169] 获取有效计算深度"""
        return self.n_layers * self.num_loops
    
    def get_effective_width(self) -> int:
        """[P170] 获取有效宽度（计算宽度 × 虚拟宽度倍数）"""
        if self.use_virtual_width and hasattr(self, 'virtual_width_state') and self.virtual_width_state is not None:
            return self.d_model * self.num_virtual_slots
        return self.d_model
    
    # [P168] VWN+load_pretrained 组已提取到 four_head_vwn_mixin.py


# ============================================================================
# 模块级自动注册函数
# ============================================================================

def bind_context_lifecycle(model: "FourHeadLanguageModel") -> Optional[Any]:
    """配置化接线（[P209 压缩精炼循环]，不硬编码）

    读取 configs/systems/lifecycle/context_lifecycle.yaml 的 wiring.enabled：
    - false（默认）→ 不绑定，返回 None（零回归）；
    - true → 实例化 ContextLifecycleManager 并绑定 标准层 + 四头认知层，
      存入 model._context_lifecycle 供训练/循环统一编排调用 on_step_end。
    L8：配置缺失/导入失败/绑定异常 → 返回 None，不影响注册。
    """
    try:
        import os as _os2
        import yaml as _y2
        _root = _os2.path.abspath(_os2.path.join(
            _os2.path.dirname(_os2.path.abspath(__file__)), *([".."] * 4)))
        _cfg_path = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _cfg_path = _get_cfg("context_lifecycle", required=False)
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            _logger.debug("bind_context_lifecycle 执行失败: %s", e)
            _cfg_path = None
        if not _cfg_path:
            _cfg_path = _os2.path.join(_root, "configs", "context_lifecycle.yaml")
        if not _os2.path.exists(_cfg_path):
            return None
        with open(_cfg_path, "r", encoding="utf-8") as _fh:
            _data = _y2.safe_load(_fh) or {}
        _wiring = _data.get("wiring") or {}
        if not _wiring.get("enabled"):
            return None

        from common.L4_0_engines.language.context_lifecycle_manager import (
            ContextLifecycleManager)
        mgr = ContextLifecycleManager(config_path=_cfg_path)
        layers = getattr(model, "layers", None)
        if _wiring.get("bind_standard_layer") and layers is not None:
            mgr.bind_standard_layer(layers)
        if _wiring.get("bind_four_head_layer"):
            four = getattr(model, "cognitive_layer", None) or getattr(
                model, "cognitive", None)
            if four is not None:
                mgr.bind_four_head_layer(four)
        setattr(model, "_context_lifecycle", mgr)
        setattr(model, "_lifecycle_step_hook",
                bool(_wiring.get("step_hook_enabled")))
        _logger.info("P209 上下文生命周期已配置化绑定: %s",
                     type(mgr).__name__)
        return mgr
    except Exception as _e:  # noqa: BLE001 — L8 零回归
        _logger.debug("P209 配置化绑定跳过(默认关或不可用): %s", str(_e)[:120])
        return None


def register_language_component() -> Optional[FourHeadLanguageModel]:
    """自动注册语言组件到全局ComponentRegistry

    系统启动时调用，确保FourHeadLanguageModel被WholeBrainTrainingEngine发现。
    遵循P145规则：通过核心扩展点接入，不创建独立模块。

    Returns:
        注册的模型实例（如果注册成功），否则None
    """
    try:
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

        registry = ComponentRegistry.get_instance()
        existing = registry.get("language_four_head")
        if existing is not None:
            _logger.info("语言组件已注册，跳过重复注册")
            return existing

        # [M1] 配置化注册：优先读 configs/model/brain_regions/language.yaml（P327 配置路由），
        # 读不到才 fallback 到默认参数（消除硬编码 24层/4循环）
        params = dict(
            vocab_size=151936,  # Qwen2.5词表大小（修正：之前误用151643）
            d_model=896,
            n_layers=24,  # Qwen2.5-0.5B层数
            n_heads=14,
            num_kv_heads=2,
            d_ff=4864,
            max_seq_len=32768,
            cognitive_dim=128,
            d_intent=256,
            workspace_dim=256,
            num_loops=4,  # [P187] 循环Transformer：24层循环4次≈96层有效深度
            adaptive_loops=True,  # [P187] 自适应循环：根据输入复杂度动态调整
            max_loops=8,  # [P187] 最大循环次数上限
        )
        try:
            # P327：走配置路由（routes.yaml 已注册 language_config →
            # configs/model/brain_regions/language.yaml），不硬编码路径
            from common.L3_0_base.config.config_router import get_config_path
            cfg_path = get_config_path("language_config", required=False)
            if cfg_path:
                import yaml as _y3
                with open(cfg_path, "r", encoding="utf-8") as _fh:
                    _cfg = _y3.safe_load(_fh) or {}
                _cfg_params = _cfg.get("params") or {}
                if _cfg_params:
                    params.update(_cfg_params)
                    _logger.info("[M1] 语言组件参数来自配置: %s (loop_mode=%s, n_layers=%s, num_loops=%s)",
                                 cfg_path, _cfg_params.get("loop_mode", "instance"),
                                 _cfg_params.get("n_layers"), _cfg_params.get("num_loops"))
        except Exception as _e:  # noqa: BLE001 — L8 配置不可用时保留 fallback
            _logger.warning("[M1] 读取语言配置失败，使用默认参数: %s", str(_e)[:120])

        model = FourHeadLanguageModel(**params)

        # [P209] 配置化绑定压缩精炼循环（默认关；enabled 后生效，不硬编码）
        bind_context_lifecycle(model)

        registry.register(model)
        _logger.info(
            f"语言组件已注册到ComponentRegistry: "
            f"参数={model.count_parameters()['total']:,}, "
            f"I头={model.count_parameters()['intent_head']:,}"
        )
        return model

    except Exception as e:
        _logger.error(f"语言组件注册失败: {e}")
        return None


# 模块导入时自动注册（如果启用了自动注册）
import os as _os
if _os.environ.get("TIANDAO_AUTO_REGISTER_LANGUAGE", "1") == "1":
    try:
        register_language_component()
    except Exception as e:
        _logger.warning("four_head_model 执行失败: %s", e)


def recognize_input(input_ids: torch.Tensor,
                    prefix: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """系统级认读入口（双通路：认读 recognize ↔ 生成 generate）

    从 ComponentRegistry 取已注册的 language_four_head 并调用其 recognize()。
    L8：注册中心不可用 / 模型未注册 / 调用异常 → 结构化错误，绝不 crash。

    Args:
        input_ids: (batch, seq_len) 待认读文本 token
        prefix: (batch, prefix_len, d_model) 可选感知前缀

    Returns:
        recognize() 的结构化结果（recognized=False 表示认读不可用）
    """
    try:
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry
        model = ComponentRegistry.get_instance().get("language_four_head")
    except Exception as _e:  # noqa: BLE001 — L8
        return {"recognized": False, "error": f"注册中心不可用: {str(_e)[:120]}"}
    if model is None:
        return {"recognized": False, "error": "language_four_head 未注册"}
    return model.recognize(input_ids, prefix=prefix)










