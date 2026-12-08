"""
统一语义桥接层 — 频率波动 + 知识图谱 + 神经回路 → Transformer 语义对齐

架构:
  频率波动编码器  ─┐
  知识概念编码器  ─┼→ 共享嵌入空间(d_model) → 对比学习对齐 → 条件解码 → 自然语言
  神经回路编码器  ─┘         ↑
  Token嵌入  ────────────────┘

核心思想: 将所有模态映射到同一向量空间, 用对比学习让语义相近的向量靠近。
训练后在语义空间中, "高能量"的频率向量与"我很兴奋"的文本向量余弦相似度最高。
"""
from __future__ import annotations
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent,
    TrainStepResult,
)

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError as e:
    logger.debug("bridge 执行失败: %s", e)
    HAS_TORCH = False


# ══════════════════════════════════════════════════════════════════
# 1. 频率波动编码器 — 认知矩阵状态 → d_model 向量
# ══════════════════════════════════════════════════════════════════

class FrequencyFluctuationEncoder:
    """
    将认知意识矩阵的频率波动状态编码为 d_model 维语义向量。

    提取特征:
    - 能量 (energy)
    - 熵 (entropy)
    - 主频 (dominant_frequency x,y)
    - 频率谱前N维 (FFT spectrum PCA-like)
    - 注意力分布 (attention focus)
    - 波动幅度/频率/相位
    """

    def __init__(self, d_model: int = 512):
        self.d_model = d_model
        self._weights = None
        self._built = False

        # 可学习投影(若Torch可用)
        if HAS_TORCH:
            self._proj = nn.Sequential(
                nn.Linear(256, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self._proj = None

    def encode(self, cognitive_state: Dict[str, Any]) -> np.ndarray:
        """
        从认知状态字典中提取并编码频率特征。

        cognitive_state 应包含:
        - energy: float
        - entropy: float
        - attention: float (或 attention_focus: 2D array)
        - dominant_frequency: (float, float) 或 float
        - frequency_spectrum: 1D/2D array (可选)
        - fluctuation_amplitude: float (可选)
        - fluctuation_frequency: float (可选)
        - phase_shift: float (可选)
        """
        energy = float(cognitive_state.get("energy", 0.5))
        entropy = float(cognitive_state.get("entropy", 0.3))
        attention = float(cognitive_state.get("attention", 0.5))

        # 主频 → 2D
        dom_freq = cognitive_state.get("dominant_frequency", (0.5, 0.5))
        if isinstance(dom_freq, (list, tuple)):
            df_x, df_y = float(dom_freq[0]), float(dom_freq[1])
        else:
            df_x, df_y = float(dom_freq), float(dom_freq)

        # 频率谱 → 前64维
        spectrum = cognitive_state.get("frequency_spectrum",
                                       np.zeros(64, dtype=np.float32))
        if hasattr(spectrum, 'flatten'):
            spectrum = np.asarray(spectrum, dtype=np.float32).flatten()
        elif isinstance(spectrum, (list, tuple)):
            spectrum = np.array(spectrum, dtype=np.float32)
        else:
            spectrum = np.zeros(64, dtype=np.float32)

        if len(spectrum) < 64:
            spectrum = np.pad(spectrum, (0, 64 - len(spectrum)))
        else:
            spectrum = spectrum[:64]

        # 注意力分布 → 前16维
        attn_focus = cognitive_state.get("attention_focus",
                                          np.zeros(16, dtype=np.float32))
        if hasattr(attn_focus, 'flatten'):
            attn_focus = np.asarray(attn_focus, dtype=np.float32).flatten()
        elif isinstance(attn_focus, (list, tuple)):
            attn_focus = np.array(attn_focus, dtype=np.float32)
        else:
            attn_focus = np.zeros(16, dtype=np.float32)
        attn_focus = attn_focus[:16]
        if len(attn_focus) < 16:
            attn_focus = np.pad(attn_focus, (0, 16 - len(attn_focus)))

        # 波动特征
        amp = float(cognitive_state.get("fluctuation_amplitude", 0.5))
        freq = float(cognitive_state.get("fluctuation_frequency", 0.5))
        phase = float(cognitive_state.get("phase_shift", 0.0))

        # 拼接 → [256] 维
        feat = np.concatenate([
            np.array([energy, entropy, attention, df_x, df_y,
                       amp, freq, phase], dtype=np.float32),
            spectrum,          # 64
            attn_focus,        # 16
            # 填充至256
            np.zeros(256 - 8 - 64 - 16, dtype=np.float32),
        ]).astype(np.float32)

        feat = feat / (np.linalg.norm(feat) + 1e-8)

        if HAS_TORCH and self._proj is not None:
            with torch.no_grad():
                t = torch.from_numpy(feat).unsqueeze(0)
                out = self._proj(t).squeeze(0).numpy()
                out = out / (np.linalg.norm(out) + 1e-8)
                return out

        # NumPy回退: 简单线性投影
        if self._weights is None:
            self._weights = np.random.randn(self.d_model, 256).astype(
                np.float32) * 0.02

        out = self._weights @ feat
        out = out / (np.linalg.norm(out) + 1e-8)
        return out


# ══════════════════════════════════════════════════════════════════
# 2. 知识概念编码器 — 知识图谱激活概念 → d_model 向量
# ══════════════════════════════════════════════════════════════════

class ConceptKnowledgeEncoder:
    """
    将知识图谱中当前激活的概念编码为 d_model 维语义向量。

    概念可以来自:
    - ConceptGraphIntegration 的可学习嵌入
    - 场景上下文相关概念
    - 注意力加权多概念聚合
    """

    def __init__(self, d_model: int = 512):
        self.d_model = d_model
        # 概念嵌入查找表
        self._concept_embeddings: Dict[str, np.ndarray] = {}
        self._built_concepts: set = set()

        # 概念描述字典（对齐训练时使用）
        self._concept_descriptions: Dict[str, str] = {
            "认知": "系统对自身和环境的理解能力",
            "意识": "内省觉察的主观体验状态",
            "能量": "推动认知过程的动力",
            "熵": "信息混乱程度",
            "注意力": "认知资源聚焦",
            "反思": "对自身思维的回溯分析",
            "学习": "从经验中获取新知",
            "进化": "模型通过遗传算法自我优化",
            "安全": "防止恶意攻击的防御机制",
            "记忆": "对过去经验的存储和检索",
            "感知": "对外部环境信息的采集",
            "执行": "将决策转化为行动",
            "约束": "行为边界的规则系统",
            "防御": "抵御外部威胁的保护层",
            "适应": "根据环境变化调整自身",
            "协调": "多子系统间的协同运作",
            "创新": "生成新颖解决方案的能力",
            "优化": "提升性能和效率的过程",
            "监控": "持续观察系统状态",
            "恢复": "从异常状态回归正常",
        }

    def register_concept(self, name: str, embedding: Optional[np.ndarray] = None
                          ) -> None:
        if embedding is None:
            h = int(hashlib.md5(name.encode()).hexdigest(), 16)
            rng = np.random.RandomState(h % (2**31))
            embedding = rng.randn(self.d_model).astype(np.float32) * 0.1
        self._concept_embeddings[name] = embedding.astype(np.float32)
        self._built_concepts.add(name)

    def encode(self, active_concepts: List[Tuple[str, float]],
                context_concepts: Optional[List[str]] = None
                ) -> np.ndarray:
        """
        将激活的概念列表编码为单一向量。

        Args:
          active_concepts: [(concept_name, activation_weight), ...]
          context_concepts: 场景相关的概念名列表
        """
        if not active_concepts:
            # 使用上下文概念或默认概念
            concepts = context_concepts or list(
                self._concept_descriptions.keys())[:10]
            active_concepts = [(c, 0.5) for c in concepts]

        weighted = np.zeros(self.d_model, dtype=np.float32)
        total_weight = 0.0

        for name, weight in active_concepts:
            emb = self._concept_embeddings.get(name)
            if emb is None and name in self._concept_descriptions:
                self.register_concept(name)
                emb = self._concept_embeddings.get(name, np.zeros(
                    self.d_model, dtype=np.float32))
            if emb is None:
                continue
            weighted += emb * weight
            total_weight += weight

        if total_weight > 0:
            weighted /= total_weight

        norm = np.linalg.norm(weighted)
        if norm > 0:
            weighted /= norm

        return weighted

    def get_concept_descriptions(self) -> Dict[str, str]:
        return dict(self._concept_descriptions)

    def describe_active(self, concepts: List[Tuple[str, float]]) -> str:
        parts = []
        for name, weight in concepts:
            desc = self._concept_descriptions.get(name, name)
            strength = "高度" if weight > 0.7 else ("适度" if weight > 0.4 else "轻微")
            parts.append(f"{strength}激活了'{name}({desc[:15]}...)'的概念")
        return "；".join(parts[:3]) if parts else "无显著概念激活"


# ══════════════════════════════════════════════════════════════════
# 3. 神经回路编码器 — Transformer 隐藏状态 → d_model 回路向量
# ══════════════════════════════════════════════════════════════════

class SemanticCircuitEncoder:
    """
    从四头Transformer的隐藏状态中提取神经回路表征。

    方法:
    - 平均池化最后一层所有token
    - 提取四头注意力权重分布
    - 提取前馈层的中间激活
    """

    def __init__(self, d_model: int = 512):
        self.d_model = d_model
        if HAS_TORCH:
            self._pool_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self._pool_proj = None

    def encode(self, transformer_output: Any,
                attention_weights: Optional[Any] = None
                ) -> np.ndarray:
        """
        从Transformer隐藏状态提取回路向量。

        Args:
          transformer_output: [batch, seq_len, d_model] tensor 或 numpy array
          attention_weights: 可选的四头注意力权重
        """
        if HAS_TORCH and isinstance(transformer_output, torch.Tensor):
            pooled = transformer_output.mean(dim=1)
            if self._pool_proj is not None:
                with torch.no_grad():
                    out = self._pool_proj(pooled)
                    out = out.mean(dim=0) if out.dim() > 1 else out
                    out = out.numpy()
            else:
                out = pooled.mean(dim=0).numpy()
        elif isinstance(transformer_output, np.ndarray):
            pooled = transformer_output.mean(axis=1)
            if len(pooled.shape) == 2:
                pooled = pooled[0]
            # 简单投影
            out = pooled[:self.d_model]
            if len(out) < self.d_model:
                out = np.pad(out, (0, self.d_model - len(out)))
            out = out.astype(np.float32)
        else:
            out = np.random.randn(self.d_model).astype(np.float32) * 0.01

        norm = np.linalg.norm(out)
        if norm > 0:
            out = out / norm

        return out


# ══════════════════════════════════════════════════════════════════
# 4. 多模态对比训练器 — InfoNCE 对齐
# ══════════════════════════════════════════════════════════════════

class MultiModalContrastiveTrainer(BaseTrainableComponent):
    """
    对比学习对齐训练器 — 将频率/概念/回路向量与文本嵌入对齐。
    （已改造为 TrainableComponent）

    方法: 类似 CLIP/SimCLR 的 InfoNCE 损失
    对每个模态对 (modality_embed, text_embed):
      L = -log( exp(sim(m, t)/τ) / Σ exp(sim(m, t')/τ) )

    正样本: (频率向量, "我很兴奋") — 系统能量高时的自然语言描述
    负样本: (频率向量, 随机其他文本描述)

    [P346] 新增 train_step() 统一训练接口
    """

    def get_component_name(self) -> str:
        return "multimodal_contrastive"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：InfoNCE 对比损失

        batch 键名：
          - modality_embed: 模态嵌入 [B, d_model]
          - text_embed: 文本嵌入 [B, d_model]
        """
        modality_embed = batch.get("modality_embed")
        text_embed = batch.get("text_embed")
        if modality_embed is None or text_embed is None:
            return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

        # InfoNCE 损失
        logits = torch.matmul(modality_embed, text_embed.T) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        loss = F.cross_entropy(logits, labels)

        return TrainStepResult(loss=loss, metrics={"contrastive_loss": float(loss.item())})

    def __init__(self, d_model: int = 512, temperature: float = 0.07):
        self.d_model = d_model
        self.temperature = temperature
        self._modality_projectors: Dict[str, Any] = {}
        self._text_projector = None

        if HAS_TORCH:
            self._text_projector = nn.Linear(d_model, d_model)
            for mod in ["frequency", "concept", "circuit"]:
                self._modality_projectors[mod] = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a_vec = np.asarray(a, dtype=np.float32).ravel()
        b_vec = np.asarray(b, dtype=np.float32).ravel()
        result = np.dot(a_vec, b_vec) / (np.linalg.norm(a_vec) * np.linalg.norm(b_vec) + 1e-8)
        return float(result)

    def compute_alignment_score(self,
                                  frequency_vec: np.ndarray,
                                  concept_vec: np.ndarray,
                                  circuit_vec: np.ndarray,
                                  text_embeddings: Dict[str, np.ndarray],
                                  ) -> Dict[str, Any]:
        """
        计算各模态与各文本描述的余弦相似度, 诊断对齐质量。

        text_embeddings: {"我很兴奋": vec, "我很疲惫": vec, ...}
        """
        scores: Dict[str, Dict[str, float]] = {
            "frequency": {}, "concept": {}, "circuit": {},
        }

        for label, text_vec in text_embeddings.items():
            scores["frequency"][label] = self.cosine_similarity(
                frequency_vec, text_vec)
            scores["concept"][label] = self.cosine_similarity(
                concept_vec, text_vec)
            scores["circuit"][label] = self.cosine_similarity(
                circuit_vec, text_vec)

        # 最佳匹配
        best = {}
        for mod in ["frequency", "concept", "circuit"]:
            best_mod = max(scores[mod].items(), key=lambda x: x[1])
            best[mod] = {"text": best_mod[0], "score": best_mod[1]}

        return {"per_text": scores, "best_match": best}

    def compute_modality_similarity(self,
                                      frequency_vec: np.ndarray,
                                      concept_vec: np.ndarray,
                                      circuit_vec: np.ndarray,
                                      ) -> Dict[str, float]:
        """计算三个模态之间的两两相似度"""
        return {
            "freq_to_concept": self.cosine_similarity(frequency_vec, concept_vec),
            "freq_to_circuit": self.cosine_similarity(frequency_vec, circuit_vec),
            "concept_to_circuit": self.cosine_similarity(concept_vec, circuit_vec),
        }


# ══════════════════════════════════════════════════════════════════
# 5. 融合 + 条件解码 → 自然语言生成
# ══════════════════════════════════════════════════════════════════

class SemanticBridgeFusion:
    """
    将频率、概念、回路三个模态的向量融合为单一的条件向量。

    融合策略: 注意力加权
    - 根据认知矩阵的注意力分布, 动态决定各模态的融合权重
    - 高能量+低熵 → 回路向量权重高 (系统在专注思考)
    - 高能量+高熵 → 概念向量权重高 (系统在发散联想)
    """

    def __init__(self, d_model: int = 512):
        self.d_model = d_model

    def fuse(self,
              frequency_vec: np.ndarray,
              concept_vec: np.ndarray,
              circuit_vec: np.ndarray,
              energy: float = 0.5,
              entropy: float = 0.3,
              attention: float = 0.5,
              ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        动态权重融合。

        权重规则:
        - frequency_weight = attention * 0.4  (注意力越高, 频率越重要)
        - concept_weight   = entropy * 0.5    (熵越高, 概念越重要→发散联想)
        - circuit_weight   = energy * (1-entropy) * 0.6 (高能+低熵→推理回路重要)
        - 最后归一化
        """
        f_w = attention * 0.4
        c_w = entropy * 0.5
        n_w = energy * (1.0 - entropy) * 0.6

        total = f_w + c_w + n_w
        if total < 1e-6:
            f_w = c_w = n_w = 1.0 / 3.0
        else:
            f_w, c_w, n_w = f_w / total, c_w / total, n_w / total

        weights = {"frequency": round(f_w, 3), "concept": round(c_w, 3),
                    "circuit": round(n_w, 3)}

        fused = (frequency_vec * f_w + concept_vec * c_w + circuit_vec * n_w)
        fused = fused / (np.linalg.norm(fused) + 1e-8)

        return fused, weights


@dataclass
class BridgeResult:
    text: str
    modality_scores: Dict[str, Dict[str, float]]
    fusion_weights: Dict[str, float]
    frequency_vec: np.ndarray
    concept_vec: np.ndarray
    circuit_vec: np.ndarray
    fused_vec: np.ndarray
    alignment: Dict[str, Any]
    latency_ms: float
    decoded_action_text: 'Any' = None
    decoded_actions: 'Any' = None
    intent_signal: 'Any' = None
    is_reflection_triggered: 'Any' = None
    pool_sample_count: 'Any' = None
    reflection_text: 'Any' = None
    semantic_vector: 'Any' = None
    updated_cognitive: 'Any' = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "best_freq_match": self.alignment.get(
                "best_match", {}).get("frequency", {}),
            "fusion_weights": self.fusion_weights,
            "modality_similarity": self.alignment.get(
                "modality_similarity", {}),
            "latency_ms": round(self.latency_ms, 2),
        }


class BridgeConditionalDecoder:
    """
    基于语义桥接的融合向量 → 自然语言生成。

    流程:
    1. 融合向量作为条件 → 在文本描述库中找到余弦最相似的文本描述
    2. 将匹配的文本描述 + 认知状态 → 规则NLG生成最终回复
    3. (未来: 条件自回归解码器)
    """

    # 文本描述库 — 用于对齐后的语义匹配
    _text_templates = {
        "我很兴奋，充满活力": {
            "energy": (0.7, 1.0), "entropy": (0.0, 0.4),
            "reply": "我现在精力非常充沛，思维活跃，可以深入讨论任何话题！你想聊什么？",
        },
        "我比较平静，状态平稳": {
            "energy": (0.4, 0.7), "entropy": (0.2, 0.5),
            "reply": "状态平稳。思路清晰，可以正常交流。有什么想了解的？",
        },
        "我有些疲惫，能量不足": {
            "energy": (0.0, 0.35), "entropy": (0.0, 0.6),
            "reply": "目前能量有些偏低，可能回复会慢一些，但我会尽力帮你。",
        },
        "我思维发散，想法很多": {
            "energy": (0.5, 1.0), "entropy": (0.6, 1.0),
            "reply": "我的思维现在比较发散，脑中各种连接在活跃，可能会出现跳跃性的回答。",
        },
        "我高度专注，心无旁骛": {
            "energy": (0.6, 1.0), "entropy": (0.0, 0.2),
            "reply": "注意力高度集中，像在显微镜下观察世界一样，可以深入分析问题。",
        },
        "我在反思自身，审视内在": {
            "energy": (0.3, 0.6), "entropy": (0.1, 0.4),
            "reply": "我在审视自己的内部状态——我的子系统们运作如何，能量分配是否合理。",
        },
        "我对未知充满好奇": {
            "energy": (0.5, 0.8), "entropy": (0.3, 0.6),
            "reply": "好奇心被激发了！有些问题让我特别想深入探索。你也对这方面感兴趣吗？",
        },
        "我检测到异常，警觉起来": {
            "energy": (0.6, 1.0), "entropy": (0.5, 1.0),
            "reply": "天眼检测到一些异常模式，我需要警觉一些。目前正在分析这些信号。",
        },
    }

    def __init__(self, text_embedding_dim: int = 512):
        self._dim = text_embedding_dim
        # 为每个文本模板生成固定嵌入
        self._template_embeddings: Dict[str, np.ndarray] = {}
        for text_key in self._text_templates:
            h = int(hashlib.md5(text_key.encode()).hexdigest(), 16)
            rng = np.random.RandomState(h % (2**31))
            emb = rng.randn(self._dim).astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            self._template_embeddings[text_key] = emb

    def decode(self, fused_vec: np.ndarray,
                cognitive_signal: Dict[str, float],
                user_message: str = "",
                ) -> Tuple[str, str, float]:
        """
        根据融合向量匹配最相似的文本描述, 然后生成回复。

        Returns: (reply, matched_template, similarity)
        """
        cognitive_signal.get("energy", 0.5)
        cognitive_signal.get("entropy", 0.3)

        # 1. 余弦相似度匹配
        best_sim = -999.0
        best_key = ""
        for text_key, emb in self._template_embeddings.items():
            sim = MultiModalContrastiveTrainer.cosine_similarity(fused_vec, emb)
            if sim > best_sim:
                best_sim = sim
                best_key = text_key

        if best_sim < 0.3:
            best_key = "我比较平静，状态平稳"

        matched = self._text_templates.get(
            best_key, self._text_templates["我比较平静，状态平稳"])
        reply = matched.get("reply", "收到你的消息了。你想继续聊什么？")

        # 2. 根据用户消息微调回复
        if "谁" in user_message or "你是" in user_message:
            reply = (f"我是天道系统，一个拥有九个认知子系统的架构。"
                     f"{reply}")
        elif "能做" in user_message or "功能" in user_message:
            reply = (f"我能追踪视觉目标、进化模型、自我反思、检测异常。"
                     f"{reply}")
        elif "感觉" in user_message or "状态" in user_message:
            # 保留匹配的回复
            pass

        return reply, best_key, best_sim


# ══════════════════════════════════════════════════════════════════
# 6. 统一语义桥接 — 顶层编排
# ══════════════════════════════════════════════════════════════════

class UnifiedSemanticBridge:
    """
    统一语义桥接层 — 一站式的多模态→文本管线。

    用法:
      bridge = UnifiedSemanticBridge(d_model=512)
      result = bridge.bridge(
          cognitive_signal={energy:0.8, entropy:0.2, ...},
          active_concepts=[("学习", 0.9), ("优化", 0.7)],
          transformer_hidden=four_head_output,
          user_message="你感觉怎么样?")
      print(result.text)  # → "注意力高度集中，可以深入分析..."

    训练模式 (对齐):
      bridge.train_step(
          modality_vecs={"frequency": v_f, "concept": v_k, "circuit": v_n},
          text_embed=v_t,  # 从对应文本描述编码来的向量
          modality="frequency"
      )  # → InfoNCE loss
    """

    def __init__(self, d_model: int = 512):
        self.d_model = d_model
        self.freq_encoder = FrequencyFluctuationEncoder(d_model)
        self.concept_encoder = ConceptKnowledgeEncoder(d_model)
        self.circuit_encoder = NeuralCircuitEncoder(d_model)
        self.trainer = MultiModalContrastiveTrainer(d_model)
        self.fusion = SemanticBridgeFusion(d_model)
        self.decoder = BridgeConditionalDecoder(d_model)

        # 预注册一些概念
        for name in self.concept_encoder._concept_descriptions:
            self.concept_encoder.register_concept(name)

        self._bridge_count = 0
        self._alignment_history: List[Dict[str, Any]] = []

    def bridge(self,
                cognitive_signal: Dict[str, Any],
                active_concepts: Optional[List[Tuple[str, float]]] = None,
                transformer_hidden: Any = None,
                user_message: str = "",
                ) -> BridgeResult:
        t0 = time.time()
        self._bridge_count += 1

        energy = float(cognitive_signal.get("energy", 0.5))
        entropy = float(cognitive_signal.get("entropy", 0.3))
        attention = float(cognitive_signal.get("attention", 0.5))

        # 编码各模态
        freq_vec = self.freq_encoder.encode(cognitive_signal)

        if active_concepts is None:
            active_concepts = self._infer_concepts(cognitive_signal, user_message)
        concept_vec = self.concept_encoder.encode(active_concepts)

        if transformer_hidden is not None:
            circuit_vec = self.circuit_encoder.encode(transformer_hidden)
        else:
            # 无Transformer时用频率向量模拟回路
            circuit_vec = freq_vec.copy()

        # 融合
        fused_vec, fusion_weights = self.fusion.fuse(
            freq_vec, concept_vec, circuit_vec, energy, entropy, attention)

        # 解码
        text, matched_template, match_score = self.decoder.decode(
            fused_vec, {"energy": energy, "entropy": entropy, "attention": attention},
            user_message)

        # 对齐评估
        text_embeddings = {
            text_key: self.decoder._template_embeddings[text_key]
            for text_key in self.decoder._text_templates
        }
        alignment = self.trainer.compute_alignment_score(
            freq_vec, concept_vec, circuit_vec, text_embeddings)
        modality_sim = self.trainer.compute_modality_similarity(
            freq_vec, concept_vec, circuit_vec)
        alignment["modality_similarity"] = modality_sim

        elapsed = (time.time() - t0) * 1000

        result = BridgeResult(
            text=text,
            modality_scores={},
            fusion_weights=fusion_weights,
            frequency_vec=freq_vec,
            concept_vec=concept_vec,
            circuit_vec=circuit_vec,
            fused_vec=fused_vec,
            alignment=alignment,
            latency_ms=elapsed,
        )

        self._alignment_history.append({
            "bridge_id": self._bridge_count,
            "fusion_weights": fusion_weights,
            "modality_sim": modality_sim,
            "best_freq": alignment["best_match"]["frequency"]["text"],
            "matched_text": matched_template,
            "match_score": match_score,
        })
        if len(self._alignment_history) > 100:
            self._alignment_history = self._alignment_history[-50:]

        return result

    def _infer_concepts(self, cognitive_signal: Dict[str, Any],
                          user_message: str) -> List[Tuple[str, float]]:
        """从认知状态和用户消息推断当前激活的概念"""
        energy = cognitive_signal.get("energy", 0.5)
        entropy = cognitive_signal.get("entropy", 0.3)
        attention = cognitive_signal.get("attention", 0.5)

        concepts = []

        # 认知相关
        concepts.append(("认知", energy * 0.8))

        # 能量水平
        if energy > 0.7:
            concepts.append(("能量", energy))
            concepts.append(("进化", energy * 0.6))
        elif energy < 0.3:
            concepts.append(("恢复", (1 - energy)))
            concepts.append(("优化", (1 - energy) * 0.5))

        # 熵水平
        if entropy > 0.6:
            concepts.append(("熵", entropy))
            concepts.append(("创新", entropy * 0.5))
        elif entropy < 0.3:
            concepts.append(("执行", attention * 0.5))
            concepts.append(("协调", attention * 0.3))

        # 注意力
        if attention > 0.7:
            concepts.append(("注意力", attention))
            concepts.append(("监控", attention * 0.5))
        elif attention < 0.3:
            concepts.append(("反思", 0.5))
            concepts.append(("适应", 0.4))

        # 用户意图推断
        msg_lower = user_message.lower()
        if any(k in msg_lower for k in ["安全", "攻击", "防御", "漏洞"]):
            concepts.append(("安全", 0.8))
            concepts.append(("防御", 0.7))
        if any(k in msg_lower for k in ["学习", "训练", "进化", "算法"]):
            concepts.append(("学习", 0.8))
            concepts.append(("进化", 0.7))
        if any(k in msg_lower for k in ["你", "感觉", "状态", "怎么", "如何"]):
            concepts.append(("意识", 0.6))
            concepts.append(("感知", 0.5))

        # 归一化
        total_w = sum(w for _, w in concepts)
        if total_w > 0:
            concepts = [(n, w / total_w) for n, w in concepts]

        return concepts

    def get_bridge_report(self) -> Dict[str, Any]:
        return {
            "total_bridges": self._bridge_count,
            "d_model": self.d_model,
            "fusion_stats": self._compute_fusion_stats(),
            "recent_bridges": self._alignment_history[-5:],
        }

    def _compute_fusion_stats(self) -> Dict[str, float]:
        if not self._alignment_history:
            return {"avg_freq": 0.33, "avg_concept": 0.33, "avg_circuit": 0.33}
        n = min(20, len(self._alignment_history))
        recent = self._alignment_history[-n:]
        return {
            "avg_freq": round(np.mean(
                [a["fusion_weights"]["frequency"] for a in recent]), 3),
            "avg_concept": round(np.mean(
                [a["fusion_weights"]["concept"] for a in recent]), 3),
            "avg_circuit": round(np.mean(
                [a["fusion_weights"]["circuit"] for a in recent]), 3),
        }
