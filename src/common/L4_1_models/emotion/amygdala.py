# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
杏仁核情感模块 — 快速情感评估 + TD-λ 条件反射

实现：
  - 快速通路：情感查表（NRC-VAD Lexicon 映射） + 浅层 MLP 前馈
  - 慢速通路：VAD 三维回归 + 上下文感知
  - TD-λ 学习：情感条件反射 — 预测→实际→修正评估偏好

基类：BaseEmotionEvaluator (L3_0_base.base.emotion)
"""
from __future__ import annotations
from common.L4_1_models.emotion.amygdala_trainable_mixin import AmygdalaTrainableMixin
from common.L4_1_models.emotion.amygdala_neuro_modulator_patch import (
    extend_amygdala_with_neuro_modulator,
    get_amygdala_neuro_modulation_stats,
)

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Any, Dict, Optional, List

from common.L3_0_base.base.emotion.evaluator import (
    BaseEmotionEvaluator, EmotionVector, EmotionMemory,
)
from common.L3_0_base.models_neural.module_builder import ModuleBuilder
from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

logger = logging.getLogger("AmygdalaEmotionModule")


# 简化版 NRC-VAD Lexicon：20 个锚点词的情感标注
_VAD_ANCHORS = {
    # (valence, arousal, dominance) → 来自 VAD 三维情感空间
    "joy":      (0.85, 0.75, 0.70),
    "excitement": (0.80, 0.90, 0.65),
    "love":     (0.90, 0.60, 0.55),
    "peace":    (0.70, 0.20, 0.60),
    "surprise": (0.50, 0.80, 0.40),
    "neutral":  (0.00, 0.30, 0.50),
    "boredom":  (-0.30, 0.15, 0.40),
    "sadness":  (-0.70, 0.25, 0.30),
    "fear":     (-0.75, 0.85, 0.20),
    "anger":    (-0.80, 0.90, 0.60),
    "disgust":  (-0.85, 0.50, 0.40),
    "anxiety":  (-0.60, 0.80, 0.25),
    "threat":   (-0.90, 0.95, 0.15),
    "reward":   (0.80, 0.70, 0.55),
    "curiosity": (0.50, 0.65, 0.50),
    "trust":    (0.75, 0.30, 0.60),
    "confusion": (-0.10, 0.60, 0.35),
    "frustration": (-0.65, 0.80, 0.30),
    "hope":     (0.60, 0.55, 0.45),
    "regret":   (-0.55, 0.40, 0.30),
}

# 离散词 → 标签映射（P32-7 扩展：从 5 种扩展到 20+ 种细粒度情绪标签）
# 基于 VAD 三维空间（valence × arousal × dominance）联合判定
_DISCRETE_LABELS = {
    range(-100, -61): "negative",
    range(-60, -21):  "concern",
    range(-20, 21):   "neutral",
    range(21, 60):    "positive",
    range(61, 101):   "enthusiastic",
}

# P32-7: 细粒度情绪标签映射（基于 VAD 三维联合判定）
# 相比 _DISCRETE_LABELS 仅按 valence 分 5 类，这里按 VAD 三维联合分 22 类
# P32-7 修订：补充 [0.2,0.4] 区间的低/中唤醒标签，避免兜底回退到粗粒度
_FINE_GRAINED_LABELS = [
    # (valence_min, valence_max, arousal_min, arousal_max, dominance_min, dominance_max, label)
    # ── 高正效价（愉悦类）──
    ( 0.6,  1.0,  0.7,  1.0,  0.5,  1.0, "elation"),       # 欣喜若狂
    ( 0.6,  1.0,  0.4,  0.7,  0.5,  1.0, "joy"),            # 喜悦
    ( 0.6,  1.0,  0.0,  0.4,  0.5,  1.0, "contentment"),    # 满足
    ( 0.6,  1.0,  0.7,  1.0,  0.0,  0.5, "excitement"),     # 兴奋
    ( 0.4,  0.6,  0.5,  0.8,  0.4,  0.6, "amusement"),      # 愉悦
    # ── 低正效价（轻度愉悦类，P32-7 新增）──
    ( 0.2,  0.4,  0.6,  1.0,  0.3,  0.6, "surprise"),       # 惊讶
    ( 0.2,  0.4,  0.3,  0.6,  0.4,  0.7, "interest"),       # 兴趣（轻度愉悦+中等唤醒）
    ( 0.2,  0.4,  0.0,  0.3,  0.4,  0.7, "relaxation"),     # 放松（轻度愉悦+低唤醒）
    ( 0.2,  0.4,  0.3,  0.6,  0.2,  0.4, "hope"),           # 希望（轻度愉悦+中等唤醒+低掌控）
    # ── 中性效价（中性类）──
    (-0.2,  0.2,  0.0,  0.3,  0.4,  0.6, "calm"),           # 平静
    (-0.2,  0.2,  0.3,  0.6,  0.3,  0.6, "curiosity"),      # 好奇
    (-0.2,  0.2,  0.6,  1.0,  0.2,  0.5, "alertness"),      # 警觉
    (-0.4, -0.2,  0.0,  0.3,  0.3,  0.6, "boredom"),        # 无聊
    (-0.4, -0.2,  0.3,  0.6,  0.2,  0.5, "confusion"),      # 困惑
    # ── 负效价（不适类）──
    (-0.6, -0.4,  0.0,  0.3,  0.3,  0.6, "melancholy"),     # 忧郁
    (-0.6, -0.4,  0.6,  1.0,  0.2,  0.5, "frustration"),    # 挫败
    (-1.0, -0.6,  0.0,  0.3,  0.2,  0.4, "sadness"),        # 悲伤
    (-1.0, -0.6,  0.3,  0.7,  0.2,  0.4, "disgust"),        # 厌恶
    (-1.0, -0.6,  0.7,  1.0,  0.4,  0.7, "anger"),          # 愤怒
    (-1.0, -0.6,  0.7,  1.0,  0.0,  0.4, "fear"),           # 恐惧
    (-1.0, -0.6,  0.7,  1.0,  0.0,  0.2, "panic"),          # 恐慌
    (-1.0, -0.6,  0.3,  0.7,  0.0,  0.3, "anxiety"),        # 焦虑
    (-1.0, -0.6,  0.0,  0.3,  0.0,  0.2, "despair"),        # 绝望
]


def _valence_to_label(v: float) -> str:
    v_int = int(v * 100)
    for rng, label in _DISCRETE_LABELS.items():
        if v_int in rng:
            return label
    return "neutral"


def _vad_to_fine_label(v: float, a: float, d: float) -> str:
    """P32-7: 基于 VAD 三维联合判定细粒度情绪标签

    参数:
        v: valence（效价，-1 到 1）
        a: arousal（唤醒度，0 到 1）
        d: dominance（控制感，0 到 1）

    返回:
        20 种细粒度情绪标签之一
    """
    for v_min, v_max, a_min, a_max, d_min, d_max, label in _FINE_GRAINED_LABELS:
        if (v_min <= v <= v_max and
            a_min <= a <= a_max and
            d_min <= d <= d_max):
            return label
    # 兜底：基于 valence 返回粗粒度标签
    return _valence_to_label(v)


class AmygdalaEmotionModule(AmygdalaTrainableMixin, nn.Module, BaseEmotionEvaluator):
    """杏仁核情感模块 — 快速情感评估 + TD-λ 学习

    继承自 BaseEmotionEvaluator，实现三个抽象方法。
    所有情感评估逻辑在基类的 evaluate()/modulate() 框架中运行。

    参数:
        emotion_dim: 情感嵌入维度（默认 64）
        fast_path_enabled: 是否启用快速通路（默认 True）
        td_alpha: TD-λ 学习率
        td_gamma: TD-λ 折扣因子
        use_context: 是否在慢速通路使用上下文（默认 False）
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'emotion_encoder',
                'type': 'Linear',
                'args': {'in_features': '${emotion_dim}', 'out_features': 32}
            },
            {
                'name': 'hidden_layer',
                'type': 'Linear',
                'args': {'in_features': 32, 'out_features': 16}
            },
            {
                'name': 'vad_head',
                'type': 'Linear',
                'args': {'in_features': 16, 'out_features': 3}
            },
        ]

    def __init__(self, name: str = "AmygdalaEmotionModule",
                 emotion_dim: int = 64,
                 fast_path_enabled: bool = True,
                 td_alpha: float = 0.1,
                 td_gamma: float = 0.9,
                 use_context: bool = False,
                 layer_config: Optional[List[Dict[str, Any]]] = None,
                 **kwargs):
        nn.Module.__init__(self)
        config = {
            "emotion_dim": emotion_dim,
            "fast_path_enabled": fast_path_enabled,
            "td_alpha": td_alpha,
            "td_gamma": td_gamma,
        }
        BaseEmotionEvaluator.__init__(self, name=name, config=config)
        # [P177] 脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）
        self._state_embedding = None

        self._use_context = use_context

        # === 可微情绪编码网络（替代numpy慢速通路）===
        self._slow_path = nn.Sequential(
            nn.Linear(emotion_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 3),  # VAD: valence, arousal, dominance
        )
        # 快速通路：可微余弦相似度锚点匹配
        anchor_dim = min(emotion_dim, 32)
        self._anchor_embeddings = nn.Embedding(len(_VAD_ANCHORS), anchor_dim)
        self._anchor_vad = nn.Parameter(
            torch.tensor(list(_VAD_ANCHORS.values()), dtype=torch.float32),
            requires_grad=True
        )
        self._anchor_names = list(_VAD_ANCHORS.keys())
        # 输入投影到锚点空间
        self._input_proj = nn.Linear(emotion_dim, anchor_dim)
        # 快慢通路融合门控
        self._fusion_gate = nn.Sequential(
            nn.Linear(emotion_dim + 3, 1),
            nn.Sigmoid(),
        )

        # 情感锚点向量（用于快速查表）
        self._anchor_vectors: Dict[str, np.ndarray] = {}
        self._init_anchors()

        # 上下文缓冲（慢速通路使用）
        self._context_buffer: list = []

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        context = {
            'emotion_dim': emotion_dim,
        }
        ModuleBuilder.build_layers(self, layer_config, context=context)

        # [P254] 训练组件初始化（VAD 回归头）
        self._init_amygdala_trainable()

        # [P569] 神经调制接入（情绪调制 _slow_path[0]）
        # enabled=false 时零回归（补丁内部检查配置）
        extend_amygdala_with_neuro_modulator(self)

        logger.info("杏仁核模块初始化: dim=%d fast=%s", emotion_dim, fast_path_enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """可微前向传播：快慢通路融合 VAD 预测

        快速通路：余弦相似度锚点匹配 → 加权VAD
        慢速通路：MLP回归VAD
        融合：门控加权两路输出

        整个过程在计算图中，梯度可回传。

        [P587] 统一计算图喂入的可能是非浮点（int64 token ids）且末维 != emotion_dim
        （如 (1, seq_len) token id 张量）。组件内部安全适配：先转浮点，再把末维
        对齐到 emotion_dim（短则补零、长则截断），保证 vector_norm/Linear 不炸，
        输出 VAD 形状契约不变。
        """
        # [P587] 非浮点输入（token ids）→ 转浮点，否则 linalg.vector_norm 报错
        if not torch.is_floating_point(x):
            x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # [P587] 末维对齐 emotion_dim（统一图可能喂入任意末维的感官/令牌张量）
        emo_dim = int(getattr(self, "_emotion_dim", 64))
        if x.size(-1) != emo_dim:
            last = x.size(-1)
            if last < emo_dim:
                pad = emo_dim - last
                x = torch.nn.functional.pad(x, (0, pad))
            else:
                x = x[..., :emo_dim]
        batch_size = x.size(0)

        # 归一化输入
        x_norm = x / (x.norm(dim=-1, keepdim=True) + 1e-8)

        # 快速通路：余弦相似度锚点匹配
        input_proj = self._input_proj(x_norm)  # (B, anchor_dim)
        anchor_embs = self._anchor_embeddings.weight  # (N_anchors, anchor_dim)
        similarities = torch.matmul(input_proj, anchor_embs.T)  # (B, N_anchors)
        attn_weights = torch.softmax(similarities, dim=-1)  # (B, N_anchors)
        fast_vad = torch.matmul(attn_weights, self._anchor_vad)  # (B, 3)
        fast_vad = torch.tanh(fast_vad)  # 限制到 [-1, 1]

        # 慢速通路：MLP 回归
        slow_vad = torch.tanh(self._slow_path(x_norm.squeeze(0) if batch_size == 1 else x_norm.view(batch_size, -1)))  # (B, 3)

        # 门控融合
        gate_input = torch.cat([x_norm.view(batch_size, -1), fast_vad], dim=-1)
        gate = self._fusion_gate(gate_input)  # (B, 1)
        fused_vad = gate * fast_vad + (1.0 - gate) * slow_vad  # (B, 3)

        return fused_vad.squeeze(0) if batch_size == 1 else fused_vad

    def train_step_legacy(self,
                   x: torch.Tensor,
                   target: Optional[torch.Tensor] = None,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_step_legacy() 是训练孤岛旧方法，已收口为无 randn/无 backward 的废弃 shim；训练请走 emotion_reconstruction 或 train_step_unified 统一接口", DeprecationWarning, stacklevel=2)
        """[P1052-批3] 废弃 shim：确定性前向，禁止 randn/backward。"""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        batch_size = x.size(0)

        if target is None:
            # [P1052-批3] 确定性目标：由输入统计派生（无 randn）
            target = torch.stack([
                torch.tanh(x.mean(dim=-1)),
                torch.sigmoid(x.std(dim=-1)),
                torch.tanh(x.max(dim=-1).values - x.min(dim=-1).values),
            ], dim=-1)

        if target.dim() == 1:
            target = target.unsqueeze(0)

        predicted_vad = self.forward(x)
        if predicted_vad.dim() == 1:
            predicted_vad = predicted_vad.unsqueeze(0)

        vad_loss = nn.functional.mse_loss(predicted_vad, target)

        x_norm = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
        input_proj = self._input_proj(x_norm)
        similarities = torch.matmul(input_proj, self._anchor_embeddings.weight.T)
        attn_weights = torch.softmax(similarities, dim=-1)
        fast_vad = torch.tanh(torch.matmul(attn_weights, self._anchor_vad))
        slow_vad = torch.tanh(self._slow_path(x_norm.view(x_norm.size(0), -1)))
        consistency_loss = nn.functional.mse_loss(fast_vad, slow_vad.detach())

        total_loss = vad_loss + 0.1 * consistency_loss

        # [P1052-批3] 废弃 shim：禁止内部 optimizer/backward，仅确定性前向记录
        # （真实反传由统一引擎经 train_step_unified / emotion_reconstruction 完成）

        # 生成标签
        vad = predicted_vad.detach()[0]  # 取第一个样本，兼容batch_size>1
        label = _vad_to_fine_label(
            float(torch.clamp(vad[0], -1, 1)),
            float(torch.clamp((vad[1] + 1) / 2, 0, 1)),
            float(torch.clamp((vad[2] + 1) / 2, 0, 1))
        )

        return {
            'loss': float(total_loss.mean().item()),
            'predicted_vad': predicted_vad.detach()[0],
            'label': label,
        }

    def _init_anchors(self):
        """将 VAD 锚点初始化为嵌入向量"""
        for label, (v, a, d) in _VAD_ANCHORS.items():
            seed = hash(label) % (2**31)
            rng = np.random.RandomState(seed)
            vec = rng.randn(self._emotion_dim).astype(np.float32) * 0.1
            vec[0] = v   # 第一维 = valence
            vec[1] = a   # 第二维 = arousal
            vec[2] = d   # 第三维 = dominance
            self._anchor_vectors[label] = vec / (np.linalg.norm(vec) + 1e-8)

    # ═══════════════════════════════════════════
    # 抽象方法实现
    # ═══════════════════════════════════════════

    def _evaluate_fast(self, sensory_input: np.ndarray) -> EmotionVector:
        """快速通路：最近邻 VAD 锚点匹配

        模拟杏仁核~250ms 的快速评估：
        对任意输入向量，通过余弦相似度找到最近的情感锚点，
        直接返回该锚点的 VAD 值。
        """
        input_vec = self._normalize_input(sensory_input)
        best_label = "neutral"
        best_sim = -1.0

        for label, anchor in self._anchor_vectors.items():
            sim = float(np.dot(input_vec, anchor))
            if sim > best_sim:
                best_sim = sim
                best_label = label

        v, a, d = _VAD_ANCHORS.get(best_label, (0.0, 0.3, 0.5))
        # 相似度越高 → 置信度越高
        confidence = max(0.3, min(1.0, (best_sim + 1.0) / 2.0))

        # P32-7: 用细粒度标签替换粗粒度标签
        fine_label = _vad_to_fine_label(v * confidence, max(0.0, a * confidence),
                                         0.5 + (d - 0.5) * confidence)

        return EmotionVector(
            valence=v * confidence,
            arousal=max(0.0, a * confidence),
            dominance=0.5 + (d - 0.5) * confidence,
            confidence=confidence,
            label=fine_label,  # P32-7: 使用 20 种细粒度标签
        )

    def _evaluate_slow(self, sensory_input: np.ndarray) -> EmotionVector:
        """慢速通路：使用可微 MLP 网络计算 VAD

        模拟杏仁核经皮层分析的 ~500ms 评估。
        通过 _slow_path 网络计算，结果参与计算图。
        """
        input_vec = self._normalize_input(sensory_input)
        with torch.no_grad():
            x = torch.from_numpy(input_vec).float()
            vad = self._slow_path(x)
            vad = torch.tanh(vad).numpy()

        v = float(np.clip(vad[0], -1.0, 1.0))
        a = float(np.clip((vad[1] + 1.0) / 2.0, 0.0, 1.0))
        d = float(np.clip((vad[2] + 1.0) / 2.0, 0.0, 1.0))

        label = _vad_to_fine_label(v, a, d)

        return EmotionVector(
            valence=v, arousal=a, dominance=d,
            confidence=0.8,
            label=label,
            raw_vector=vad.astype(np.float32),
        )

    def _learn_from_outcome(self, predicted: EmotionVector,
                            actual_valence: float,
                            actual_arousal: float = 0.0):
        """TD-λ 情感条件反射（使用可微 _slow_path 网络）

        学习规则：δ = 实际效价 - 预测效价
        通过 train_step 的梯度回传更新网络权重。
        """
        delta_v = actual_valence - predicted.valence
        # 更新情感记忆基线
        self._memory.baseline_valence *= (1.0 - self._td_alpha * 0.1)
        self._memory.baseline_valence += self._td_alpha * 0.1 * actual_valence
        logger.debug("TD学习: delta=%.3f actual=%.3f", delta_v, actual_valence)

    # ═══════════════════════════════════════════
    # 内部辅助方法
    # ═══════════════════════════════════════════

    def _normalize_input(self, sensory_input: np.ndarray) -> np.ndarray:
        """将任意维度输入规整到 emotion_dim"""
        x = np.asarray(sensory_input, dtype=np.float32).flatten()

        if len(x) > self._emotion_dim:
            x = x[:self._emotion_dim]
        elif len(x) < self._emotion_dim:
            padded = np.zeros(self._emotion_dim, dtype=np.float32)
            padded[:len(x)] = x
            x = padded

        norm = np.linalg.norm(x)
        if norm > 1e-8:
            x = x / norm
        return x

    def _initialize(self):
        self._init_anchors()
        logger.debug("杏仁核锚点初始化: %d anchors", len(self._anchor_vectors))

    def encode_emotion(self, sensory_input: np.ndarray) -> np.ndarray:
        """直接返回情感嵌入向量（用于矩阵编码器注册）"""
        emotion = self.evaluate(sensory_input)
        vec = np.zeros(self._emotion_dim, dtype=np.float32)
        vec[0] = emotion.valence
        vec[1] = emotion.arousal
        vec[2] = emotion.dominance
        vec[3] = emotion.confidence
        return vec

    # ==================================================================
    # P145 TrainableComponent 接口 (P147阶段2.3)
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "amygdala_emotion"

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        if not hasattr(self, '_train_config'):
            self._train_config = ComponentTrainConfig(
                name="amygdala_emotion",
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
        """是否可训练"""
        cfg = self.get_train_config()
        return cfg.enabled and not cfg.freeze

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """[P254] 统一图契约训练步（转发 Mixin train_step_unified；
        旧实现/键不匹配被 L8 跳过，已对齐为 TrainStepResult）"""
        return self.train_step_unified(batch, global_step)
def register_emotion_module(emotion_dim: int = 64) -> AmygdalaEmotionModule:
    """创建并注册杏仁核情感模块到全脑训练引擎"""
    from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

    component = AmygdalaEmotionModule(emotion_dim=emotion_dim)
    registry = ComponentRegistry.get_instance()
    try:
        registry.register(component)
        logger.info("杏仁核情感模块已注册: emotion_dim=%d", emotion_dim)
    except ValueError as e:
        logger.warning("register_emotion_module 执行失败: %s", e)
        logger.debug("杏仁核情感模块已注册，跳过")
    return component


_AMYGDALA_SINGLETON: Optional["AmygdalaEmotionModule"] = None


def get_amygdala_instance(emotion_dim: int = 64) -> "AmygdalaEmotionModule":
    """[P735] amygdala 可靠实例获取——lazy 单例（P734 情感维度接通）。

    优先复用 ComponentRegistry 已注册实例（训练装配的 amygdala——P731/P732 实证同实例）；
    无注册实例时 lazy 创建全默认单例（emotion_dim=64，forward 的 P587 末维适配接受任意特征）。
    """
    global _AMYGDALA_SINGLETON
    if _AMYGDALA_SINGLETON is not None:
        return _AMYGDALA_SINGLETON
    # 优先已注册实例（训练装配链路）
    try:
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry
        _reg = ComponentRegistry.get_instance()
        if hasattr(_reg, "list_components"):
            for _c in _reg.list_components():
                if isinstance(_c, AmygdalaEmotionModule):
                    _AMYGDALA_SINGLETON = _c
                    logger.info("amygdala 单例复用已注册实例（训练装配）")
                    return _c
    except Exception as _e:
        logger.debug("ComponentRegistry 查找 amygdala 失败: %s", str(_e)[:80])
    # lazy 创建（全默认参数——可推理）
    _AMYGDALA_SINGLETON = AmygdalaEmotionModule(emotion_dim=emotion_dim)
    logger.info("amygdala 单例 lazy 创建（emotion_dim=%d）", emotion_dim)
    return _AMYGDALA_SINGLETON

    def get_state(self, batch_size: int = 2) -> "torch.Tensor":
        """[P177] 返回脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）"""
        import torch
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            device = next(self.parameters()).device if any(True for _ in self.parameters()) else "cpu"
            self._state_embedding = torch.nn.Parameter(
                torch.randn(1, 256, device=device) * 0.02
            )
        return self._state_embedding.expand(batch_size, -1)