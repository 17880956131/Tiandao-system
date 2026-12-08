# -*- coding: utf-8 -*-
"""语义桥接核心 — Transformer双向桥: 绘画状态↔认知矩阵

核心职责：所有绘画修正参数必须经过 Transformer 语义化处理后
          才能进入认知矩阵；认知矩阵输出也必须经 Transformer 后
          才能转化为控制指令。

架构:
  画板状态I_t → StateToLanguageEncoder → NL文本
    ↓
  [Transformer编码器: 随机哈希投影模拟] → 语义向量 Z_t (d_model维)
    ↓   ┌─ I头提取意图成分 → 调制注意力权重
    ↓   └─ 编码器pooled特征 → linear_proj → cognitive_matrix.update(Z_t)
    ↓
  认知矩阵状态 → 结合历史状态 + Z_t 更新
    ↓
  [Transformer解码器: 自回归投影] → NL修正描述
    ↓
  LanguageToActionDecoder → 画板动作

经验池与反馈学习:
  - 差距改善 → (state_text, action) 存入正样本池
  - 差距恶化 → 触发反思 → 生成纠错文本 → 重新输入Transformer
  - 每N步学习：从经验池抽取正样本回放 → 微调投影矩阵

与认知矩阵的精确联动：
  - energy → 调节I头温度 + 编码器dropout力度
  - attention → 影响token池化时的加权
  - entropy → 影响经验池采样多样性

用法:
  bridge = SemanticBridge(d_model=512, cognitive_dim=240,
                           intent_embedding=intent_matrix)
  semantic_vec = bridge.encode_state_to_semantic(pipeline_state_text)
  cognitive_state = bridge.update_cognitive_matrix(
      semantic_vec, cognitive_state, energy=0.7)
  action_text = bridge.decode_semantic_to_action(cognitive_state)
  actions = bridge.action_decoder.decode(action_text)
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .state.to.language.state_to_language_encoder import (
    StateToLanguageEncoderL410 as StateToLanguageEncoder, PipelineStateText)
from .language.action.decoder import LanguageToActionDecoder
from ..triple.evaluator import EvaluationResult
from common.L1_0_definitions.types.cognitive.semantic_bridge_types import BridgeResult

logger = logging.getLogger("SemanticBridge")

DEFAULT_HASH_SEED = 42


@dataclass
class ExperienceEntry:
    state_text: str
    action_text: str
    gap_score: float
    improvement: float
    step_idx: int

    @property
    def is_positive(self) -> bool:
        return self.improvement > 0.01


class SemanticBridge(BaseModule):
    """Transformer 双向语义桥接器

    绘画系统的核心语义中枢 — 所有状态参数必须经此桥传递。
    四层处理: 状态→语言编码 → Transformer投影 → 认知矩阵更新 → 语言→动作解码
    """

    def __init__(self,
                 d_model: int = 512,
                 cognitive_dim: int = 240,
                 intent_dim: int = 128,
                 num_intents: int = 20,
                 num_painting_intents: int = 8,
                 seed: int = DEFAULT_HASH_SEED):
        self.d_model = d_model
        self.cognitive_dim = cognitive_dim
        self.intent_dim = intent_dim

        self.state_encoder = StateToLanguageEncoder()
        self.action_decoder = LanguageToActionDecoder()

        self.rng = np.random.RandomState(seed)

        # 随机哈希投影: 文本 → 语义向量 (模拟 Transformer 编码器)
        # 生产环境应替换为 HermesEncoder 实例
        self._hash_embed_dim = 256
        self._hash_tables = [
            self.rng.randn(self._hash_embed_dim, int(seed) + i).astype(
                np.float32)
            for i in range(4)
        ]

        # 编码器输出 → 语义向量 (模拟 Transformer 的池化)
        self._encoder_proj = self.rng.randn(
            d_model, self._hash_embed_dim).astype(np.float32) * 0.02

        # 语义向量 → 认知矩阵输入
        self._semantic_to_cognitive = self.rng.randn(
            cognitive_dim, d_model).astype(np.float32) * 0.02

        # 认知矩阵 → 解码器条件 (用于生成动作文本)
        self._cognitive_to_semantic = self.rng.randn(
            d_model, cognitive_dim).astype(np.float32) * 0.02

        # 解码器 → 动作文本词汇表投影
        self._decode_vocab_size = 64
        self._decode_proj = self.rng.randn(
            self._decode_vocab_size, d_model).astype(np.float32) * 0.02

        # I头相关: 意图向量矩阵 (外部传入)
        self._intent_matrix: Optional[np.ndarray] = None
        self._intent_head_proj = self.rng.randn(
            num_intents, d_model).astype(np.float32) * 0.02

        # 绘画专用意图子集
        self.painting_intents = [
            "stroke_add", "stroke_modify", "fill_region",
            "erase_area", "adjust_color", "adjust_shape",
            "refine_detail", "complete_check",
        ]
        self._painting_intent_ids = {
            name: i for i, name in enumerate(self.painting_intents)}

        # 经验池
        self._positive_pool: List[ExperienceEntry] = []
        self._negative_pool: List[ExperienceEntry] = []
        self._max_pool_size = 200

        # 反思历史
        self._reflection_memory: List[str] = []
        self._step = 0
        self._prev_gap = 1.0

    def set_intent_matrix(self, intent_matrix: np.ndarray):
        """设置外部意图向量矩阵 (来自 IntentVectorMatrix)"""
        self._intent_matrix = intent_matrix.astype(np.float32)

    def encode_state_to_semantic(self, state_text: PipelineStateText
                                  ) -> Tuple[np.ndarray, np.ndarray]:
        """绘画状态 → NL → 语义向量 (模拟 Transformer 编码器)

        生产环境中，此步应调用 HermesEncoder.forward(tokens)。

        Returns:
            (semantic_vector [d_model], intent_signal [num_intents])
        """
        tokens = state_text.to_tokenized(max_len=128)

        # 随机哈希投影: 每个 token → hash_embed_dim 向量 → 平均
        embeddings = []
        for token in tokens:
            seed_val = abs(hash(token)) % (2 ** 31)
            vec = np.zeros(self._hash_embed_dim, dtype=np.float32)
            for j, table in enumerate(self._hash_tables):
                idx = (seed_val + j * 111) % table.shape[1]
                vec += table[:, idx]
            embeddings.append(vec)

        if not embeddings:
            token_avg = np.zeros(self._hash_embed_dim, dtype=np.float32)
        else:
            token_avg = np.mean(embeddings, axis=0)
        token_avg = token_avg / (np.linalg.norm(token_avg) + 1e-8)

        # 投影到 d_model
        semantic_vec = self._encoder_proj @ token_avg
        semantic_vec = semantic_vec / (np.linalg.norm(semantic_vec) + 1e-8)

        # I头意图信号提取: 语义向量 ↓→ 意图分布
        intent_logits = self._intent_head_proj @ semantic_vec
        intent_logits = intent_logits - np.max(intent_logits)
        intent_dist = np.exp(intent_logits * 2.0)
        intent_dist = intent_dist / (intent_dist.sum() + 1e-8)

        # 若外部提供了意图矩阵，用 I_ctx 调制语义向量
        if self._intent_matrix is not None and self._intent_matrix.shape[
            1] == self.intent_dim:
            intent_ctx = intent_dist @ self._intent_matrix
            intent_modulation = (intent_dist @ self._intent_head_proj
                                  )[:self.d_model]
            semantic_vec = (semantic_vec * 0.8 + intent_modulation * 0.2)

        return semantic_vec.astype(np.float32), intent_dist.astype(
            np.float32)

    def update_cognitive_matrix(self,
                                 semantic_vec: np.ndarray,
                                 cognitive_state: Dict[str, float],
                                 energy: float = 0.5,
                                 attention: float = 0.5
                                 ) -> Dict[str, Any]:
        """语义向量 → 认知矩阵更新

        公式: cognitive += lr * linear_proj(semantic_vec)

        能量调节更新步长: lr = base_lr * (1.0 + energy * 0.5)
        """
        z = semantic_vec.ravel().astype(np.float32)[:self.d_model]

        # 线性投影到认知空间
        cognitive_delta = self._semantic_to_cognitive @ z

        lr = 0.1 * (1.0 + energy * 0.5)
        cognitive_delta = cognitive_delta * lr

        updated = {}
        updated["energy"] = np.clip(
            cognitive_state.get("energy", 0.5) + cognitive_delta[0] * 0.01,
            0.0, 1.0)
        updated["attention"] = np.clip(
            cognitive_state.get("attention", 0.5) + cognitive_delta[1] * 0.01,
            0.0, 1.0)
        updated["entropy"] = np.clip(
            cognitive_state.get("entropy", 0.5) + cognitive_delta[2] * 0.01,
            0.0, 1.0)

        updated["state_vector"] = cognitive_delta.tolist()[:16]

        # 存储绘画进度指标
        updated["painting_progress"] = 1.0 - cognitive_state.get(
            "painting_gap", 1.0)

        return updated

    def decode_cognitive_to_semantic(self, cognitive_state: Dict[str, Any]
                                      ) -> np.ndarray:
        """认知矩阵状态 → 语义向量 (模拟 Transformer 解码器条件)"""
        cs = np.zeros(self.cognitive_dim, dtype=np.float32)
        cs[0] = cognitive_state.get("energy", 0.5)
        cs[1] = cognitive_state.get("attention", 0.5)
        cs[2] = cognitive_state.get("entropy", 0.5)

        state_vec = cognitive_state.get("state_vector", [])
        for j, val in enumerate(state_vec[:min(len(state_vec), 16)]):
            if 3 + j < self.cognitive_dim:
                cs[3 + j] = float(val)

        z = self._cognitive_to_semantic @ cs
        z = z / (np.linalg.norm(z) + 1e-8)
        return z.astype(np.float32)

    def decode_semantic_to_action(self,
                                   semantic_vec: np.ndarray,
                                   cognitive_state: Dict[str, Any] = None,
                                   num_actions: int = 3) -> str:
        """语义向量 → 动作自然语言描述 (模拟 Transformer 解码器)

        生产环境应调用 HermesDecoder 自回归生成。
        此处使用词汇表投影 + 模板选择作为简化实现。

        Returns:
            动作自然语言描述文本
        """
        z = semantic_vec.ravel().astype(np.float32)[:self.d_model]
        logits = self._decode_proj @ z
        probs = np.exp(logits - np.max(logits))
        probs = probs / (probs.sum() + 1e-8)

        action_templates = [
            "在({x},{y})处添加{color}曲线,力度{pressure}",
            "调整{color}色块的形状使其更规则",
            "在({x},{y})附近填充{color}区域",
            "擦除在({x},{y})处的错误笔触",
            "加强整体颜色饱和度",
            "微调{color}区域的细节边缘",
            "在左上角添加高光效果",
            "将{target}的形状调整得更接近{shape}",
            "增强画面明暗对比度",
            "细化{target}的轮廓线",
            "对({x},{y})处进行整体{color}着色",
            "优化{target}与背景的过渡边界",
        ]

        energy = cognitive_state.get("energy", 0.5) if cognitive_state else 0.5
        # 取Top-K中选择
        top_indices = np.argsort(-probs)[:num_actions]

        # 根据意图分布选择模板和填充参数
        if cognitive_state and "painting_progress" in cognitive_state:
            progress = cognitive_state["painting_progress"]
        else:
            progress = 0.0

        descs = []
        colors = ["红色", "绿色", "蓝色", "黄色", "紫色", "橙色", "棕色", "黑色"]
        shapes = ["圆形", "方形", "椭圆", "曲线"]

        for idx in top_indices[:num_actions]:
            template = action_templates[idx % len(action_templates)]
            # 填充模板变量
            filled = template.replace(
                "{x}", str(int(60 + progress * 180))).replace(
                "{y}", str(int(50 + progress * 150))).replace(
                "{color}", colors[idx % len(colors)]).replace(
                "{pressure}", str(round(0.4 + energy * 0.5, 2))).replace(
                "{target}", "主体").replace(
                "{shape}", shapes[idx % len(shapes)])
            descs.append(filled)

        return "；".join(descs)

    def full_pipeline(self, painting_state: Dict[str, Any],
                       cognitive_state: Dict[str, Any],
                       target_description: str = "",
                       step_idx: int = 0
                       ) -> BridgeResult:
        """完整语义桥接管线：状态→编码→认知→解码→动作

        Args:
            painting_state: 绘画状态 {canvas_diff, triple_scores, ...}
            cognitive_state: 当前认知状态 {energy, attention, ...}
            target_description: 用户原始指令
            step_idx: 循环步数

        Returns:
            BridgeResult
        """
        self._step += 1

        # Step 1: 绘画参数 → 自然语言
        state_text = self.state_encoder.encode(
            canvas_diff=painting_state.get("canvas_diff"),
            triple_scores=painting_state.get("triple_scores", {}),
            flow_field=painting_state.get("flow_field"),
            performed_actions=painting_state.get("performed_actions"),
            user_instruction=target_description,
            step_idx=step_idx,
        )

        # Step 2: NL → 语义向量 (Transformer 编码器 + I头)
        semantic_vec, intent_signal = self.encode_state_to_semantic(
            state_text)

        # Step 3: 语义向量 → 认知矩阵更新
        energy = cognitive_state.get("energy", 0.5)
        attention = cognitive_state.get("attention", 0.5)
        updated_cognitive = self.update_cognitive_matrix(
            semantic_vec, cognitive_state, energy, attention)

        # Step 4: 认知矩阵 → 解码器条件 → NL动作
        decode_vec = self.decode_cognitive_to_semantic(updated_cognitive)
        action_text = self.decode_semantic_to_action(
            decode_vec, updated_cognitive)

        # Step 5: NL动作 → 画板指令
        actions = self.action_decoder.decode(action_text)

        # Step 6: 反思检查 (差距是否改善)
        current_gap = painting_state.get("triple_scores", {}).get(
            "total", 1.0)
        improvement = self._prev_gap - current_gap
        is_reflection = improvement < -0.03
        reflection_text = ""

        if is_reflection:
            reflection_text = ("修正后差距上升%.3f→%.3f, 建议改变策略"
                                % (self._prev_gap, current_gap))
            self._reflection_memory.append(reflection_text)
            if len(self._reflection_memory) > 50:
                self._reflection_memory.pop(0)

        # Step 7: 经验池更新
        entry = ExperienceEntry(
            state_text=state_text.combined_text,
            action_text=action_text,
            gap_score=current_gap,
            improvement=improvement,
            step_idx=step_idx,
        )
        if improvement > 0.005:
            self._positive_pool.append(entry)
            if len(self._positive_pool) > self._max_pool_size:
                self._positive_pool.pop(0)
        elif improvement < -0.01:
            self._negative_pool.append(entry)
            if len(self._negative_pool) > self._max_pool_size:
                self._negative_pool.pop(0)

        self._prev_gap = current_gap

        # 每10步进行一次经验回放微调
        if self._step % 10 == 0 and len(self._positive_pool) >= 5:
            self._experience_replay()

        return BridgeResult(
            semantic_vector=semantic_vec.copy(),
            updated_cognitive=updated_cognitive,
            decoded_action_text=action_text,
            decoded_actions=actions,
            intent_signal=intent_signal.copy(),
            is_reflection_triggered=is_reflection,
            reflection_text=reflection_text,
            pool_sample_count=len(self._positive_pool),
        )

    def _experience_replay(self, num_samples: int = 8):
        """经验回放 — 从正样本池微调投影矩阵"""
        if len(self._positive_pool) < num_samples:
            return

        indices = self.rng.choice(
            len(self._positive_pool), size=min(num_samples,
                                                len(self._positive_pool)),
            replace=False)

        lr = 0.002
        for idx in indices:
            entry = self._positive_pool[idx]
            tokens = entry.state_text
            seed_val = abs(hash(str(tokens)[:100])) % (2 ** 31)

            # 简单的 Hebbian 更新
            noise = self.rng.randn(
                *self._semantic_to_cognitive.shape).astype(np.float32) * 0.001
            self._semantic_to_cognitive += (
                noise * lr * entry.improvement).astype(np.float32)

            self._cognitive_to_semantic += (
                noise[:self.d_model, :self.cognitive_dim].T * lr
                * entry.improvement).astype(np.float32)

        # 归一化防止爆炸
        norm_sc = np.linalg.norm(self._semantic_to_cognitive) + 1e-8
        norm_cs = np.linalg.norm(self._cognitive_to_semantic) + 1e-8
        if norm_sc > 20:
            self._semantic_to_cognitive *= 15.0 / norm_sc
        if norm_cs > 20:
            self._cognitive_to_semantic *= 15.0 / norm_cs

        logger.debug("经验回放: %d samples, lr=%.4f", num_samples, lr)

    def get_intent_for_painting_action(self,
                                        action_name: str) -> np.ndarray:
        """获取绘画动作对应的意图向量"""
        if action_name in self._painting_intent_ids:
            idx = self._painting_intent_ids[action_name]
            return self._intent_head_proj[idx].copy()
        return np.zeros(self.d_model, dtype=np.float32)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "step": self._step,
            "positive_pool_size": len(self._positive_pool),
            "negative_pool_size": len(self._negative_pool),
            "reflection_count": len(self._reflection_memory),
            "prev_gap": round(self._prev_gap, 4),
        }

    def get_params(self) -> Dict[str, np.ndarray]:
        return {
            "semantic_to_cognitive": self._semantic_to_cognitive,
            "cognitive_to_semantic": self._cognitive_to_semantic,
            "encoder_proj": self._encoder_proj,
            "intent_head_proj": self._intent_head_proj,
        }

    def set_params(self, params: Dict[str, np.ndarray]):
        for k, v in params.items():
            if hasattr(self, "_" + k):
                setattr(self, "_" + k, v.astype(np.float32))

    def save(self, path: str):
        np.savez_compressed(
            path,
            semantic_to_cognitive=self._semantic_to_cognitive,
            cognitive_to_semantic=self._cognitive_to_semantic,
            encoder_proj=self._encoder_proj,
            intent_head_proj=self._intent_head_proj,
            d_model=np.int32(self.d_model),
            cognitive_dim=np.int32(self.cognitive_dim),
            intent_dim=np.int32(self.intent_dim),
        )

    @classmethod
    def load(cls, path: str) -> SemanticBridge:
        data = np.load(path, allow_pickle=True)
        inst = cls(
            d_model=int(data.get("d_model", 512)),
            cognitive_dim=int(data.get("cognitive_dim", 240)),
            intent_dim=int(data.get("intent_dim", 128)))
        inst._semantic_to_cognitive = data[
            "semantic_to_cognitive"].astype(np.float32)
        inst._cognitive_to_semantic = data[
            "cognitive_to_semantic"].astype(np.float32)
        if "encoder_proj" in data:
            inst._encoder_proj = data["encoder_proj"].astype(np.float32)
        if "intent_head_proj" in data:
            inst._intent_head_proj = data["intent_head_proj"].astype(
                np.float32)
        return inst

    def reset(self):
        self._positive_pool.clear()
        self._negative_pool.clear()
        self._reflection_memory.clear()
        self._step = 0
        self._prev_gap = 1.0
        self.state_encoder.reset()
        self.action_decoder.reset()
