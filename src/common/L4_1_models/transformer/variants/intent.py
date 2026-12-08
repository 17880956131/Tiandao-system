# -*- coding: utf-8 -*-
"""意图向量矩阵与意图分类头 — 意图 Transformer（Intent Transformer）I 头扩展

[P435] 正名：曾用名"四头Transformer"。"四头"指 Q/K/V/I 四个角色头
（三个标准注意力角色 + 一个意图通道），不是注意力头数，应称"意图 Transformer"。

在已有意图 Transformer (Q,K,V,I) 基础上引入显式意图向量矩阵:
  - IntentVectorMatrix: 可学习的意图嵌入库 [N_intent × d_model]
  - IntentClassificationHead: 从隐藏状态预测意图分布
  - I_ctx 动态组合: intent_dist @ intent_matrix → 注入注意力层

核心公式:
  I_ctx = softmax(classifier(hidden)) · IntentMatrix  [batch, d_model]
  attn_scores = (Q·K) / √d_k + β · (I·I) + I_ctx_bias

与现有意图 Transformer 注意力（曾用名 FourHeadAttention）的关系:
  - 现有I头: 逐token的意图倾向 (从x投影得到)
  - 新增意图矩阵: 全局意图类别嵌入 + 类别级分类反馈
  - 两者互补: I头提供细粒度token意图, 意图矩阵提供语义级类别锚定

用法:
  from common.L4_1_models.transformer.variants.intent import (
      IntentVectorMatrix, IntentClassificationHead, IntentAwareWrapper
  )

  intent_mat = IntentVectorMatrix(num_intents=16, intent_dim=128)
  intent_head = IntentClassificationHead(hidden_dim=512, num_intents=16)
  I_ctx = intent_mat.compose_context(intent_dist)  # → [batch, 128]
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.modeling.transformer.intent_variant_types import IntentResult

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("IntentEmbedding")

DEFAULT_INTENT_CATEGORIES = [
    "query_weather", "query_time", "query_fact", "query_status",
    "device_control", "set_alarm", "create_reminder", "play_media",
    "send_message", "make_call", "navigate", "calculate",
    "translate", "summarize", "search_info", "greeting",
    "confirmation", "negation", "request_info", "unknown",
]


class IntentVectorMatrix(BaseModule):
    """意图向量矩阵 — 可学习或预定义的意图嵌入库

    行: N_intent 个意图类别
    列: d_intent 维向量表示
    支持动态加权组合: I_ctx = Σ softmax_i · intent_vec_i

    训练时可微调, 推理时作为注意力偏置注入。
    """

    def __init__(self, num_intents: int = 20, intent_dim: int = 128,
                 categories: List[str] = None,
                 init_scale: float = 0.02):
        self.num_intents = num_intents
        self.intent_dim = intent_dim
        self.categories = categories or DEFAULT_INTENT_CATEGORIES[:num_intents]

        if len(self.categories) < num_intents:
            for i in range(len(self.categories), num_intents):
                self.categories.append(f"intent_{i}")

        self.matrix = np.random.randn(num_intents, intent_dim).astype(
            np.float32) * init_scale

        self._name_to_id = {name: i for i, name in enumerate(self.categories)}
        self._id_to_name = {i: name for i, name in enumerate(self.categories)}

    def get_vector(self, intent_id: int) -> np.ndarray:
        return self.matrix[intent_id].copy()

    def get_by_name(self, intent_name: str) -> np.ndarray:
        idx = self._name_to_id.get(intent_name, 0)
        return self.matrix[idx].copy()

    def compose_context(self, intent_distribution: np.ndarray) -> np.ndarray:
        """通过意图分布加权求和矩阵, 得到 I_ctx

        Args:
            intent_distribution: [batch, num_intents] or [num_intents]

        Returns:
            I_ctx: [batch, intent_dim] or [intent_dim]
        """
        dist = np.atleast_2d(intent_distribution).astype(np.float32)
        I_ctx = dist @ self.matrix
        if I_ctx.shape[0] == 1:
            return I_ctx[0]
        return I_ctx

    def compute_similarity(self, vector_a: np.ndarray,
                            vector_b: np.ndarray) -> float:
        norm_a = np.linalg.norm(vector_a) + 1e-8
        norm_b = np.linalg.norm(vector_b) + 1e-8
        return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))

    def nearest_intent(self, query_vector: np.ndarray,
                        top_k: int = 3) -> List[Tuple[str, float]]:
        sims = np.dot(self.matrix, query_vector) / (
            np.linalg.norm(self.matrix, axis=1) * np.linalg.norm(query_vector)
            + 1e-8)
        indices = np.argsort(-sims)[:top_k]
        return [(self.categories[int(i)], float(sims[int(i)])) for i in indices]

    def update_vector(self, intent_id: int, delta: np.ndarray,
                       lr: float = 0.01):
        self.matrix[intent_id] += lr * delta.astype(np.float32)
        norm = np.linalg.norm(self.matrix[intent_id]) + 1e-8
        self.matrix[intent_id] /= norm

    def get_params(self) -> Dict[str, np.ndarray]:
        return {"matrix": self.matrix.copy(), "categories": self.categories}

    def set_params(self, params: Dict[str, Any]):
        if "matrix" in params:
            self.matrix = params["matrix"].astype(np.float32)
            self.num_intents, self.intent_dim = self.matrix.shape
        if "categories" in params:
            self.categories = list(params["categories"])
            self._name_to_id = {n: i for i, n in enumerate(self.categories)}
            self._id_to_name = {i: n for i, n in enumerate(self.categories)}

    def save(self, path: str):
        np.savez_compressed(path, matrix=self.matrix,
                             categories=np.array(self.categories))

    @classmethod
    def load(cls, path: str) -> IntentVectorMatrix:
        data = np.load(path, allow_pickle=True)
        mat = data["matrix"]
        cats = data["categories"].tolist()
        inst = cls(num_intents=mat.shape[0], intent_dim=mat.shape[1],
                    categories=cats)
        inst.matrix = mat.astype(np.float32)
        return inst


class IntentClassificationHead(BaseModule):
    """意图分类头 — 从Transformer隐藏状态预测意图分布

    架构: hidden_states → pool(CLS) → Linear → softmax → intent_distribution

    支持两种池化: CLS token (第一个token) 或 mean pooling
    """

    def __init__(self, hidden_dim: int, num_intents: int,
                 pooling: str = "cls"):
        self.hidden_dim = hidden_dim
        self.num_intents = num_intents
        self.pooling = pooling

        scale = np.sqrt(2.0 / (hidden_dim + num_intents))
        self.W = np.random.randn(num_intents, hidden_dim).astype(
            np.float32) * scale
        self.b = np.zeros(num_intents, dtype=np.float32)

    def forward(self, hidden_states: np.ndarray,
                 temperature: float = 1.0) -> np.ndarray:
        """前向传播

        Args:
            hidden_states: [batch, seq_len, hidden_dim] or [seq_len, hidden_dim]
            temperature: softmax温度

        Returns:
            intent_distribution: [batch, num_intents]
        """
        x = np.atleast_3d(hidden_states).astype(np.float32)

        if self.pooling == "cls":
            pooled = x[:, 0, :]
        else:
            pooled = np.mean(x, axis=1)

        logits = pooled @ self.W.T + self.b
        logits = logits / max(temperature, 1e-8)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(logits)
        dist = exp_logits / (np.sum(exp_logits, axis=-1, keepdims=True) + 1e-8)

        if dist.shape[0] == 1:
            return dist[0]
        return dist

    def get_params(self) -> Dict[str, np.ndarray]:
        return {"W": self.W.copy(), "b": self.b.copy()}

    def set_params(self, params: Dict[str, np.ndarray]):
        if "W" in params:
            self.W = params["W"].astype(np.float32)
        if "b" in params:
            self.b = params["b"].astype(np.float32)

    def save(self, path: str):
        np.savez_compressed(path, W=self.W, b=self.b,
                             hidden_dim=self.hidden_dim,
                             num_intents=self.num_intents)

    @classmethod
    def load(cls, path: str) -> IntentClassificationHead:
        data = np.load(path, allow_pickle=True)
        inst = cls(
            hidden_dim=int(data["hidden_dim"]),
            num_intents=int(data["num_intents"]))
        inst.W = data["W"].astype(np.float32)
        inst.b = data["b"].astype(np.float32)
        return inst


class IntentAwareWrapper(BaseModule):
    """意图感知包装器 — 将意图矩阵与四头Transformer桥接

    三层协同:
      1. IntentVectorMatrix → 意图嵌入知识库
      2. IntentClassificationHead → 预测当前意图分布
      3. I_ctx → 注入到注意力层作为额外偏置

    与认知矩阵联动:
      - 当前意图 prediction存入 cognitive_state.intent
      - 认知能量 → 调节分类温度 (高能量=低温度=更确定)
      - 衰减因子: 连续N步意图一致 → 提升置信度

    用法:
      wrapper = IntentAwareWrapper(num_intents=20, intent_dim=128, hidden_dim=512)
      result = wrapper.process(hidden_states, energy=0.8)
      I_ctx = result.embedding  # → 用于注入FourHeadAttention
    """

    def __init__(self, num_intents: int = 20, intent_dim: int = 128,
                 hidden_dim: int = 512,
                 categories: List[str] = None,
                 momentum: float = 0.9):
        self.num_intents = num_intents
        self.intent_dim = intent_dim
        self.hidden_dim = hidden_dim
        self.momentum = momentum

        self.intent_matrix = IntentVectorMatrix(
            num_intents, intent_dim, categories)
        self.intent_head = IntentClassificationHead(hidden_dim, num_intents)

        self._prev_dist = np.zeros(num_intents, dtype=np.float32)
        self._step = 0

    def process(self, hidden_states: np.ndarray,
                energy: float = 0.5,
                reflection_bias: np.ndarray = None
                ) -> IntentResult:
        """一步意图处理: 分类 → 动态组合 → 输出I_ctx

        Args:
            hidden_states: [batch, seq_len, hidden_dim] 变换器最后一层输出
            energy: 认知能量水平 0~1
            reflection_bias: 可选的反思偏置 [batch, num_intents]

        Returns:
            IntentResult: 包含意图名称、置信度、嵌入向量
        """
        self._step += 1

        temperature = max(0.05, 0.5 - energy * 0.45)
        dist = self.intent_head.forward(hidden_states, temperature)

        if reflection_bias is not None:
            dist = dist + reflection_bias.astype(np.float32) * 0.1
            dist = dist / (np.sum(dist) + 1e-8)

        dist = self.momentum * self._prev_dist + (1 - self.momentum) * dist
        self._prev_dist = dist.copy()

        intent_id = int(np.argmax(dist))
        confidence = float(np.max(dist))

        top_indices = np.argsort(-dist)[:5]
        top_k = [(self.intent_matrix.categories[int(i)], float(dist[int(i)]))
                  for i in top_indices]

        I_ctx = self.intent_matrix.compose_context(dist)

        return IntentResult(
            intent_id=intent_id,
            intent_name=self.intent_matrix.categories[intent_id],
            confidence=confidence,
            distribution=dist.copy(),
            embedding=I_ctx.copy(),
            top_k=top_k,
        )

    def compute_intent_bias(self, I_ctx: np.ndarray,
                             seq_len: int) -> np.ndarray:
        """计算注入注意力层的意图偏置矩阵

        bias[i,j] = I_ctx_i · I_ctx_j  (意图一致性)
        """
        v = I_ctx.reshape(-1, self.intent_dim).astype(np.float32)
        bias = np.dot(v, v.T)
        norm = np.linalg.norm(v, axis=1) + 1e-8
        bias = bias / np.outer(norm, norm + 1e-8)

        if bias.shape[0] == 1:
            bias = np.full((seq_len, seq_len), float(bias[0, 0]),
                            dtype=np.float32)
        return bias.astype(np.float32)

    def get_params(self) -> Dict[str, Any]:
        return {
            "intent_matrix": self.intent_matrix.get_params(),
            "intent_head": self.intent_head.get_params(),
            "prev_dist": self._prev_dist.copy(),
        }

    def set_params(self, params: Dict[str, Any]):
        if "intent_matrix" in params:
            self.intent_matrix.set_params(params["intent_matrix"])
        if "intent_head" in params:
            self.intent_head.set_params(params["intent_head"])
        if "prev_dist" in params:
            self._prev_dist = params["prev_dist"].astype(np.float32)

    def save(self, path: str):
        params = self.get_params()
        flat = {}
        flat["matrix"] = params["intent_matrix"]["matrix"]
        flat["head_W"] = params["intent_head"]["W"]
        flat["head_b"] = params["intent_head"]["b"]
        flat["prev_dist"] = params["prev_dist"]
        np.savez_compressed(path, **flat)

    @classmethod
    def load(cls, path: str, hidden_dim: int = 512) -> IntentAwareWrapper:
        data = np.load(path, allow_pickle=True)
        mat = data["matrix"]
        inst = cls(num_intents=mat.shape[0], intent_dim=mat.shape[1],
                    hidden_dim=hidden_dim)
        inst.intent_matrix.matrix = mat.astype(np.float32)
        inst.intent_head.W = data["head_W"].astype(np.float32)
        inst.intent_head.b = data["head_b"].astype(np.float32)
        inst._prev_dist = data["prev_dist"].astype(np.float32)
        return inst
