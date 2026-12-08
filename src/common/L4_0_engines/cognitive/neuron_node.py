# -*- coding: utf-8 -*-
"""
P124 神经元节点 - 分布式神经网络中的单个节点

每个节点类比一个生物神经元：
- 内部有简化的全脑模型（概念编码器/解码器）
- 有自己的"个性"（领域专长、偏置）
- 通过突触协议和其他节点通信
- 有本地学习能力（Hebbian规则）
"""

from __future__ import annotations

import time
import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from common.L4_0_engines.cognitive.synapse_protocol import (
    SynapseProtocol, SynapseSignal, cosine_similarity
)


@dataclass
class NodePersonality:
    """节点个性 - 类比神经元的类型和特性"""
    node_id: str
    specialty: str  # 领域专长：visual / language / logic
    bias_vector: np.ndarray  # 个性偏置向量（影响概念编码）
    learning_rate: float = 0.1
    novelty_threshold: float = 0.3  # 新奇度阈值
    description: str = ""


class SimpleConceptEncoder:
    """简化的概念编码器 - 类比神经元内部的计算机制

    用哈希+词袋+个性偏置生成概念嵌入，模拟全脑模型的概念流解码器。
    实际使用时替换为真实的全脑模型。
    """

    def __init__(self, dim: int = 256, personality: NodePersonality = None):
        self.dim = dim
        self.personality = personality
        # 概念字典：文本 -> 嵌入
        self.concept_memory: Dict[str, np.ndarray] = {}
        # 学习率
        self.lr = personality.learning_rate if personality else 0.1

    def _text_to_hash_vector(self, text: str) -> np.ndarray:
        """文本哈希到向量（词袋哈希）"""
        vec = np.zeros(self.dim, dtype=np.float32)
        words = text.lower().split()
        for word in words:
            h = hash(word) % self.dim
            vec[h] += 1.0
        # 归一化
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def encode(self, text: str) -> np.ndarray:
        """编码概念文本为嵌入向量

        加入个性偏置，不同节点对同一概念有不同理解。
        """
        base = self._text_to_hash_vector(text)

        # 加入个性偏置
        if self.personality is not None:
            # 个性偏置按领域调制
            specialty_mod = {
                'visual': np.array([1.2 if i % 4 == 0 else 0.8 for i in range(self.dim)]),
                'language': np.array([1.2 if i % 4 == 1 else 0.8 for i in range(self.dim)]),
                'logic': np.array([1.2 if i % 4 == 2 else 0.8 for i in range(self.dim)]),
            }
            mod = specialty_mod.get(self.personality.specialty, np.ones(self.dim))
            base = base * mod + self.personality.bias_vector * 0.1

        # 归一化
        norm = np.linalg.norm(base)
        if norm > 0:
            base /= norm
        return base

    def decode(self, embedding: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        """从嵌入向量解码最相似的已知概念"""
        if not self.concept_memory:
            return []

        similarities = []
        for text, stored_emb in self.concept_memory.items():
            sim = cosine_similarity(embedding, stored_emb)
            similarities.append((text, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def learn(self, text: str, embedding: np.ndarray = None):
        """学习新概念（本地Hebbian学习）"""
        if embedding is None:
            embedding = self.encode(text)

        if text in self.concept_memory:
            # 已知概念：微调
            old = self.concept_memory[text]
            self.concept_memory[text] = old * (1 - self.lr) + embedding * self.lr
        else:
            # 新概念：存储
            self.concept_memory[text] = embedding

        # 归一化
        emb = self.concept_memory[text]
        norm = np.linalg.norm(emb)
        if norm > 0:
            self.concept_memory[text] = emb / norm


class NeuronNode:
    """神经元节点 - 分布式神经网络的基本单元

    类比生物神经元：
    - 树突：接收其他节点的信号（receive_signal）
    - 细胞体：整合信号，内部计算（process_signal）
    - 轴突：发送信号到其他节点（send_signal）
    - 突触：连接权重，可学习（synapse_protocol）
    """

    def __init__(self, node_id: str, specialty: str = 'language',
                 dim: int = 256, description: str = ""):
        self.node_id = node_id
        self.specialty = specialty

        # 个性
        rng = np.random.RandomState(hash(node_id) % (2**31))
        self.personality = NodePersonality(
            node_id=node_id,
            specialty=specialty,
            bias_vector=rng.randn(dim).astype(np.float32) * 0.1,
            learning_rate=0.1,
            description=description or f"{specialty} specialist",
        )

        # 内部概念编码器（类比神经元内部的生化计算网络）
        self.encoder = SimpleConceptEncoder(dim=dim, personality=self.personality)

        # 突触协议（类比轴突末梢和突触）
        self.synapse = SynapseProtocol(node_id)

        # 节点状态
        self.activation_level: float = 0.0  # 当前激活水平
        self.last_activation_time: float = 0.0
        self.processed_signals: int = 0
        self.internal_state: np.ndarray = np.zeros(dim, dtype=np.float32)

        # 已知概念（预训练一些基础概念）
        self._pre_train_basic_concepts()

    def _pre_train_basic_concepts(self):
        """预训练基础概念（不同节点有不同的初始知识）"""
        basic_concepts = {
            'visual': ['图像', '颜色', '形状', '视觉', '画面', '光', '阴影', '纹理'],
            'language': ['语言', '文字', '语义', '语法', '词汇', '句子', '含义', '表达'],
            'logic': ['逻辑', '推理', '因果', '条件', '结论', '证明', '假设', '演绎'],
        }
        concepts = basic_concepts.get(self.specialty, ['概念', '信息', '知识'])
        for c in concepts:
            self.encoder.learn(c)

    def connect_to(self, target_node: str, initial_weight: float = 0.5):
        """建立到目标节点的突触连接"""
        return self.synapse.connect(target_node, initial_weight)

    def encode_concept(self, text: str) -> np.ndarray:
        """编码概念（树突接收后的内部处理）"""
        return self.encoder.encode(text)

    def send_signal(self, target: str, signal_type: str,
                    concept_text: str, confidence: float = 0.5,
                    metadata: dict = None) -> Optional[SynapseSignal]:
        """发送信号（轴突输出）

        Args:
            target: 目标节点ID
            signal_type: excitatory / inhibitory / modulatory / query
            concept_text: 概念文本
            confidence: 置信度
            metadata: 附加信息
        """
        embedding = self.encode_concept(concept_text)
        signal = self.synapse.create_signal(
            target=target,
            signal_type=signal_type,
            embedding=embedding,
            confidence=confidence,
            concept_text=concept_text,
            metadata=metadata,
        )
        self.synapse.send(signal)

        # 激活水平变化
        self.activation_level = np.clip(self.activation_level + 0.1, 0, 1)
        self.last_activation_time = time.time()

        return signal

    def receive_signal(self, signal: SynapseSignal) -> Dict:
        """接收信号（树突接收）

        Returns:
            处理结果，包含理解程度、是否学习、回复建议
        """
        # 记录接收
        weight, trust = self.synapse.receive(signal)

        # 内部处理：将接收到的嵌入和自己的理解对比
        received_emb = np.array(signal.concept_embedding, dtype=np.float32)
        own_emb = self.encode_concept(signal.concept_text)

        # 一致率（概念相似度）
        agreement = cosine_similarity(received_emb, own_emb)

        # 新奇度（和已有概念的差异）
        decoded = self.encoder.decode(received_emb, top_k=1)
        novelty = 1.0 - (decoded[0][1] if decoded else 0.0)

        # 更新连接权重（Hebbian学习）
        reward = 0.5 + novelty * 0.3  # 新奇信息给奖励
        self.synapse.update_connection(signal.source_node, agreement, reward)

        # 是否学习（新奇度超过阈值）
        should_learn = novelty > self.personality.novelty_threshold
        if should_learn:
            # 用接收到的嵌入（加权信任度）更新自己的概念
            blended_emb = own_emb * (1 - trust * 0.3) + received_emb * (trust * 0.3)
            self.encoder.learn(signal.concept_text, blended_emb)

        # 更新内部状态
        self.internal_state = self.internal_state * 0.9 + received_emb * 0.1
        self.activation_level = np.clip(self.activation_level + 0.05, 0, 1)
        self.processed_signals += 1

        # 生成回复建议
        response = {
            'understood': agreement > 0.5,
            'agreement': round(agreement, 4),
            'novelty': round(novelty, 4),
            'learned': should_learn,
            'connection_weight': round(weight, 4),
            'trust': round(trust, 4),
            'response_type': 'excitatory' if agreement > 0.5 else 'inhibitory',
            'response_concept': signal.concept_text if agreement > 0.5 else f"质疑:{signal.concept_text}",
        }
        return response

    def query(self, question: str) -> Dict:
        """查询节点对某个问题的理解"""
        embedding = self.encode_concept(question)
        decoded = self.encoder.decode(embedding, top_k=3)
        return {
            'question': question,
            'embedding_norm': float(np.linalg.norm(embedding)),
            'related_concepts': [(text, round(sim, 4)) for text, sim in decoded],
            'activation': round(self.activation_level, 4),
            'known_concepts': len(self.encoder.concept_memory),
        }

    def collective_answer(self, question: str, other_nodes: List['NeuronNode'] = None) -> Dict:
        """集体回答 - 整合自己和其他节点的理解

        类比大脑多个脑区协同工作。
        """
        # 自己的理解
        own_emb = self.encode_concept(question)
        own_decoded = self.encoder.decode(own_emb, top_k=3)

        # 整合其他节点的理解
        all_embeddings = [own_emb]
        all_concepts = set(text for text, _ in own_decoded)

        if other_nodes:
            for node in other_nodes:
                # 获取连接权重
                conn = self.synapse.connections.get(node.node_id)
                w = conn.weight * conn.trust if conn else 0.3

                # 其他节点的理解（加权）
                other_emb = node.encode_concept(question)
                all_embeddings.append(other_emb * w)

                other_decoded = node.encoder.decode(other_emb, top_k=3)
                for text, sim in other_decoded:
                    all_concepts.add(text)

        # 集体嵌入（加权平均）
        collective_emb = np.mean(all_embeddings, axis=0)
        norm = np.linalg.norm(collective_emb)
        if norm > 0:
            collective_emb /= norm

        # 用集体嵌入查询自己的概念库
        collective_decoded = self.encoder.decode(collective_emb, top_k=5)

        return {
            'question': question,
            'own_answer': [(t, round(s, 4)) for t, s in own_decoded],
            'collective_answer': [(t, round(s, 4)) for t, s in collective_decoded],
            'all_related_concepts': list(all_concepts)[:10],
            'nodes_involved': len(all_embeddings),
            'collective_embedding_norm': round(norm, 4),
        }

    def get_status(self) -> dict:
        """获取节点状态"""
        return {
            'node_id': self.node_id,
            'specialty': self.specialty,
            'personality': self.personality.description,
            'activation_level': round(self.activation_level, 4),
            'processed_signals': self.processed_signals,
            'known_concepts': len(self.encoder.concept_memory),
            'synapse': self.synapse.get_status(),
        }

    def decay(self):
        """激活衰减（类比神经元的不应期）"""
        self.activation_level *= 0.95
