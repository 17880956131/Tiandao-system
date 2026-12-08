# -*- coding: utf-8 -*-
"""
P124 突触协议 - 分布式神经网络节点间通信协议

类比生物神经元的突触传递：
- 兴奋性信号（谷氨酸）：概念嵌入+置信度
- 抑制性信号（GABA）：否定嵌入+预测误差
- 调制信号（多巴胺）：奖励/价值/新奇度
- 查询信号（丘脑投射）：问题/注意力请求
"""

from __future__ import annotations

import time
import json
import hashlib
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple


@dataclass
class SynapseSignal:
    """突触信号 - 节点间传递的基本单元"""
    signal_type: str  # excitatory / inhibitory / modulatory / query
    source_node: str  # 发送节点ID
    target_node: str  # 接收节点ID
    concept_embedding: List[float]  # 概念嵌入向量
    confidence: float = 0.5  # 置信度 0-1
    concept_text: str = ""  # 概念文本描述
    metadata: Dict = field(default_factory=dict)  # 附加信息
    timestamp: float = field(default_factory=time.time)
    signal_id: str = ""

    def __post_init__(self):
        if not self.signal_id:
            content = f"{self.source_node}-{self.target_node}-{self.timestamp}-{self.concept_text}"
            self.signal_id = hashlib.md5(content.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'SynapseSignal':
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ConnectionWeight:
    """突触连接权重 - 两个节点间的连接强度"""
    source: str
    target: str
    weight: float = 0.5  # 连接强度 0-1
    trust: float = 0.5  # 信任度 0-1
    signal_count: int = 0  # 历史通信次数
    agreement_rate: float = 0.5  # 一致率（概念相似度）
    last_update: float = field(default_factory=time.time)
    history: List[float] = field(default_factory=list)  # 权重变化历史

    def update(self, agreement: float, reward: float = 0.0):
        """Hebbian学习：一起放电的神经元连接在一起

        Args:
            agreement: 概念相似度 0-1
            reward: 奖励信号 0-1（调制信号）
        """
        self.signal_count += 1
        self.agreement_rate = 0.9 * self.agreement_rate + 0.1 * agreement

        # 权重更新：一致率高+奖励多 → 权重增强
        delta = (agreement - 0.5) * 0.1 + (reward - 0.5) * 0.05
        self.weight = np.clip(self.weight + delta, 0.01, 1.0)

        # 信任度更新：基于历史一致率
        self.trust = np.clip(0.3 + self.agreement_rate * 0.7, 0.1, 1.0)

        self.last_update = time.time()
        self.history.append(self.weight)
        if len(self.history) > 100:
            self.history = self.history[-100:]

    def to_dict(self) -> dict:
        return asdict(self)


class SynapseProtocol:
    """突触协议 - 管理节点间的连接和信号传递"""

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.connections: Dict[str, ConnectionWeight] = {}  # target -> weight
        self.received_signals: List[SynapseSignal] = []
        self.sent_signals: List[SynapseSignal] = []

    def connect(self, target_node: str, initial_weight: float = 0.5):
        """建立到目标节点的连接"""
        if target_node not in self.connections:
            self.connections[target_node] = ConnectionWeight(
                source=self.node_id,
                target=target_node,
                weight=initial_weight,
            )
            return True
        return False

    def create_signal(self, target: str, signal_type: str,
                      embedding: np.ndarray, confidence: float = 0.5,
                      concept_text: str = "", metadata: dict = None) -> SynapseSignal:
        """创建突触信号"""
        return SynapseSignal(
            signal_type=signal_type,
            source_node=self.node_id,
            target_node=target,
            concept_embedding=embedding.tolist(),
            confidence=confidence,
            concept_text=concept_text,
            metadata=metadata or {},
        )

    def send(self, signal: SynapseSignal) -> bool:
        """发送信号（记录到发送历史）"""
        self.sent_signals.append(signal)
        if len(self.sent_signals) > 1000:
            self.sent_signals = self.sent_signals[-1000:]
        return True

    def receive(self, signal: SynapseSignal) -> Tuple[float, float]:
        """接收信号，更新连接权重

        Returns:
            (连接权重, 信任度)
        """
        self.received_signals.append(signal)
        if len(self.received_signals) > 1000:
            self.received_signals = self.received_signals[-1000:]

        # 更新来自源节点的连接
        source = signal.source_node
        if source not in self.connections:
            self.connect(source, initial_weight=0.3)

        conn = self.connections[source]
        # 一致率由接收方计算（比较信号和自己的理解）
        # 这里先记录，实际一致率在节点处理时计算
        return conn.weight, conn.trust

    def update_connection(self, source: str, agreement: float, reward: float = 0.0):
        """更新连接权重（Hebbian学习）"""
        if source in self.connections:
            self.connections[source].update(agreement, reward)

    def get_strongest_connections(self, top_k: int = 5) -> List[Tuple[str, float]]:
        """获取最强的连接"""
        sorted_conns = sorted(
            self.connections.items(),
            key=lambda x: x[1].weight * x[1].trust,
            reverse=True
        )
        return [(node, conn.weight * conn.trust) for node, conn in sorted_conns[:top_k]]

    def get_status(self) -> dict:
        """获取协议状态"""
        return {
            'node_id': self.node_id,
            'connections': {
                node: conn.to_dict()
                for node, conn in self.connections.items()
            },
            'received_count': len(self.received_signals),
            'sent_count': len(self.sent_signals),
        }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度"""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))
