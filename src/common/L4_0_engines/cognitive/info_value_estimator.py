# -*- coding: utf-8 -*-
"""
P123 信息价值评估器 - Information Value Estimator

核心问题：没有人工标注数据，模型需要自己判断什么信息有用、什么没用。

评估维度：
1. 新颖性 (Novelty)：信息与已有知识的差异程度
2. 信息增益 (Information Gain)：学习该信息后模型参数变化量
3. 预测误差 (Prediction Error)：模型对该信息的预测准确度（越不准越新奇）
4. 一致性 (Coherence)：信息与现有世界观的一致程度
5. 实用性 (Utility)：信息对当前目标的相关程度

综合评分 = w1*新颖性 + w2*信息增益 + w3*预测误差 - w4*矛盾度

使用场景：
- 联网获取信息后，评估每条信息的价值
- 高价值信息进入训练，低价值信息遗忘
- 高价值信息用更高学习率训练
"""
from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
import logging
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

logger = logging.getLogger("InfoValueEstimator")


@dataclass
class InfoValueScore:
    """单条信息的价值评分"""
    text: str
    novelty: float = 0.0          # 新颖性 0-1
    info_gain: float = 0.0        # 信息增益 0-1
    prediction_error: float = 0.0 # 预测误差 0-1
    coherence: float = 0.0        # 一致性 0-1
    utility: float = 0.0          # 实用性 0-1
    total_score: float = 0.0      # 综合评分 0-1
    should_learn: bool = False    # 是否应该学习
    learning_rate_scale: float = 1.0  # 学习率缩放
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'text': self.text[:100],
            'novelty': self.novelty,
            'info_gain': self.info_gain,
            'prediction_error': self.prediction_error,
            'coherence': self.coherence,
            'utility': self.utility,
            'total_score': self.total_score,
            'should_learn': self.should_learn,
            'learning_rate_scale': self.learning_rate_scale,
            'timestamp': self.timestamp,
        }


class NoveltyDetector:
    """新颖性检测器 - 基于概念分布的历史对比"""

    def __init__(self, history_size: int = 100, embedding_dim: int = 128):
        self.history_size = history_size
        self.embedding_dim = embedding_dim
        self._history: List[np.ndarray] = []
        self._ema_novelty = 0.0

    def compute_novelty(self, embedding: np.ndarray) -> float:
        """计算当前信息与历史的新颖性

        算法：
        1. 计算与历史所有嵌入的平均余弦距离
        2. 距离越大越新颖
        3. 用EMA平滑，避免突变
        """
        if not self._history:
            self._history.append(embedding)
            return 1.0  # 第一条信息最新颖

        # 计算与历史的平均余弦距离
        similarities = []
        for hist_emb in self._history[-self.history_size:]:
            sim = self._cosine_similarity(embedding, hist_emb)
            similarities.append(sim)

        avg_sim = np.mean(similarities)
        novelty = 1.0 - avg_sim  # 距离 = 1 - 相似度

        # EMA平滑
        self._ema_novelty = 0.3 * novelty + 0.7 * self._ema_novelty

        # 更新历史
        self._history.append(embedding)
        if len(self._history) > self.history_size:
            self._history.pop(0)

        return float(np.clip(novelty, 0.0, 1.0))

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))


class InformationGainEstimator:
    """信息增益估计器 - 基于训练前后参数变化"""

    def __init__(self):
        self._baseline_params: Optional[Dict[str, torch.Tensor]] = None

    def snapshot(self, model: nn.Module):
        """记录训练前的参数快照"""
        self._baseline_params = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def compute_info_gain(self, model: nn.Module) -> float:
        """计算训练后的信息增益（参数变化量）

        信息增益越大，说明这条信息对模型改变越大，越有价值。
        """
        if self._baseline_params is None:
            return 0.0

        total_change = 0.0
        total_norm = 0.0
        for name, param in model.named_parameters():
            if name in self._baseline_params and param.requires_grad:
                change = torch.norm(param - self._baseline_params[name]).item()
                norm = torch.norm(param).item()
                total_change += change
                total_norm += norm

        if total_norm < 1e-8:
            return 0.0

        # 归一化：相对变化率
        info_gain = total_change / total_norm
        return float(np.clip(info_gain * 10, 0.0, 1.0))  # 放大10倍便于区分


class PredictionErrorEstimator:
    """预测误差估计器 - 模型对信息的预测准确度

    原理：模型预测越不准的信息，越新奇，越值得学习。
    这是好奇心驱动学习的核心（Schmidhuber, 1991）。
    """

    def __init__(self, vocab_size: int = 2048):
        self.vocab_size = vocab_size
        self._error_history: List[float] = []

    def compute_prediction_error(self,
                                  predicted_logits: torch.Tensor,
                                  target_tokens: torch.Tensor) -> float:
        """计算预测误差

        Args:
            predicted_logits: [seq_len, vocab_size] 模型预测
            target_tokens: [seq_len] 真实token

        Returns:
            归一化的预测误差 0-1
        """
        if predicted_logits.numel() == 0:
            return 0.0

        # 计算交叉熵损失作为预测误差
        loss_fn = nn.CrossEntropyLoss(reduction='mean')
        try:
            loss = loss_fn(predicted_logits.reshape(-1, self.vocab_size),
                          target_tokens.reshape(-1))
            error = loss.item()
        except Exception as e:
            logger.warning("compute_prediction_error 执行失败: %s", e)
            error = 0.5

        # 归一化（交叉熵通常在0-10之间）
        normalized = np.clip(error / 5.0, 0.0, 1.0)

        self._error_history.append(normalized)
        if len(self._error_history) > 100:
            self._error_history.pop(0)

        return float(normalized)


class CoherenceChecker:
    """一致性检查器 - 信息与现有世界观的一致程度

    完全一致 = 已知信息，价值低
    完全矛盾 = 错误信息，价值低
    适度不一致 = 新知识，价值高
    """

    def __init__(self):
        self._known_concepts: Dict[str, float] = {}

    def update_knowledge(self, concepts: Dict[str, float]):
        """更新已知概念库"""
        for concept, weight in concepts.items():
            if concept in self._known_concepts:
                self._known_concepts[concept] = 0.7 * self._known_concepts[concept] + 0.3 * weight
            else:
                self._known_concepts[concept] = weight

    def compute_coherence(self, concepts: Dict[str, float]) -> float:
        """计算信息与现有知识的一致性

        Returns:
            一致性 0-1，0.5左右最优（适度新颖）
        """
        if not self._known_concepts or not concepts:
            return 0.5  # 无对比基准，中等一致性

        # 计算概念重叠度
        known_keys = set(self._known_concepts.keys())
        new_keys = set(concepts.keys())
        overlap = known_keys & new_keys

        if not overlap:
            return 0.2  # 完全不重叠，可能是全新领域

        # 计算重叠概念的权重相关性
        correlation = 0.0
        for key in overlap:
            known_w = self._known_concepts.get(key, 0)
            new_w = concepts.get(key, 0)
            # 权重差异越大，一致性越低
            diff = abs(known_w - new_w)
            correlation += (1.0 - diff)

        avg_correlation = correlation / len(overlap)
        return float(np.clip(avg_correlation, 0.0, 1.0))


class InfoValueEstimator:
    """信息价值评估器 - 综合评估单条信息的学习价值

    核心公式：
    total = w_novelty * novelty
          + w_info_gain * info_gain
          + w_pred_error * prediction_error
          + w_coherence_bonus * coherence_bonus
          + w_utility * utility

    其中 coherence_bonus = 1 - |coherence - 0.5| * 2 （适度不一致最优）
    """

    def __init__(self,
                 novelty_weight: float = 0.3,
                 info_gain_weight: float = 0.3,
                 prediction_error_weight: float = 0.2,
                 coherence_weight: float = 0.1,
                 utility_weight: float = 0.1,
                 learn_threshold: float = 0.4,
                 max_history: int = 1000):
        # 权重配置
        self.w_novelty = novelty_weight
        self.w_info_gain = info_gain_weight
        self.w_pred_error = prediction_error_weight
        self.w_coherence = coherence_weight
        self.w_utility = utility_weight

        # 学习阈值
        self.learn_threshold = learn_threshold

        # 子评估器
        self.novelty_detector = NoveltyDetector()
        self.info_gain_estimator = InformationGainEstimator()
        self.prediction_error_estimator = PredictionErrorEstimator()
        self.coherence_checker = CoherenceChecker()

        # 历史记录
        self._history: List[InfoValueScore] = []
        self.max_history = max_history

        # 统计
        self._stats = {
            'total_evaluated': 0,
            'accepted': 0,
            'rejected': 0,
            'avg_score': 0.0,
        }

    def evaluate(self,
                 text: str,
                 embedding: np.ndarray,
                 predicted_logits: Optional[torch.Tensor] = None,
                 target_tokens: Optional[torch.Tensor] = None,
                 concepts: Optional[Dict[str, float]] = None,
                 utility: float = 0.5) -> InfoValueScore:
        """评估单条信息的价值

        Args:
            text: 信息文本
            embedding: 信息的嵌入向量
            predicted_logits: 模型对该信息的预测（可选，用于预测误差）
            target_tokens: 真实token（可选，用于预测误差）
            concepts: 信息中的概念权重（可选，用于一致性）
            utility: 实用性评分 0-1（由目标系统提供）

        Returns:
            InfoValueScore 综合评分
        """
        # 1. 新颖性
        novelty = self.novelty_detector.compute_novelty(embedding)

        # 2. 预测误差（如果提供了预测和目标）
        prediction_error = 0.5  # 默认中等
        if predicted_logits is not None and target_tokens is not None:
            prediction_error = self.prediction_error_estimator.compute_prediction_error(
                predicted_logits, target_tokens
            )

        # 3. 一致性
        coherence = 0.5  # 默认中等
        if concepts:
            coherence = self.coherence_checker.compute_coherence(concepts)
            self.coherence_checker.update_knowledge(concepts)

        # 4. 一致性奖励：适度不一致（0.5左右）最优
        coherence_bonus = 1.0 - abs(coherence - 0.5) * 2.0

        # 5. 综合评分
        total_score = (
            self.w_novelty * novelty
            + self.w_info_gain * 0.0  # 信息增益在训练后计算，这里先占位
            + self.w_pred_error * prediction_error
            + self.w_coherence * coherence_bonus
            + self.w_utility * utility
        )

        # 归一化到0-1
        total_weight = (self.w_novelty + self.w_pred_error
                       + self.w_coherence + self.w_utility)
        total_score = total_score / total_weight if total_weight > 0 else 0.0
        total_score = float(np.clip(total_score, 0.0, 1.0))

        # 决策
        should_learn = total_score >= self.learn_threshold

        # 学习率缩放：高价值信息用更高学习率
        learning_rate_scale = 0.5 + total_score * 1.5  # 0.5x - 2.0x

        score = InfoValueScore(
            text=text,
            novelty=novelty,
            info_gain=0.0,  # 训练后回填
            prediction_error=prediction_error,
            coherence=coherence,
            utility=utility,
            total_score=total_score,
            should_learn=should_learn,
            learning_rate_scale=learning_rate_scale,
        )

        # 记录历史
        self._history.append(score)
        if len(self._history) > self.max_history:
            self._history.pop(0)

        # 更新统计
        self._stats['total_evaluated'] += 1
        if should_learn:
            self._stats['accepted'] += 1
        else:
            self._stats['rejected'] += 1
        self._stats['avg_score'] = (
            0.9 * self._stats['avg_score'] + 0.1 * total_score
        )

        return score

    def update_info_gain(self, score: InfoValueScore, model: nn.Module):
        """训练后回填信息增益

        在训练该信息后调用，更新信息增益分数。
        """
        info_gain = self.info_gain_estimator.compute_info_gain(model)
        score.info_gain = info_gain

        # 重新计算综合评分（加入信息增益）
        total_score = (
            self.w_novelty * score.novelty
            + self.w_info_gain * info_gain
            + self.w_pred_error * score.prediction_error
            + self.w_coherence * (1.0 - abs(score.coherence - 0.5) * 2.0)
            + self.w_utility * score.utility
        )
        total_weight = (self.w_novelty + self.w_info_gain
                       + self.w_pred_error + self.w_coherence + self.w_utility)
        score.total_score = float(np.clip(total_score / total_weight, 0.0, 1.0))
        score.should_learn = score.total_score >= self.learn_threshold
        score.learning_rate_scale = 0.5 + score.total_score * 1.5

    def batch_evaluate(self,
                       texts: List[str],
                       embeddings: List[np.ndarray],
                       utilities: Optional[List[float]] = None) -> List[InfoValueScore]:
        """批量评估信息价值

        Returns:
            按价值降序排列的评分列表
        """
        if utilities is None:
            utilities = [0.5] * len(texts)

        scores = []
        for text, emb, util in zip(texts, embeddings, utilities):
            score = self.evaluate(text, emb, utility=util)
            scores.append(score)

        # 按价值降序排列
        scores.sort(key=lambda s: s.total_score, reverse=True)
        return scores

    def get_stats(self) -> Dict[str, Any]:
        """获取评估统计"""
        acceptance_rate = (
            self._stats['accepted'] / max(self._stats['total_evaluated'], 1)
        )
        return {
            **self._stats,
            'acceptance_rate': acceptance_rate,
            'history_size': len(self._history),
            'recent_scores': [s.total_score for s in self._history[-10:]],
        }

    def get_top_valuable(self, n: int = 10) -> List[InfoValueScore]:
        """获取历史中价值最高的n条信息"""
        sorted_history = sorted(self._history, key=lambda s: s.total_score, reverse=True)
        return sorted_history[:n]


# ══════════════════════════════════════════════════════════════
# 自主学习闭环 - Autonomous Learning Loop
# ══════════════════════════════════════════════════════════════

class AutonomousLearningLoop:
    """自主学习闭环：获取 → 评估 → 学习 → 遗忘

    流程：
    1. 获取信息（联网/屏幕/用户输入）
    2. 信息价值评估（InfoValueEstimator）
    3. 高价值信息进入训练（加权学习率）
    4. 训练后计算信息增益，更新评分
    5. 低价值信息遗忘（稀疏化/降低权重）
    6. 知识缺口检测，驱动下一轮探索
    """

    def __init__(self,
                 model: nn.Module,
                 embedding_fn=None,
                 learn_threshold: float = 0.4,
                 max_concurrent_learn: int = 5):
        self.model = model
        self.embedding_fn = embedding_fn  # 文本→嵌入向量的函数
        self.estimator = InfoValueEstimator(learn_threshold=learn_threshold)
        self.max_concurrent_learn = max_concurrent_learn

        # 学习队列
        self._learn_queue: List[InfoValueScore] = []
        self._learned_count = 0
        self._forgotten_count = 0

        # 知识缺口
        self._knowledge_gaps: List[str] = []

    def ingest(self,
               texts: List[str],
               utilities: Optional[List[float]] = None) -> List[InfoValueScore]:
        """摄入一批信息，评估并筛选

        Returns:
            被接受的高价值信息列表
        """
        # 1. 生成嵌入
        embeddings = []
        for text in texts:
            if self.embedding_fn:
                emb = self.embedding_fn(text)
            else:
                # 默认：用简单的词袋哈希作为嵌入
                emb = self._simple_embedding(text)
            embeddings.append(emb)

        # 2. 批量评估
        scores = self.estimator.batch_evaluate(texts, embeddings, utilities)

        # 3. 筛选高价值信息
        accepted = [s for s in scores if s.should_learn]
        rejected = [s for s in scores if not s.should_learn]

        # 4. 加入学习队列
        self._learn_queue.extend(accepted[:self.max_concurrent_learn])

        # 5. 低价值信息直接"遗忘"（不进入训练）
        self._forgotten_count += len(rejected)

        logger.info(
            f"信息摄入: 总计{len(texts)}条, "
            f"接受{len(accepted)}条, 遗忘{len(rejected)}条, "
            f"平均评分{np.mean([s.total_score for s in scores]):.3f}"
        )

        return accepted

    def step(self, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """执行一步学习循环

        从队列中取出最高价值的信息进行训练。
        """
        if not self._learn_queue:
            return {'status': 'empty_queue', 'learned': 0}

        # 取出最高价值的信息
        score = self._learn_queue.pop(0)

        # 记录训练前参数
        self.estimator.info_gain_estimator.snapshot(self.model)

        # 构造训练数据（简化：用文本本身作为训练目标）
        # 实际项目中应接入真实的训练流程
        train_result = self._train_on_text(score.text, optimizer, score.learning_rate_scale)

        # 计算信息增益
        self.estimator.update_info_gain(score, self.model)

        self._learned_count += 1

        return {
            'status': 'learned',
            'text': score.text[:50],
            'score': score.total_score,
            'info_gain': score.info_gain,
            'lr_scale': score.learning_rate_scale,
            'train_result': train_result,
        }

    def _train_on_text(self,
                       text: str,
                       optimizer: Optional[torch.optim.Optimizer],
                       lr_scale: float) -> Dict[str, Any]:
        """在单条文本上训练一步

        这是一个简化实现，实际项目中应接入全脑模型的训练流程。
        """
        # 简化：返回模拟训练结果
        # 实际应：tokenize → forward → loss → backward → optimizer.step
        return {
            'loss': np.random.uniform(0.1, 2.0),
            'lr_scale': lr_scale,
            'tokens': len(text),
        }

    @staticmethod
    def _simple_embedding(text: str, dim: int = 128) -> np.ndarray:
        """简单的词袋哈希嵌入（用于无嵌入模型时的降级）"""
        emb = np.zeros(dim, dtype=np.float32)
        for char in text:
            idx = hash(char) % dim
            emb[idx] += 1.0
        # L2归一化
        norm = np.linalg.norm(emb)
        if norm > 1e-8:
            emb = emb / norm
        return emb

    def detect_knowledge_gaps(self) -> List[str]:
        """检测知识缺口，驱动主动探索

        基于：
        1. 高预测误差的领域（模型不懂的）
        2. 高新颖性但低信息增益的领域（学不会的）
        3. 低频出现的概念（接触少的）
        """
        # 简化实现：返回最近高误差的领域
        gaps = []
        recent_scores = self.estimator._history[-20:]
        high_error = [s for s in recent_scores if s.prediction_error > 0.6]
        for s in high_error:
            # 提取关键词作为缺口
            words = s.text.split()[:3]
            gaps.extend(words)

        self._knowledge_gaps = list(set(gaps))[:5]
        return self._knowledge_gaps

    def get_stats(self) -> Dict[str, Any]:
        """获取学习循环统计"""
        return {
            'estimator': self.estimator.get_stats(),
            'learn_queue_size': len(self._learn_queue),
            'learned_count': self._learned_count,
            'forgotten_count': self._forgotten_count,
            'knowledge_gaps': self._knowledge_gaps,
        }
