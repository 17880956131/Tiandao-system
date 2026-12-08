# -*- coding: utf-8 -*-
"""
P123 信息价值评估器 - 全脑模型接入适配器

把 InfoValueEstimator 包装成可以直接在全脑模型训练循环中使用的形式。

使用方式：
    from common.L4_0_engines.cognitive.info_value_adapter import WholeBrainInfoValueAdapter

    adapter = WholeBrainInfoValueAdapter(model, tokenizer)
    scores = adapter.ingest_texts(["文本1", "文本2"])
    for score in scores:
        if score.should_learn:
            adapter.train_on_score(score, optimizer)
"""
from __future__ import annotations

import torch
import numpy as np
import logging
from typing import Dict, List, Optional, Any

from .info_value_estimator import InfoValueEstimator, InfoValueScore

logger = logging.getLogger("WholeBrainInfoValueAdapter")


class WholeBrainInfoValueAdapter:
    """全脑模型信息价值评估适配器

    职责：
    1. 用全脑模型的概念嵌入计算信息新颖性
    2. 评估每条文本的学习价值
    3. 按价值加权训练
    4. 训练后计算信息增益
    """

    def __init__(self,
                 model,
                 tokenizer=None,
                 learn_threshold: float = 0.4,
                 base_lr: float = 1e-3,
                 device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.base_lr = base_lr
        self.device = device

        # 信息价值评估器
        self.estimator = InfoValueEstimator(learn_threshold=learn_threshold)

        # 统计
        self._stats = {
            'total_texts': 0,
            'accepted': 0,
            'rejected': 0,
            'trained': 0,
            'avg_score': 0.0,
        }

    def _get_embedding(self, text: str) -> np.ndarray:
        """用全脑模型的概念嵌入计算文本嵌入

        优先使用概念流解码器的embedding层，
        如果不可用则回退到简单词袋哈希。
        """
        try:
            if self.tokenizer is not None:
                tokens = self.tokenizer.encode(text)
                if not tokens:
                    tokens = [0]
                token_tensor = torch.tensor([tokens], device=self.device)
            else:
                # 简单字符级tokenize
                tokens = [hash(c) % 2048 for c in text[:16]]
                token_tensor = torch.tensor([tokens], device=self.device)

            with torch.no_grad():
                if hasattr(self.model, 'concept_decoder'):
                    decoder = self.model.concept_decoder
                    embedded = decoder.embedding(token_tensor)
                    if hasattr(decoder, 'embed_proj'):
                        embedded = decoder.embed_proj(embedded)
                    # 平均池化得到句向量
                    sentence_emb = embedded.mean(dim=1).squeeze(0)
                    return sentence_emb.cpu().numpy().astype(np.float32)
        except Exception as e:
            logger.debug(f"模型嵌入失败，回退到简单嵌入: {e}")

        # 回退：简单词袋哈希
        return self._simple_embedding(text)

    @staticmethod
    def _simple_embedding(text: str, dim: int = 128) -> np.ndarray:
        """简单词袋哈希嵌入（降级方案）"""
        emb = np.zeros(dim, dtype=np.float32)
        for char in text:
            idx = hash(char) % dim
            emb[idx] += 1.0
        norm = np.linalg.norm(emb)
        if norm > 1e-8:
            emb = emb / norm
        return emb

    def ingest_texts(self,
                     texts: List[str],
                     utilities: Optional[List[float]] = None) -> List[InfoValueScore]:
        """摄入一批文本，评估并按价值排序

        Args:
            texts: 文本列表
            utilities: 实用性评分列表（可选，默认0.5）

        Returns:
            按价值降序排列的评分列表
        """
        if utilities is None:
            utilities = [0.5] * len(texts)

        embeddings = [self._get_embedding(text) for text in texts]
        scores = self.estimator.batch_evaluate(texts, embeddings, utilities)

        # 更新统计
        self._stats['total_texts'] += len(texts)
        self._stats['accepted'] += sum(1 for s in scores if s.should_learn)
        self._stats['rejected'] += sum(1 for s in scores if not s.should_learn)
        if scores:
            self._stats['avg_score'] = (
                0.9 * self._stats['avg_score']
                + 0.1 * np.mean([s.total_score for s in scores])
            )

        return scores

    def train_on_score(self,
                       score: InfoValueScore,
                       optimizer: torch.optim.Optimizer,
                       max_tokens: int = 128) -> Dict[str, Any]:
        """在单条高价值信息上训练一步

        Args:
            score: 信息价值评分（含文本和学习率缩放）
            optimizer: 优化器
            max_tokens: 最大token数

        Returns:
            训练结果字典
        """
        if not score.should_learn:
            return {'status': 'skipped', 'reason': 'low_value'}

        # 1. 训练前快照（用于信息增益计算）
        self.estimator.info_gain_estimator.snapshot(self.model)

        # 2. 调整学习率
        original_lrs = []
        lr_scale = score.learning_rate_scale
        for param_group in optimizer.param_groups:
            original_lrs.append(param_group['lr'])
            param_group['lr'] = self.base_lr * lr_scale

        # 3. 构造训练数据
        try:
            if self.tokenizer is not None:
                tokens = self.tokenizer.encode(score.text)[:max_tokens]
            else:
                tokens = [hash(c) % 2048 for c in score.text[:max_tokens]]

            if len(tokens) < 2:
                return {'status': 'skipped', 'reason': 'too_short'}

            input_ids = torch.tensor([tokens[:-1]], device=self.device)
            target_ids = torch.tensor([tokens[1:]], device=self.device)

            # 4. Forward - 使用全脑模型标准接口
            optimizer.zero_grad()

            # 将文本token转为特征向量（用嵌入均值作为text_feat）
            with torch.no_grad():
                decoder = self.model.concept_decoder
                embedded = decoder.embedding(input_ids)
                if hasattr(decoder, 'embed_proj'):
                    embedded = decoder.embed_proj(embedded)
                text_feat = embedded.mean(dim=1).squeeze(0)  # [d_model]
                # 投影到entity_dim
                if text_feat.shape[0] != self.model.entity_dim:
                    text_feat = text_feat[:self.model.entity_dim]

            # 全脑模型forward
            output = self.model(text_feat=text_feat)

            # 构造loss：让状态演化有意义（用compact的方差作为正则）
            if isinstance(output, dict) and 'compact' in output:
                compact = output['compact']
                # 目标：让compact不为零（信息被吸收）
                target = torch.ones_like(compact) * 0.5
                loss = torch.nn.functional.mse_loss(compact, target)
            elif isinstance(output, dict) and 'state' in output:
                loss = output['state'].abs().mean() * 0.01
            else:
                loss = sum(v.sum() for v in output.values() if isinstance(v, torch.Tensor)) * 1e-6

            # 5. Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            # 6. 恢复学习率
            for param_group, orig_lr in zip(optimizer.param_groups, original_lrs):
                param_group['lr'] = orig_lr

            # 7. 计算信息增益并回填
            self.estimator.update_info_gain(score, self.model)

            self._stats['trained'] += 1

            return {
                'status': 'trained',
                'loss': loss.item(),
                'lr_scale': lr_scale,
                'info_gain': score.info_gain,
                'tokens': len(tokens),
                'text': score.text[:50],
            }

        except Exception as e:
            # 恢复学习率
            for param_group, orig_lr in zip(optimizer.param_groups, original_lrs):
                param_group['lr'] = orig_lr
            logger.warning(f"训练失败: {e}")
            return {'status': 'error', 'error': str(e)}

    def get_stats(self) -> Dict[str, Any]:
        """获取适配器统计"""
        acceptance_rate = (
            self._stats['accepted'] / max(self._stats['total_texts'], 1)
        )
        return {
            **self._stats,
            'acceptance_rate': acceptance_rate,
            'estimator': self.estimator.get_stats(),
        }

    def get_top_valuable(self, n: int = 10) -> List[Dict[str, Any]]:
        """获取历史中价值最高的n条信息"""
        top = self.estimator.get_top_valuable(n)
        return [s.to_dict() for s in top]


# 便捷函数：快速评估一批文本
def evaluate_texts(model, texts: List[str], threshold: float = 0.4) -> List[InfoValueScore]:
    """快速评估一批文本的信息价值

    Args:
        model: 全脑模型
        texts: 文本列表
        threshold: 学习阈值

    Returns:
        按价值排序的评分列表
    """
    adapter = WholeBrainInfoValueAdapter(model, learn_threshold=threshold)
    return adapter.ingest_texts(texts)
