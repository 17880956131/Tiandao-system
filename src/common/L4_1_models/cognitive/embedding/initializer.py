#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
嵌入初始化器 - 实现新词嵌入的初始化策略
"""

import torch
from typing import Optional, Dict, List, Any


from common.L3_0_base import BaseModule
class EmbeddingInitializer(BaseModule):
    """
    嵌入初始化器
    实现新词嵌入的初始化策略,保持语义空间对齐
    """

    def __init__(self, pretrained_embeddings: torch.Tensor, pretrained_vocab: Dict[str, int]):
        """
        初始化嵌入初始化器

        Args:
          pretrained_embeddings: 预训练嵌入矩阵
          pretrained_vocab: 预训练词表 {word: id}
        """
        self.pretrained_embeddings = pretrained_embeddings
        self.pretrained_vocab = pretrained_vocab
        self.embedding_dim = pretrained_embeddings.shape[1]

        # 创建词到ID的反向映射
        self.id_to_word = {v: k for k, v in pretrained_vocab.items()}

        # 获取UNK词的ID和嵌入
        self.unk_id = pretrained_vocab.get("<UNK>", 0)
        self.unk_embedding = pretrained_embeddings[self.unk_id].clone()

    def init_new_embedding(self, word: str, sim_model: Optional[Any] = None) -> torch.Tensor:
        """
        初始化新词的嵌入向量

        Args:
          word: 新词
          sim_model: 相似度计算模型(可选)

        Returns:
          初始化的嵌入向量
        """
        # 尝试使用子词初始化
        subword_emb = self._init_from_subwords(word)
        if subword_emb is not None:
            return subword_emb

        # 尝试使用相似词初始化
        similar_emb = self._init_from_similar_words(word, sim_model)
        if similar_emb is not None:
            return similar_emb

        # 使用UNK嵌入初始化
        return self.unk_embedding.clone()

    def _init_from_subwords(self, word: str) -> Optional[torch.Tensor]:
        """
        从子词初始化嵌入

        Args:
          word: 新词

        Returns:
          初始化的嵌入向量,如果无法分解为子词返回None
        """
        # 这里实现子词分解逻辑
        # 简单实现:尝试将词分解为常见的前缀和后缀
        subwords = []

        # 尝试不同长度的子词
        for i in range(2, len(word)):
            prefix = word[:i],
            suffix = word[i:]
            if prefix in self.pretrained_vocab:
                subwords.append(prefix)
            if suffix in self.pretrained_vocab:
                subwords.append(suffix)

        # 如果找到子词,使用它们的嵌入平均值
        if subwords:
            subword_embeddings = []
            for subword in subwords:
                subword_id = self.pretrained_vocab[subword]
                subword_embeddings.append(
                    self.pretrained_embeddings[subword_id])

            if subword_embeddings:
                return torch.mean(torch.stack(subword_embeddings), dim=0)

        return None

    def _init_from_similar_words(self, word: str, sim_model: Optional[Any] = None) -> Optional[torch.Tensor]:
        """
        从相似词初始化嵌入

        Args:
          word: 新词
          sim_model: 相似度计算模型(可选)

        Returns:
          初始化的嵌入向量,如果没有找到相似词返回None
        """
        if sim_model:
            # 使用外部相似度模型
            similar_words = self._find_similar_words(word, sim_model)
        else:
            # 使用简单的字符串相似度
            similar_words = self._find_similar_by_string(word)

        if similar_words:
            # 使用最相似的词的嵌入
            most_similar_word = similar_words[0]
            if most_similar_word in self.pretrained_vocab:
                word_id = self.pretrained_vocab[most_similar_word]
                return self.pretrained_embeddings[word_id].clone()

        return None

    def _find_similar_words(self, word: str, sim_model: Any) -> List[str]:
        """
        使用外部相似度模型找到相似词

        Args:
          word: 新词
          sim_model: 相似度计算模型

        Returns:
          相似词列表
        """
        # 这里实现使用外部相似度模型的逻辑
        # 暂时返回空列表
        return []

    def _find_similar_by_string(self, word: str) -> List[str]:
        """
        使用字符串相似度找到相似词

        Args:
          word: 新词

        Returns:
          相似词列表
        """
        similar_words = []

        # 计算字符串相似度
        for vocab_word in self.pretrained_vocab:
            similarity = self._calculate_string_similarity(word, vocab_word)
            if similarity > 0.5:  # 阈值
                similar_words.append((vocab_word, similarity))

        # 按相似度排序
        similar_words.sort(key=lambda x: x[1], reverse=True)

        # 返回前5个最相似的词
        return [word for word, _ in similar_words[:5]]

    def _calculate_string_similarity(self, word1: str, word2: str) -> float:
        """
        计算两个词的字符串相似度

        Args:
          word1: 第一个词
          word2: 第二个词

        Returns:
          相似度得分(0-1)
        """
        # 使用编辑距离计算相似度
        import difflib
        return difflib.SequenceMatcher(None, word1, word2).ratio()

    def batch_init_embeddings(self, words: List[str], sim_model: Optional[Any] = None) -> torch.Tensor:
        """
        批量初始化新词的嵌入向量

        Args:
          words: 新词列表
          sim_model: 相似度计算模型(可选)

        Returns:
          初始化的嵌入向量矩阵 [num_words, embedding_dim]
        """
        embeddings = []
        for word in words:
            emb = self.init_new_embedding(word, sim_model)
            embeddings.append(emb)

        return torch.stack(embeddings)


def create_embedding_initializer(pretrained_embeddings: torch.Tensor, pretrained_vocab: Dict[str, int]) -> EmbeddingInitializer:
    """
    创建嵌入初始化器实例

    Args:
      pretrained_embeddings: 预训练嵌入矩阵
      pretrained_vocab: 预训练词表

    Returns:
      EmbeddingInitializer实例
    """
    return EmbeddingInitializer(pretrained_embeddings, pretrained_vocab)
