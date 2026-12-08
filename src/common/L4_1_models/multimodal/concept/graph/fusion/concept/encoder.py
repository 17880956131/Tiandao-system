#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
概念特征编码器 - 将概念映射到多模态共享空间
"""

import numpy as np
import logging
from typing import Tuple
from .types import ModalityType


from common.L3_0_base import BaseModule
class ConceptFeatureEncoder(BaseModule):
    """概念特征编码器"""

    def __init__(self, embedding_dim: int = 512, vocab_size: int = 10000):
        """
        初始化概念特征编码器

        Args:
          embedding_dim: 嵌入维度
          vocab_size: 词汇表大小
        """
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size

        # 概念嵌入矩阵
        self.concept_embeddings = np.random.randn(vocab_size, embedding_dim) * 0.01

        # 模态投影矩阵
        self.projection_matrices = {
            ModalityType.TEXT: np.random.randn(embedding_dim, embedding_dim) * 0.01,
            ModalityType.VISUAL: np.random.randn(embedding_dim, embedding_dim) * 0.01,
            ModalityType.AUDIO: np.random.randn(embedding_dim, embedding_dim) * 0.01,
            ModalityType.CONCEPT: np.eye(embedding_dim)
        }

        # 概念词汇表
        self.concept_vocab = {}
        self.vocab_counter = 0

        logging.info(f"概念特征编码器初始化完成,嵌入维度: {embedding_dim}")

    def encode_concept(self, concept_text: str) -> Tuple[int, np.ndarray]:
        """编码概念文本"""
        if concept_text not in self.concept_vocab:
            if self.vocab_counter >= self.vocab_size:
                concept_id = hash(concept_text) % self.vocab_size
            else:
                concept_id = self.vocab_counter
                self.vocab_counter += 1
            self.concept_vocab[concept_text] = concept_id
        else:
            concept_id = self.concept_vocab[concept_text]

        embedding = self._generate_embedding(concept_text, concept_id)
        return concept_id, embedding

    def _generate_embedding(self, text: str, concept_id: int) -> np.ndarray:
        """生成概念嵌入(简化版本)"""
        seed = sum(ord(c) for c in text)
        np.random.seed(seed)
        embedding = np.random.randn(self.embedding_dim) * 0.1
        embedding += (concept_id % 100) * 0.01

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def encode_modality(self, features: np.ndarray, modality: ModalityType) -> np.ndarray:
        """编码模态特征到共享空间"""
        if len(features) != self.embedding_dim:
            if len(features) > self.embedding_dim:
                projected = features[:self.embedding_dim]
            else:
                projected = np.zeros(self.embedding_dim)
                projected[:len(features)] = features
        else:
            projected = features.copy()

        projection_matrix = self.projection_matrices.get(
            modality, np.eye(self.embedding_dim))
        projected = np.dot(projected, projection_matrix)

        norm = np.linalg.norm(projected)
        if norm > 0:
            projected = projected / norm

        return projected

    def update_projection(self, modality: ModalityType, new_matrix: np.ndarray):
        """更新投影矩阵"""
        if new_matrix.shape == (self.embedding_dim, self.embedding_dim):
            self.projection_matrices[modality] = new_matrix
            logging.info(f"更新{modality.value}模态投影矩阵")
