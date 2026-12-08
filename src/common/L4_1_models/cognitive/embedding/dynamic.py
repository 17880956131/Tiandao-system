#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态嵌入层 - 支持运行时扩展的嵌入层
"""

import torch
import torch.nn as nn
import numpy as np
import os


class DynamicEmbedding(nn.Module):
    """
    动态嵌入层
    支持预训练嵌入和动态嵌入的分离管理,以及运行时的扩展
    """

    def __init__(self, pretrained_embeddings, max_dynamic=10000):
        """
        初始化动态嵌入层

        Args:
          pretrained_embeddings: [vocab_size, dim] 预训练嵌入矩阵
          max_dynamic: 最大动态词数量
        """
        super().__init__()
        self.pretrained_emb = nn.Parameter(
            pretrained_embeddings, requires_grad=True)
        self.dynamic_emb = None          # 动态扩展部分
        self.dynamic_size = 0
        self.max_dynamic = max_dynamic
        self.embedding_dim = pretrained_embeddings.shape[1]

    def expand(self, new_embeddings):
        """
        扩展动态嵌入矩阵

        Args:
          new_embeddings: [num_new, dim] 新的嵌入向量
        """
        if self.dynamic_size >= self.max_dynamic:
            print("[DynamicEmbedding] 动态嵌入达到最大容量,无法继续扩展")
            return False

        if self.dynamic_emb is None:
            self.dynamic_emb = nn.Parameter(new_embeddings, requires_grad=True)
        else:
            # 拼接新向量
            self.dynamic_emb = nn.Parameter(
                torch.cat([self.dynamic_emb.data, new_embeddings], dim=0),
                requires_grad=True
            )
        self.dynamic_size += new_embeddings.shape[0]
        print(f"[DynamicEmbedding] 动态嵌入扩展成功,当前大小: {self.dynamic_size}")
        return True

    def forward(self, ids):
        """
        前向传播

        Args:
          ids: 输入的词ID

        Returns:
          嵌入向量
        """
        # 分离预训练部分和动态部分
        pretrained_mask = ids < len(self.pretrained_emb),
        dynamic_mask = ids >= len(self.pretrained_emb)

        # 初始化输出
        emb = torch.zeros(ids.shape[0], ids.shape[1],
                          self.embedding_dim, device=ids.device)

        # 处理预训练部分
        if pretrained_mask.any():
            emb[pretrained_mask] = self.pretrained_emb[ids[pretrained_mask]]

        # 处理动态部分
        if dynamic_mask.any():
            if self.dynamic_emb is not None:
                dynamic_ids = ids[dynamic_mask] - len(self.pretrained_emb)
                emb[dynamic_mask] = self.dynamic_emb[dynamic_ids]
            else:
                # 如果动态嵌入未初始化,使用零向量
                print("[DynamicEmbedding] 动态嵌入未初始化,使用零向量")

        return emb

    def get_embedding(self, idx):
        """
        获取单个词的嵌入向量

        Args:
          idx: 词ID

        Returns:
          嵌入向量
        """
        if idx < len(self.pretrained_emb):
            return self.pretrained_emb[idx]
        else:
            if self.dynamic_emb is not None:
                dynamic_idx = idx - len(self.pretrained_emb)
                if dynamic_idx < self.dynamic_size:
                    return self.dynamic_emb[dynamic_idx]
        return torch.zeros(self.embedding_dim)

    def get_vocab_size(self):
        """
        获取词汇表大小

        Returns:
          词汇表大小
        """
        return len(self.pretrained_emb) + self.dynamic_size

    def save_embeddings(self, save_dir):
        """
        保存嵌入向量

        Args:
          save_dir: 保存目录
        """
        import os
        os.makedirs(save_dir, exist_ok=True)

        # 保存预训练嵌入
        pretrained_path = os.path.join(save_dir, "emb_pretrained.npy")
        np.save(pretrained_path, self.pretrained_emb.data.cpu().numpy())

        # 保存动态嵌入
        if self.dynamic_emb is not None:
            dynamic_path = os.path.join(save_dir, "emb_dynamic.npy")
            np.save(dynamic_path, self.dynamic_emb.data.cpu().numpy())

        print(f"[DynamicEmbedding] 嵌入向量已保存到: {save_dir}")

    @classmethod
    def load_embeddings(cls, pretrained_path, dynamic_path=None):
        """
        加载嵌入向量

        Args:
          pretrained_path: 预训练嵌入路径
          dynamic_path: 动态嵌入路径

        Returns:
          DynamicEmbedding实例
        """
        # 加载预训练嵌入
        pretrained_emb = torch.tensor(np.load(pretrained_path))

        # 创建实例
        embedding = cls(pretrained_emb)

        # 加载动态嵌入
        if dynamic_path and os.path.exists(dynamic_path):
            dynamic_emb = torch.tensor(np.load(dynamic_path))
            embedding.dynamic_emb = nn.Parameter(
                dynamic_emb, requires_grad=True)
            embedding.dynamic_size = dynamic_emb.shape[0]

        print(
            f"[DynamicEmbedding] 嵌入向量已加载,预训练大小: {len(pretrained_emb)}, 动态大小: {embedding.dynamic_size}")
        return embedding


def create_dynamic_embedding(pretrained_embeddings, max_dynamic=10000):
    """
    创建动态嵌入层实例

    Args:
      pretrained_embeddings: 预训练嵌入矩阵
      max_dynamic: 最大动态词数量

    Returns:
      DynamicEmbedding实例
    """
    return DynamicEmbedding(pretrained_embeddings, max_dynamic)
