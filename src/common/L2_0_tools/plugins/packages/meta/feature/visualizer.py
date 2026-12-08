#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元学习特征包 - 特征流形可视化器
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import numpy as np
from typing import Dict, List, Optional, Any
import time


class FeatureManifoldVisualizer(ToolBase):
    """特征流形可视化器"""

    def __init__(self, projection_method: str = 'pca'):
        self.projection_method = projection_method
        self.projection_matrix: Optional[np.ndarray] = None
        self.visualization_history: List[Dict[str, Any]] = []

    def project(self, feature_vectors: np.ndarray) -> np.ndarray:
        """
        将高维特征投影到低维空间

        Args:
          feature_vectors: 高维特征向量矩阵 (n_samples, n_features)

        Returns:
          低维投影结果 (n_samples, 2) 或 (n_samples, 3)
        """
        if feature_vectors.ndim == 1:
            feature_vectors = feature_vectors.reshape(1, -1)

        if self.projection_method == 'pca':
            return self._pca_project(feature_vectors, n_components=2)
        elif self.projection_method == 'tsne':
            return self._tsne_project(feature_vectors)
        else:
            return self._pca_project(feature_vectors, n_components=2)

    def _pca_project(self, feature_vectors: np.ndarray, n_components: int = 2) -> np.ndarray:
        """PCA投影"""
        # 中心化数据
        mean = np.mean(feature_vectors, axis=0)
        centered = feature_vectors - mean

        # 计算协方差矩阵
        cov_matrix = np.cov(centered.T)

        # 计算特征值和特征向量
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        # 选择前n_components个特征向量
        idx = eigenvalues.argsort()[::-1][:n_components]
        self.projection_matrix = eigenvectors[:, idx]

        # 投影
        return centered @ self.projection_matrix

    def _tsne_project(self, feature_vectors: np.ndarray) -> np.ndarray:
        """t-SNE投影（简化实现）"""
        # 使用PCA先降维到50维，再进行t-SNE
        if feature_vectors.shape[1] > 50:
            pca_result = self._pca_project(feature_vectors, n_components=50)
        else:
            pca_result = feature_vectors

        # 简化的t-SNE实现
        return self._simple_tsne(pca_result)

    def _simple_tsne(self, data: np.ndarray, perplexity: float = 30.0) -> np.ndarray:
        """简化的t-SNE实现"""
        n_samples = data.shape[0]

        # 计算成对距离
        distances = np.sqrt(((data[:, np.newaxis] - data) ** 2).sum(axis=2))

        # 计算相似度
        beta = 1.0 / (2.0 * perplexity)
        similarities = np.exp(-beta * distances ** 2)
        np.fill_diagonal(similarities, 0)

        # 初始化低维嵌入
        embedding = np.random.randn(n_samples, 2) * 1e-4

        # 简单梯度下降
        for _ in range(100):
            # 计算低维空间中的距离
            low_distances = np.sqrt(
                ((embedding[:, np.newaxis] - embedding) ** 2).sum(axis=2))
            np.fill_diagonal(low_distances, 1e-12)

            # 计算t分布相似度
            t_similarities = 1.0 / (1.0 + low_distances ** 2)
            np.fill_diagonal(t_similarities, 0)

            # 计算梯度
            grad = np.zeros_like(embedding)
            for i in range(n_samples):
                diff = embedding[i] - embedding
                factor = (t_similarities[i] - similarities[i]
                          ) * t_similarities[i] * low_distances[i]
                factor[factor == 0] = 1e-12
                grad[i] = 4.0 * np.sum(diff * (factor /
                                       low_distances[i])[:, np.newaxis], axis=0)

            embedding -= 50.0 * grad

        return embedding

    def generate_visualization_data(self, features: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        生成可视化数据

        Args:
          features: 特征字典 {feature_name: feature_vector}

        Returns:
          可视化数据
        """
        if not features:
            return {}

        # 收集所有特征向量
        names = list(features.keys())
        vectors = np.array([features[name] for name in names])

        # 投影
        projections = self.project(vectors)

        # 创建可视化数据
        vis_data = {
            'method': self.projection_method,
            'points': [],
            'metadata': {}
        }

        for name, proj in zip(names, projections):
            vis_data['points'].append({
                'name': name,
                'x': float(proj[0]),
                'y': float(proj[1])
            })

        # 记录历史
        self.visualization_history.append({
            'timestamp': time.time(),
            'n_features': len(features),
            'method': self.projection_method
        })

        return vis_data

    def get_projection_matrix(self) -> Optional[np.ndarray]:
        """获取投影矩阵"""
        return self.projection_matrix

    def clear_history(self):
        """清除可视化历史"""
        self.visualization_history.clear()
