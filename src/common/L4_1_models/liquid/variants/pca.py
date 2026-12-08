# -*- coding: utf-8 -*-
"""
增量PCA实现
液态神经元算法的降维组件
"""
import numpy as np


from common.L3_0_base import BaseModule
class IncrementalPCA(BaseModule):
    """增量主成分分析
    
    支持在线学习，适应动态数据流
    """
    
    def __init__(self, n_components=10):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.n_samples_seen_ = 0

    def partial_fit(self, X):
        """增量拟合数据
        
        Args:
            X: 输入数据矩阵
        """
        if self.components_ is None:
            self.components_ = np.zeros((self.n_components, X.shape[1]))
            self.mean_ = np.zeros(X.shape[1])

        self.mean_ = (self.n_samples_seen_ * self.mean_ +
                      X.mean(axis=0)) / (self.n_samples_seen_ + X.shape[0])
        self.n_samples_seen_ += X.shape[0]

        centered = X - self.mean_
        if self.n_samples_seen_ == 1:
            self.components_ = centered.T[:self.n_components]
        else:
            cov = np.dot(centered.T, centered) / self.n_samples_seen_
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            self.components_ = eigenvectors[:, -self.n_components:].T

    def transform(self, X):
        """转换数据
        
        Args:
            X: 输入数据
            
        Returns:
            降维后的数据
        """
        if self.components_ is None:
            return X

        centered = X - self.mean_
        return np.dot(centered, self.components_.T)
