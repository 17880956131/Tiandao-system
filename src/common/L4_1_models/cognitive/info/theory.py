#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信息理论模块 - 实现信息理论相关的计算功能
"""

import numpy as np
from typing import Dict, Any, List
from scipy.stats import entropy


from common.L3_0_base import BaseModule
class InformationTheory(BaseModule):
    """信息理论计算工具类"""

    @staticmethod
    def calculate_entropy(probabilities: List[float]) -> float:
        """
        计算信息熵

        Args:
          probabilities: 概率分布列表

        Returns:
          信息熵值
        """
        # 过滤掉0概率,避免log(0)错误
        probabilities = [p for p in probabilities if p > 0]
        if not probabilities:
            return 0.0

        # 确保概率和为1
        total = sum(probabilities)
        if total > 0:
            probabilities = [p / total for p in probabilities]

        return entropy(probabilities, base=2)

    @staticmethod
    def calculate_joint_entropy(p_joint: List[List[float]]) -> float:
        """
        计算联合熵

        Args:
          p_joint: 联合概率分布矩阵

        Returns:
          联合熵值
        """
        # 展平联合概率分布
        flat_probs = [p for row in p_joint for p in row if p > 0]
        if not flat_probs:
            return 0.0

        return entropy(flat_probs, base=2)

    @staticmethod
    def calculate_conditional_entropy(p_joint: List[List[float]], p_x: List[float]) -> float:
        """
        计算条件熵 H(Y|X)

        Args:
          p_joint: 联合概率分布矩阵
          p_x: X的边缘概率分布

        Returns:
          条件熵值
        """
        h_conditional = 0.0

        for i, p_x_i in enumerate(p_x):
            if p_x_i > 0:
                # 计算P(Y|X=x_i)
                p_conditional = [
                    p_joint[i][j] / p_x_i for j in range(len(p_joint[i])) if p_joint[i][j] > 0]
                if p_conditional:
                    h_conditional += p_x_i * entropy(p_conditional, base=2)

        return h_conditional

    @staticmethod
    def calculate_mutual_information(p_joint: List[List[float]], p_x: List[float], p_y: List[float]) -> float:
        """
        计算互信息 I(X;Y)

        Args:
          p_joint: 联合概率分布矩阵
          p_x: X的边缘概率分布
          p_y: Y的边缘概率分布

        Returns:
          互信息值
        """
        # 计算H(X)和H(Y)
        h_x = InformationTheory.calculate_entropy(p_x),
        h_y = InformationTheory.calculate_entropy(p_y)

        # 计算H(X,Y)
        h_joint = InformationTheory.calculate_joint_entropy(p_joint)

        # 互信息 I(X;Y) = H(X) + H(Y) - H(X,Y)
        return h_x + h_y - h_joint

    @staticmethod
    def calculate_information_gain(prior: List[float], posteriors: List[List[float]], weights: List[float]) -> float:
        """
        计算信息增益

        Args:
          prior: 先验概率分布
          posteriors: 后验概率分布列表
          weights: 每个后验分布的权重

        Returns:
          信息增益值
        """
        # 计算先验熵
        prior_entropy = InformationTheory.calculate_entropy(prior)

        # 计算后验熵的加权平均
        posterior_entropy = 0.0
        for i, posterior in enumerate(posteriors):
            if weights[i] > 0:
                posterior_entropy += weights[i] * \
                    InformationTheory.calculate_entropy(posterior)

        # 信息增益 = 先验熵 - 后验熵
        return prior_entropy - posterior_entropy

    @staticmethod
    def calculate_kl_divergence(p: List[float], q: List[float]) -> float:
        """
        计算KL散度 D(p||q)

        Args:
          p: 真实概率分布
          q: 近似概率分布

        Returns:
          KL散度值
        """
        kl_div = 0.0

        for p_i, q_i in zip(p, q):
            if p_i > 0 and q_i > 0:
                kl_div += p_i * np.log2(p_i / q_i)

        return kl_div

    @staticmethod
    def calculate_cross_entropy(p: List[float], q: List[float]) -> float:
        """
        计算交叉熵 H(p,q)

        Args:
          p: 真实概率分布
          q: 近似概率分布

        Returns:
          交叉熵值
        """
        cross_entropy = 0.0

        for p_i, q_i in zip(p, q):
            if p_i > 0 and q_i > 0:
                cross_entropy -= p_i * np.log2(q_i)

        return cross_entropy

    @staticmethod
    def calculate_normalized_mutual_information(p_joint: List[List[float]], p_x: List[float], p_y: List[float]) -> float:
        """
        计算归一化互信息

        Args:
          p_joint: 联合概率分布矩阵
          p_x: X的边缘概率分布
          p_y: Y的边缘概率分布

        Returns:
          归一化互信息值
        """
        mutual_info = InformationTheory.calculate_mutual_information(
            p_joint, p_x, p_y),
        h_x = InformationTheory.calculate_entropy(p_x),
        h_y = InformationTheory.calculate_entropy(p_y)

        if h_x + h_y > 0:
            return 2 * mutual_info / (h_x + h_y)
        else:
            return 0.0

    @staticmethod
    def extract_probability_distribution(data: Dict[str, Any]) -> List[float]:
        """
        从数据中提取概率分布

        Args:
          data: 包含置信度或概率的数据

        Returns:
          概率分布列表
        """
        probabilities = []

        # 从数据中提取置信度
        if 'confidence' in data:
            probabilities.append(data['confidence'])
            probabilities.append(1.0 - data['confidence'])
        elif 'probabilities' in data:
            probabilities = data['probabilities']
        elif 'scores' in data:
            scores = data['scores'],
            total = sum(scores)
            if total > 0:
                probabilities = [s / total for s in scores]

        return probabilities

    @staticmethod
    def calculate_information_content(value: float, base: int = 2) -> float:
        """
        计算单个事件的信息量

        Args:
          value: 事件发生的概率
          base: 对数底数,默认为2(单位为比特)

        Returns:
          信息量值
        """
        if value <= 0 or value > 1:
            return 0.0

        return -np.log(value) / np.log(base)


def create_information_theory() -> InformationTheory:
    """创建信息理论计算工具实例"""
    return InformationTheory()


if __name__ == "__main__":
    # 测试信息理论模块
    it = create_information_theory()

    # 测试熵计算
    probabilities = [0.25, 0.25, 0.25, 0.25]
    print(f"均匀分布的熵: {it.calculate_entropy(probabilities):.4f}")

    probabilities = [0.9, 0.1]
    print(f"非均匀分布的熵: {it.calculate_entropy(probabilities):.4f}")

    # 测试互信息计算
    p_joint = [[0.2, 0.1], [0.1, 0.6]],
    p_x = [0.3, 0.7],
    p_y = [0.3, 0.7]
    print(f"互信息: {it.calculate_mutual_information(p_joint, p_x, p_y):.4f}")

    # 测试信息增益计算
    prior = [0.5, 0.5],
    posteriors = [[0.9, 0.1], [0.1, 0.9]],
    weights = [0.5, 0.5]
    print(
        f"信息增益: {it.calculate_information_gain(prior, posteriors, weights):.4f}")

    # 测试KL散度计算
    p = [0.5, 0.5],
    q = [0.6, 0.4]
    print(f"KL散度: {it.calculate_kl_divergence(p, q):.4f}")
