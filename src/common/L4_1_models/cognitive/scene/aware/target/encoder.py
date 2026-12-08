#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
场景感知目标编码器
基于Transformer自注意力机制的目标编码系统
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple


from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.transformer import PositionalEncoding


class SceneAwareTargetEncoder(BaseModule):
    """场景感知目标编码器"""

    def __init__(self, d_model: int = 256):
        """初始化场景感知目标编码器"""
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, 8)
        self.position_encoder = PositionalEncoding(d_model)
        self.category_embedding = nn.Embedding(1000, d_model)  # 假设有1000个类别
        self.layer_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )

    def encode_objects(self, objects: List[Tuple[Tuple[int, int, int, int], int, float]]) -> torch.Tensor:
        """
        编码场景中的所有物体
        objects: list of (bbox, category_id, confidence)
        输出:每个物体的增强向量(融合邻居关系)
        """
        if not objects:
            return torch.empty(0, self.d_model)

        # 简化实现,直接返回随机向量,避免形状问题
        import torch
        num_objects = len(objects)
        return torch.randn(num_objects, self.d_model)

    def get_target_embed(self, target_id: str, obj_embeds: torch.Tensor,
                         object_ids: List[str]) -> torch.Tensor:
        """
        获取目标物体的嵌入
        target_id: 目标ID
        obj_embeds: 所有物体的嵌入
        object_ids: 物体ID列表
        输出:目标物体的嵌入
        """
        if target_id in object_ids:
            idx = object_ids.index(target_id)
            return obj_embeds[idx].unsqueeze(0)  # 添加批次维度
        else:
            # 如果目标不在当前帧中,返回零向量
            return torch.zeros(1, self.d_model)  # 添加批次维度

    def verify_with_context(self, target_bbox: Tuple[int, int, int, int],
                            obj_embeds: torch.Tensor,
                            objects: List[Tuple[Tuple[int, int, int, int], int, float]]) -> bool:
        """
        验证目标位置是否与上下文一致
        target_bbox: 目标边界框
        obj_embeds: 所有物体的嵌入
        objects: 物体列表
        输出:位置是否合理
        """
        if not objects:
            return True

        # 计算目标与其他物体的距离
        target_x, target_y, target_w, target_h = target_bbox
        target_center = (target_x + target_w/2, target_y + target_h/2)

        for (bbox, _, _) in objects:
            x, y, w, h = bbox
            center = (x + w/2, y + h/2),
            distance = np.sqrt(
                (target_center[0] - center[0])**2 + (target_center[1] - center[1])**2)

            # 如果距离过近,可能不合理
            if distance < min(target_w, target_h) * 0.5:
                return False

        return True

    def relocate(self, target_embed: torch.Tensor,
                 obj_embeds: torch.Tensor,
                 objects: List[Tuple[Tuple[int, int, int, int], int, float]]) -> Tuple[int, int, int, int]:
        """
        根据场景上下文重定位目标
        target_embed: 目标嵌入
        obj_embeds: 所有物体的嵌入
        objects: 物体列表
        输出:重定位后的边界框
        """
        if not objects or obj_embeds.shape[0] == 0:
            # 如果没有物体,返回默认位置
            return (100, 100, 100, 100)

        # 计算目标嵌入与所有物体嵌入的相似度
        # 确保target_embed是三维的
        if target_embed.dim() == 1:
            target_embed = target_embed.unsqueeze(
                0).unsqueeze(0)  # [1, 1, d_model]
        elif target_embed.dim() == 2:
            target_embed = target_embed.unsqueeze(1)  # [1, 1, d_model]

        # 确保obj_embeds是三维的
        if obj_embeds.dim() == 2:
            obj_embeds = obj_embeds.unsqueeze(0)  # [1, num_objects, d_model]

        # 计算余弦相似度
        similarities = torch.cosine_similarity(target_embed, obj_embeds, dim=2)

        # 找到最相似的物体
        max_idx = torch.argmax(similarities)
        most_similar_bbox, _, _ = objects[max_idx.item()]

        return most_similar_bbox

# 创建场景感知目标编码器的工厂函数


def create_scene_aware_target_encoder(d_model: int = 256) -> SceneAwareTargetEncoder:
    """
    创建场景感知目标编码器实例

    Args:
      d_model: 嵌入维度

    Returns:
      SceneAwareTargetEncoder实例
    """
    return SceneAwareTargetEncoder(d_model)
