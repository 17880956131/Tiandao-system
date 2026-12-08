# -*- coding: utf-8 -*-
"""
JEPA编码器 - 将观测映射到抽象表示空间
实现自监督预训练的编码器，用于世界模型
"""

import torch
import torch.nn as nn

from common.L4_1_models.cognitive.jepa.world_model.jepa_trainable_mixin import (
    JepaTrainableComponentMixin,
)


class JEPAEncoder(nn.Module, JepaTrainableComponentMixin):
    """联合嵌入预测架构编码器（[P241] TrainableComponent 世界模型脑区）"""
    
    def __init__(self, visual_dim=512, embedding_dim=256, 
                 hidden_dims=[256, 256], dropout=0.1, 
                 use_layer_norm=True):
        """初始化JEPA编码器
        
        Args:
            visual_dim: 视觉输入维度
            embedding_dim: 输出嵌入维度
            hidden_dims: 隐藏层维度列表
            dropout: dropout概率
            use_layer_norm: 是否使用层归一化
        """
        super().__init__()
        
        self._component_name = "jepa_world_model"  # [P241] 注册名
        self.visual_dim = visual_dim
        self.embedding_dim = embedding_dim
        
        # 构建编码器网络
        layers = []
        prev_dim = visual_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        # 投影头（用于对比学习
        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        self.encoder = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, visual_obs: torch.Tensor, 
                return_projection: bool = False) -> torch.Tensor:
        """前向传播
        
        Args:
            visual_obs: 视觉观测 [batch_size, visual_dim]
            return_projection: 是否返回投影后的嵌入
        
        Returns:
            嵌入表示 [batch_size, embedding_dim]
        """
        # 编码
        embedding = self.encoder(visual_obs)
        
        # 如果需要返回投影头的输出
        if return_projection:
            return embedding, self.projection_head(embedding)
        
        return embedding
    
    def encode_batch(self, visual_batch: torch.Tensor) -> torch.Tensor:
        """批量编码
        
        Args:
            visual_batch: 批次视觉观测 [batch_size, seq_len, visual_dim]
        
        Returns:
            嵌入表示 [batch_size, seq_len, embedding_dim]
        """
        batch_size, seq_len = visual_batch.shape[:2]
        
        # 重塑为 [batch_size*seq_len, visual_dim]
        flat_batch = visual_batch.reshape(-1, self.visual_dim)
        embeddings = self.forward(flat_batch)
        
        # 恢复形状
        return embeddings.reshape(batch_size, seq_len, self.embedding_dim)
    
    def get_embedding_norm(self, visual_obs: torch.Tensor) -> torch.Tensor:
        """获取嵌入的范数（用于归一化"""
        embedding = self.forward(visual_obs)
        return torch.norm(embedding, dim=-1, keepdim=True)


class LightweightJEPAEncoder(nn.Module):
    """轻量级JEPA编码器 - 适用于移动设备或低算力场景"""
    
    def __init__(self, visual_dim=512, embedding_dim=256, 
                 use_depthwise=True):
        """初始化轻量级JEPA编码器
        
        Args:
            visual_dim: 视觉输入维度
            embedding_dim: 输出嵌入维度
            use_depthwise: 是否使用深度可分离卷积
        """
        super().__init__()
        
        self.visual_dim = visual_dim
        self.embedding_dim = embedding_dim
        
        # 轻量级编码器
        self.encoder = nn.Sequential(
            nn.Linear(visual_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, embedding_dim),
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, visual_obs: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.encoder(visual_obs)


class MultiModalJEPAEncoder(nn.Module):
    """多模态JEPA编码器 - 支持视觉、听觉、触觉等多种输入"""
    
    def __init__(self, 
                 visual_dim=512, audio_dim=256, tactile_dim=128, 
                 embedding_dim=256):
        """初始化多模态JEPA编码器"""
        super().__init__()
        
        # 各模态编码器
        self.visual_encoder = nn.Sequential(
            nn.Linear(visual_dim, 256),
            nn.GELU(),
            nn.Linear(256, embedding_dim),
        )
        
        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim, 128),
            nn.GELU(),
            nn.Linear(128, embedding_dim),
        )
        
        self.tactile_encoder = nn.Sequential(
            nn.Linear(tactile_dim, 64),
            nn.GELU(),
            nn.Linear(64, embedding_dim),
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim * 2),
            nn.GELU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )
        
        self.embedding_dim = embedding_dim
    
    def forward(self, visual=None, audio=None, tactile=None) -> torch.Tensor:
        """前向传播"""
        embeddings = []
        
        if visual is not None:
            embeddings.append(self.visual_encoder(visual))
        if audio is not None:
            embeddings.append(self.audio_encoder(audio))
        if tactile is not None:
            embeddings.append(self.tactile_encoder(tactile))
        
        # 拼接所有可用的嵌入
        if len(embeddings) == 0:
            raise ValueError("至少需要一个输入模态")
        
        # 如果只有一个输入，直接返回
        if len(embeddings) == 1:
            return embeddings[0]
        
        # 拼接并融合
        concatenated = torch.cat(embeddings, dim=-1)
        return self.fusion(concatenated)
