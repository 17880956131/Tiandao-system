# -*- coding: utf-8 -*-
"""
SNN动作生成器 - 将SNN输出转换为动作

混合架构：传统VLA做视觉理解，SNN做节能动作生成
"""
from common.L3_0_base import BaseModule

import numpy as np
import time
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class SNNActionGenerator(BaseModule):
    """SNN动作生成器 - 将spike输出转换为动作"""

    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3
    ACTION_CLICK = 4
    ACTION_NONE = 5

    ACTION_NAMES = ['up', 'down', 'left', 'right', 'click', 'none']

    def __init__(self, 
                 input_dim=64,
                 hidden_dim=128,
                 num_actions=6,
                 tau=20.0,
                 v_thresh=1.0,
                 use_temporal_fusion=True):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.use_temporal_fusion = use_temporal_fusion

        try:
            from common.L4_1_models.snn.component_set.variants.numpy_snn import (
                NumPySNN,
                NumPyTemporalFusionSNN
            )
            
            if use_temporal_fusion:
                self.snn = NumPyTemporalFusionSNN(
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    output_dim=num_actions,
                    time_steps=10,
                    tau=tau,
                    v_thresh=v_thresh
                )
            else:
                self.snn = NumPySNN(
                    layer_dims=[input_dim, hidden_dim, num_actions],
                    tau=tau,
                    v_thresh=v_thresh
                )
            
            logger.info(f"SNN动作生成器初始化完成 - 输入维度: {input_dim}, 隐藏维度: {hidden_dim}")
            
        except ImportError as e:
            logger.error(f"无法导入NumPy SNN模块: {e}")
            self.snn = None

        self.last_spikes = None
        self.action_history = []
        self.max_history = 100

    def forward(self, visual_features: np.ndarray) -> np.ndarray:
        """
        前向传播 - 将视觉特征转换为动作脉冲
        
        Args:
            visual_features: 视觉特征向量
            
        Returns:
            numpy.ndarray: 动作脉冲输出
        """
        if self.snn is None:
            return np.zeros(self.num_actions, dtype=np.float32)

        if visual_features.shape[-1] != self.input_dim:
            if visual_features.ndim == 1:
                visual_features = self._resize_features(visual_features, self.input_dim)
            else:
                visual_features = self._resize_features(visual_features.mean(axis=0), self.input_dim)

        self.last_spikes = self.snn.forward(visual_features)
        return self.last_spikes

    def decode_action(self, spikes: Optional[np.ndarray] = None) -> Tuple[int, str, float]:
        """
        解码动作 - 从spike输出中提取动作
        
        Args:
            spikes: 动作脉冲输出，如果为None使用最新的
            
        Returns:
            Tuple[int, str, float]: (动作ID, 动作名称, 动作强度)
        """
        if spikes is None:
            spikes = self.last_spikes
            
        if spikes is None:
            return self.ACTION_NONE, 'none', 0.0

        if spikes.ndim > 1:
            spikes = spikes.mean(axis=0)

        action_idx = np.argmax(spikes)
        action_strength = spikes[action_idx]
        
        if action_strength < 0.1:
            return self.ACTION_NONE, 'none', 0.0

        action_name = self.ACTION_NAMES[action_idx]
        
        self._record_action(action_idx, action_name, action_strength)
        
        return action_idx, action_name, float(action_strength)

    def get_action_command(self, spikes: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        获取动作命令 - 转换为可执行的动作字典
        
        Args:
            spikes: 动作脉冲输出
            
        Returns:
            Dict: 动作命令字典
        """
        action_idx, action_name, strength = self.decode_action(spikes)
        
        command = {
            'type': 'none',
            'x': 0,
            'y': 0,
            'strength': strength,
            'timestamp': time.time()
        }
        
        if action_name == 'up':
            command = {'type': 'click', 'x': 500, 'y': 100, 'strength': strength, 'timestamp': time.time()}
        elif action_name == 'down':
            command = {'type': 'click', 'x': 500, 'y': 900, 'strength': strength, 'timestamp': time.time()}
        elif action_name == 'left':
            command = {'type': 'click', 'x': 100, 'y': 500, 'strength': strength, 'timestamp': time.time()}
        elif action_name == 'right':
            command = {'type': 'click', 'x': 900, 'y': 500, 'strength': strength, 'timestamp': time.time()}
        elif action_name == 'click':
            command = {'type': 'click', 'x': 500, 'y': 500, 'strength': strength, 'timestamp': time.time()}
        
        return command

    def process(self, visual_features: np.ndarray) -> Dict[str, Any]:
        """
        处理函数 - 完整的感知-动作转换
        
        Args:
            visual_features: 视觉特征向量
            
        Returns:
            Dict: 包含动作命令和元数据
        """
        spikes = self.forward(visual_features)
        command = self.get_action_command(spikes)
        
        return {
            'spikes': spikes,
            'command': command,
            'action_idx': command['type'],
            'strength': command.get('strength', 0.0),
            'timestamp': time.time()
        }

    def _resize_features(self, features: np.ndarray, target_dim: int) -> np.ndarray:
        """调整特征维度"""
        if len(features) == target_dim:
            return features.astype(np.float32)
        
        if len(features) > target_dim:
            indices = np.linspace(0, len(features) - 1, target_dim).astype(int)
            return features[indices].astype(np.float32)
        else:
            padded = np.zeros(target_dim, dtype=np.float32)
            padded[:len(features)] = features
            return padded

    def _record_action(self, action_idx: int, action_name: str, strength: float):
        """记录动作历史"""
        self.action_history.append({
            'idx': action_idx,
            'name': action_name,
            'strength': strength,
            'timestamp': time.time()
        })
        
        if len(self.action_history) > self.max_history:
            self.action_history = self.action_history[-self.max_history:]

    def get_action_statistics(self) -> Dict[str, Any]:
        """获取动作统计信息"""
        if not self.action_history:
            return {'total': 0}
        
        total = len(self.action_history)
        action_counts = {}
        
        for action in self.action_history:
            name = action['name']
            action_counts[name] = action_counts.get(name, 0) + 1
        
        avg_strength = np.mean([a['strength'] for a in self.action_history])
        
        return {
            'total': total,
            'action_counts': action_counts,
            'average_strength': float(avg_strength),
            'recent_actions': self.action_history[-10:]
        }

    def reset(self):
        """重置状态"""
        if self.snn is not None:
            self.snn.reset()
        self.last_spikes = None

    def set_weights(self, w1: np.ndarray, w2: np.ndarray):
        """设置SNN权重"""
        if hasattr(self.snn, 'w1'):
            self.snn.w1 = w1.astype(np.float32)
        if hasattr(self.snn, 'w2'):
            self.snn.w2 = w2.astype(np.float32)

    def get_weights(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取SNN权重"""
        if hasattr(self.snn, 'w1') and hasattr(self.snn, 'w2'):
            return self.snn.w1.copy(), self.snn.w2.copy()
        return None, None


class HybridVLASystemGenerator(BaseModule):
    """混合VLA系统 - 云端视觉理解 + SNN动作生成"""

    def __init__(self, 
                 visual_api=None,
                 visual_api_key=None,
                 snn_config=None):
        self.visual_api = visual_api
        self.visual_api_key = visual_api_key
        self.snn_config = snn_config or {}
        
        self.action_generator = SNNActionGenerator(
            input_dim=self.snn_config.get('input_dim', 64),
            hidden_dim=self.snn_config.get('hidden_dim', 128),
            num_actions=self.snn_config.get('num_actions', 6),
            use_temporal_fusion=self.snn_config.get('use_temporal_fusion', True)
        )
        
        self.last_vision_time = 0
        self.visual_features = None
        self.vision_interval = 5.0
        
        logger.info("混合VLA系统初始化完成")

    def run_step(self, screenshot) -> Dict[str, Any]:
        """
        运行一步 - 感知-决策-动作循环
        
        Args:
            screenshot: 屏幕截图
            
        Returns:
            Dict: 动作命令
        """
        current_time = time.time()
        
        if current_time - self.last_vision_time > self.vision_interval:
            self.visual_features = self._call_visual_api(screenshot)
            self.last_vision_time = current_time
        
        if self.visual_features is None:
            return {'type': 'none', 'x': 0, 'y': 0}
        
        result = self.action_generator.process(self.visual_features)
        return result['command']

    def _call_visual_api(self, screenshot) -> Optional[np.ndarray]:
        """调用视觉API获取特征"""
        if self.visual_api is None:
            fake_features = np.random.randn(64).astype(np.float32) * 0.5
            return fake_features
        
        try:
            if callable(self.visual_api):
                features = self.visual_api(screenshot)
            else:
                logger.warning("视觉API未配置")
                return None
            
            return features
            
        except Exception as e:
            logger.error(f"视觉API调用失败: {e}")
            return None

    def set_vision_interval(self, interval: float):
        """设置视觉更新间隔"""
        self.vision_interval = interval

    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            'action_stats': self.action_generator.get_action_statistics(),
            'vision_interval': self.vision_interval,
            'last_vision': self.last_vision_time,
            'has_visual_features': self.visual_features is not None
        }


def create_snn_action_generator(**kwargs) -> SNNActionGenerator:
    """工厂函数：创建SNN动作生成器"""
    return SNNActionGenerator(**kwargs)


def create_hybrid_vla_system(visual_api=None, **kwargs) -> HybridVLASystemGenerator:
    """工厂函数：创建混合VLA系统"""
    return HybridVLASystemGenerator(visual_api=visual_api, **kwargs)


__all__ = [
    'SNNActionGenerator',
    'create_snn_action_generator',
    'create_hybrid_vla_system'
]


