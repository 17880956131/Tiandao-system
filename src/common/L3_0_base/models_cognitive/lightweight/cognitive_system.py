# -*- coding: utf-8 -*-
"""
lightweight_cognitive_system.py
完全不依赖预训练模型的轻量级认知系统

基于用户提供的方案，整合到天道系统中
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule
from common.L3_0_base.models_cognitive.lightweight._types import ImageModality, ProcessingResult

# 尝试导入OpenCV，如果不可用则提供备用方案
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("警告: OpenCV未安装，将使用备用方案")


class TraditionalVision(BaseModule):
    """
    传统视觉特征提取
    不用CNN，用OpenCV或NumPy实现
    """
    
    def __init__(self):
        self.sift = None
        self.orb = None
        
        if HAS_CV2:
            try:
                self.sift = cv2.SIFT_create()
                self.orb = cv2.ORB_create()
            except Exception:
                import traceback; import logging
                get_logger("lightweight_cognitive_system").debug('skip: %s', traceback.format_exc()[-120:])
    def extract(self, frame: np.ndarray) -> np.ndarray:
        """
        提取特征向量
        不用深度学习，只用传统CV
        """
        # 确保输入格式正确
        if len(frame.shape) == 2:
            # 灰度图，转换为3通道
            frame = np.stack([frame] * 3, axis=-1)
        
        # 1. 颜色直方图
        hist_features = self._color_histogram(frame)
        
        # 2. 边缘特征
        edge_features = self._edge_features(frame)
        
        # 3. 关键点特征
        keypoint_features = self._keypoint_features(frame)
        
        # 4. 纹理特征
        texture_features = self._texture_features(frame)
        
        # 5. 统计特征
        stats_features = self._stats_features(frame)
        
        # 拼接
        features = np.concatenate([
            hist_features, edge_features, 
            keypoint_features, texture_features,
            stats_features
        ])
        
        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        return features
    
    def _color_histogram(self, frame: np.ndarray) -> np.ndarray:
        """颜色直方图"""
        if frame.shape[-1] == 3:
            hist = []
            for i in range(3):
                channel = frame[:, :, i]
                h, _ = np.histogram(channel, bins=16, range=(0, 256))
                hist.extend(h)
            return np.array(hist) / 255.0
        else:
            # 灰度图
            h, _ = np.histogram(frame, bins=16, range=(0, 256))
            return np.array(h) / 255.0
    
    def _edge_features(self, frame: np.ndarray) -> np.ndarray:
        """边缘特征"""
        if len(frame.shape) == 3:
            gray = np.mean(frame, axis=2).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)
        
        if HAS_CV2:
            edges = cv2.Canny(gray, 50, 150)
        else:
            # 简单的梯度边缘检测
            gx = np.gradient(gray.astype(float), axis=0)
            gy = np.gradient(gray.astype(float), axis=1)
            edges = np.sqrt(gx**2 + gy**2)
            edges = (edges > 30).astype(np.uint8) * 255
        
        edge_density = np.mean(edges) / 255.0
        return np.array([edge_density])
    
    def _keypoint_features(self, frame: np.ndarray) -> np.ndarray:
        """关键点特征"""
        if len(frame.shape) == 3:
            gray = np.mean(frame, axis=2).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)
        
        if HAS_CV2 and self.orb is not None:
            try:
                kp = self.orb.detect(gray, None)
                kp_count = len(kp) / 1000.0  # 归一化
                return np.array([kp_count])
            except Exception:
                import traceback; import logging
                get_logger("lightweight_cognitive_system").debug('skip: %s', traceback.format_exc()[-120:])
        # 备用：使用角点检测
        from scipy.ndimage import sobel
        dx = sobel(gray.astype(float), axis=0)
        dy = sobel(gray.astype(float), axis=1)
        corners = np.sqrt(dx**2 + dy**2)
        corner_count = np.sum(corners > 50) / 1000.0
        return np.array([corner_count])
    
    def _texture_features(self, frame: np.ndarray) -> np.ndarray:
        """纹理特征（局部统计量）"""
        if len(frame.shape) == 3:
            gray = np.mean(frame, axis=2).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)
        
        # 标准差
        texture_std = np.std(gray) / 255.0
        
        # 均值
        texture_mean = np.mean(gray) / 255.0
        
        # 最大值/最小值比
        texture_range = (np.max(gray) - np.min(gray)) / 255.0
        
        return np.array([texture_std, texture_mean, texture_range])
    
    def _stats_features(self, frame: np.ndarray) -> np.ndarray:
        """统计特征"""
        if len(frame.shape) == 3:
            # RGB通道的统计量
            stats = []
            for i in range(3):
                channel = frame[:, :, i]
                stats.extend([
                    np.mean(channel) / 255.0,
                    np.std(channel) / 255.0,
                    np.percentile(channel, 25) / 255.0,
                    np.percentile(channel, 75) / 255.0
                ])
            return np.array(stats)
        else:
            # 灰度图
            return np.array([
                np.mean(frame) / 255.0,
                np.std(frame) / 255.0,
                np.percentile(frame, 25) / 255.0,
                np.percentile(frame, 75) / 255.0
            ])


class OpticalFlowCognitiveSystem:
    """
    光流场计算
    完全基于OpenCV或NumPy，不依赖深度学习
    """
    
    def __init__(self):
        self.prev_gray = None
        self.method = "farneback" if HAS_CV2 else "simple"
        
    def compute(self, frame: np.ndarray) -> np.ndarray:
        """
        计算光流
        """
        if len(frame.shape) == 3:
            gray = np.mean(frame, axis=2).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return np.zeros((32, 32, 2))
        
        if HAS_CV2:
            try:
                # Farneback光流
                flow = cv2.calcOpticalFlowFarneback(
                    self.prev_gray, gray, None,
                    0.5, 3, 15, 3, 5, 1.2, 0
                )
            except Exception:
                # 简单的帧差
                flow = self._simple_flow(gray)
        else:
            flow = self._simple_flow(gray)
        
        self.prev_gray = gray
        
        # 降采样到固定大小
        if flow.shape[0] != 32 or flow.shape[1] != 32:
            flow = self._resize_flow(flow, (32, 32))
        
        return flow
    
    def _simple_flow(self, gray: np.ndarray) -> np.ndarray:
        """简单的帧差作为光流的近似"""
        flow = np.zeros((gray.shape[0], gray.shape[1], 2))
        
        # 计算帧差
        diff = gray.astype(float) - self.prev_gray.astype(float)
        
        # 近似光流（简化版）
        flow[:, :, 0] = diff * 0.1  # x方向
        flow[:, :, 1] = diff * 0.1  # y方向
        
        return flow
    
    def _resize_flow(self, flow: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """调整光流大小"""
        if HAS_CV2:
            return cv2.resize(flow, target_size)
        else:
            # 简单的下采样
            h, w = flow.shape[:2]
            th, tw = target_size
            scale_h, scale_w = h // th, w // tw
            
            resized = np.zeros((th, tw, 2))
            for i in range(th):
                for j in range(tw):
                    resized[i, j] = np.mean(
                        flow[i*scale_h:(i+1)*scale_h, j*scale_w:(j+1)*scale_w],
                        axis=(0, 1)
                    )
            return resized


class LightweightKnowledgeBase:
    """
    轻量级知识库
    不用数据库，用字典 + 向量索引
    """
    
    def __init__(self, max_entries: int = 1000, dimension: int = 256):
        self.vectors = np.zeros((0, dimension))  # 存储特征向量
        self.labels = []  # 存储标签
        self.metadata = []  # 存储元数据
        self.max_entries = max_entries
        self.dimension = dimension
    
    def add(self, vector: np.ndarray, label: str, metadata: Optional[Dict] = None):
        """
        添加知识
        """
        # 确保向量维度正确
        if len(vector) != self.dimension:
            # 填充或截断
            if len(vector) < self.dimension:
                padded = np.zeros(self.dimension)
                padded[:len(vector)] = vector
                vector = padded
            else:
                vector = vector[:self.dimension]
        
        if len(self.vectors) >= self.max_entries:
            # 移除最旧的
            self.vectors = self.vectors[1:]
            self.labels.pop(0)
            if self.metadata:
                self.metadata.pop(0)
        
        self.vectors = np.vstack([self.vectors, vector.reshape(1, -1)])
        self.labels.append(label)
        if metadata is not None:
            self.metadata.append(metadata)
    
    def query(self, vector: np.ndarray, k: int = 3) -> List[Tuple[str, float, Dict]]:
        """
        查询最相似的知识
        """
        if len(self.vectors) == 0:
            return []
        
        # 确保向量维度正确
        if len(vector) != self.dimension:
            if len(vector) < self.dimension:
                padded = np.zeros(self.dimension)
                padded[:len(vector)] = vector
                vector = padded
            else:
                vector = vector[:self.dimension]
        
        # 计算余弦相似度
        norms = np.linalg.norm(self.vectors, axis=1)
        vec_norm = np.linalg.norm(vector)
        
        if norms.max() == 0 or vec_norm == 0:
            similarities = np.zeros(len(self.vectors))
        else:
            similarities = np.dot(self.vectors, vector) / (norms * vec_norm + 1e-8)
        
        # 获取Top-K索引
        top_indices = np.argsort(similarities)[::-1][:k]
        
        results = []
        for idx in top_indices:
            meta = self.metadata[idx] if idx < len(self.metadata) else {}
            results.append((self.labels[idx], similarities[idx], meta))
        
        return results
    
    def get_statistics(self) -> Dict:
        """获取知识库统计"""
        return {
            'total_entries': len(self.labels),
            'dimension': self.dimension,
            'max_entries': self.max_entries,
            'unique_labels': len(set(self.labels))
        }


class OnlineLearner:
    """
    在线学习器
    不用反向传播，用增量学习和Hebbian学习
    """
    
    def __init__(self, input_dim: int = 256, output_dim: int = 64, hidden_dim: int = 128):
        # 两层网络
        self.weights1 = np.random.randn(hidden_dim, input_dim) * 0.01
        self.weights2 = np.random.randn(output_dim, hidden_dim) * 0.01
        
        self.bias1 = np.zeros(hidden_dim)
        self.bias2 = np.zeros(output_dim)
        
        self.learning_rate = 0.001
        self.momentum = 0.9
        
        # 动量缓存
        self.velocity1 = np.zeros_like(self.weights1)
        self.velocity2 = np.zeros_like(self.weights2)
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
    
    def update(self, state: np.ndarray, reward: float = 0.0):
        """
        在线更新 - 结合Hebbian学习和奖励调制
        """
        # 准备输入
        x = state.flatten()[:self.input_dim]
        
        # 前向传播
        h = np.tanh(np.dot(self.weights1, x) + self.bias1)
        y = np.tanh(np.dot(self.weights2, h) + self.bias2)
        
        # Hebbian学习：活跃的连接增强
        delta_w1 = self.learning_rate * np.outer(h * (1 - h**2), x)
        delta_w2 = self.learning_rate * np.outer(y * (1 - y**2), h)
        
        # 奖励调制
        if reward != 0:
            delta_w1 *= (1 + reward)
            delta_w2 *= (1 + reward)
        
        # 动量更新
        self.velocity1 = self.momentum * self.velocity1 + delta_w1
        self.velocity2 = self.momentum * self.velocity2 + delta_w2
        
        self.weights1 += self.velocity1
        self.weights2 += self.velocity2
        
        # 归一化防止梯度爆炸
        norm1 = np.linalg.norm(self.weights1)
        norm2 = np.linalg.norm(self.weights2)
        if norm1 > 10:
            self.weights1 /= norm1 / 10
        if norm2 > 10:
            self.weights2 /= norm2 / 10
    
    def predict(self, input_vector: np.ndarray) -> np.ndarray:
        """预测"""
        x = input_vector.flatten()[:self.input_dim]
        
        # 前向传播
        h = np.tanh(np.dot(self.weights1, x) + self.bias1)
        y = np.tanh(np.dot(self.weights2, h) + self.bias2)
        
        return y
    
    def get_statistics(self) -> Dict:
        """获取学习器统计"""
        return {
            'weight1_norm': float(np.linalg.norm(self.weights1)),
            'weight2_norm': float(np.linalg.norm(self.weights2)),
            'total_parameters': self.weights1.size + self.weights2.size + 
                              self.bias1.size + self.bias2.size
        }


class SyntheticDataGenerator:
    """
    合成数据生成器
    不依赖真实数据，自己生成训练数据
    """
    
    def __init__(self, img_width: int = 256, img_height: int = 256):
        self.basic_shapes = ['circle', 'square', 'triangle', 'rectangle']
        self.basic_colors = ['red', 'green', 'blue', 'yellow', 'white', 'black']
        self.motions = ['static', 'left', 'right', 'up', 'down', 'rotate']
        
        self.img_width = img_width
        self.img_height = img_height
        
        # 运动状态
        self.current_pos = (img_width // 2, img_height // 2)
        self.current_velocity = (0, 0)
    
    def generate_frame(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """
        生成一帧合成图像
        """
        if seed is not None:
            np.random.seed(seed)
        
        # 创建空白图像
        frame = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
        
        # 随机背景
        bg_color = np.random.randint(0, 50, 3)
        frame[:, :] = bg_color
        
        # 随机选择物体
        shape = np.random.choice(self.basic_shapes)
        color = np.random.choice(self.basic_colors)
        
        # 更新位置（如果有速度）
        if self.current_velocity != (0, 0):
            self.current_pos = (
                np.clip(self.current_pos[0] + self.current_velocity[0], 50, self.img_width - 50),
                np.clip(self.current_pos[1] + self.current_velocity[1], 50, self.img_height - 50)
            )
        else:
            # 随机位置
            x = np.random.randint(50, self.img_width - 50)
            y = np.random.randint(50, self.img_height - 50)
            self.current_pos = (x, y)
        
        x, y = self.current_pos
        size = np.random.randint(30, 80)
        
        # 绘制物体
        self._draw_shape(frame, shape, color, x, y, size)
        
        # 生成标签
        label = {
            'shape': shape,
            'color': color,
            'position': (x, y),
            'size': size,
            'velocity': self.current_velocity
        }
        
        return frame, label
    
    def _draw_shape(self, frame, shape, color, x, y, size):
        """绘制基本形状 - 使用NumPy"""
        color_bgr = self._color_to_bgr(color)
        
        # 创建网格
        h, w = frame.shape[:2]
        xx, yy = np.meshgrid(np.arange(w), np.arange(h))
        
        if shape == 'circle':
            # 圆
            mask = ((xx - x)**2 + (yy - y)**2) <= (size//2)**2
        elif shape == 'square':
            # 正方形
            mask = (np.abs(xx - x) <= size//2) & (np.abs(yy - y) <= size//2)
        elif shape == 'triangle':
            # 三角形
            mask = self._triangle_mask(xx, yy, x, y, size)
        elif shape == 'rectangle':
            # 矩形
            mask = (np.abs(xx - x) <= size//2) & (np.abs(yy - y) <= size//3)
        else:
            mask = np.zeros((h, w), dtype=bool)
        
        # 应用颜色
        frame[mask] = color_bgr
    
    def _triangle_mask(self, xx, yy, x, y, size):
        """生成三角形掩码"""
        # 简单的三角形实现
        half_size = size // 2
        mask = np.zeros_like(xx, dtype=bool)
        
        for yi in range(max(0, y - half_size), min(yy.shape[0], y + half_size)):
            dx = int(half_size * (1 - abs(yi - y) / half_size))
            if dx > 0:
                mask[yi, max(0, x - dx):min(xx.shape[1], x + dx)] = True
        
        return mask
    
    def _color_to_bgr(self, color_name: str) -> Tuple:
        """颜色名称转BGR"""
        colors = {
            'red': (0, 0, 255),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'yellow': (0, 255, 255),
            'white': (255, 255, 255),
            'black': (0, 0, 0)
        }
        return colors.get(color_name, (255, 255, 255))
    
    def generate_sequence(self, num_frames: int = 10, 
                        motion_type: Optional[str] = None) -> List[Tuple[np.ndarray, Dict]]:
        """
        生成连续序列
        """
        if motion_type is not None:
            self._set_motion(motion_type)
        
        sequence = []
        for i in range(num_frames):
            frame, label = self.generate_frame()
            sequence.append((frame, label))
        
        return sequence
    
    def _set_motion(self, motion_type: str):
        """设置运动类型"""
        speed = 5
        if motion_type == 'left':
            self.current_velocity = (-speed, 0)
        elif motion_type == 'right':
            self.current_velocity = (speed, 0)
        elif motion_type == 'up':
            self.current_velocity = (0, -speed)
        elif motion_type == 'down':
            self.current_velocity = (0, speed)
        else:
            self.current_velocity = (0, 0)


class SelfSupervisedTrainer:
    """.. deprecated:: P361
        此 numpy 实现已迁移到 PyTorch 版本：
        `src/common/L4_0_engines/training/whole_brain/whole_brain_self_supervised_mixin.py`
        请使用 WholeBrainSelfSupervisedMixin。
        本类仅作为算法参考保留，不要再使用。
    """
    """
    自监督训练器
    用合成数据训练，不需要标注
    """
    
    def __init__(self, system: 'LightweightCognitiveSystem'):
        self.system = system
        self.data_gen = SyntheticDataGenerator()
        
        # 历史记录
        self.prev_features = None
        self.prev_state = None
        
        # 统计
        self.loss_history = []
        self.step_count = 0
    
    def train(self, steps: int = 1000, verbose: bool = True):
        """
        自监督训练
        """
        if verbose:
            print(f"开始自监督训练，共 {steps} 步")
        
        for step in range(steps):
            # 1. 生成合成数据
            frame, label = self.data_gen.generate_frame()
            
            # 2. 处理
            result = self.system.process(frame)
            
            # 3. 计算自监督损失
            loss = self._compute_self_supervised_loss(result)
            self.loss_history.append(loss)
            
            # 4. 更新学习器（奖励与损失成反比）
            reward = 1.0 / (1.0 + loss)
            self.system.learner.update(result.state, reward=reward)
            
            # 5. 添加到知识库
            self.system.knowledge.add(
                result.features, 
                f"{label['shape']}_{label['color']}",
                label
            )
            
            self.step_count += 1
            
            if verbose and step % max(1, steps // 10) == 0:
                avg_loss = np.mean(self.loss_history[-100:]) if len(self.loss_history) > 0 else 0
                print(f"Step {step}: loss={loss:.4f}, avg_loss={avg_loss:.4f}")
        
        if verbose:
            print("训练完成")
    
    def _compute_self_supervised_loss(self, result: ProcessingResult) -> float:
        """
        自监督损失
        不依赖标签，用一致性损失
        """
        features = result.features
        flow = result.flow
        state = result.state
        
        loss = 0.0
        
        # 1. 时间一致性损失：相邻帧的特征应该相似
        if self.prev_features is not None:
            temporal_loss = np.linalg.norm(features - self.prev_features)
            loss += temporal_loss
        
        # 2. 运动一致性：有运动时特征应该变化
        if flow is not None:
            motion_magnitude = np.mean(np.abs(flow))
            # 有运动时应该有特征变化
            if self.prev_features is not None:
                feature_change = np.linalg.norm(features - self.prev_features)
                motion_loss = abs(feature_change - motion_magnitude * 10)
                loss += motion_loss * 0.1
        
        # 3. 状态稳定性：状态不应该突变
        if self.prev_state is not None and state is not None:
            state_change = np.linalg.norm(state.flatten() - self.prev_state.flatten())
            state_loss = min(state_change, 10.0)  # 限制损失
            loss += state_loss * 0.01
        
        self.prev_features = features
        self.prev_state = state
        
        return loss


class LightweightCognitiveSystem(BaseModule):
    """
    轻量级认知系统
    从零构建，不需要任何预训练模型
    全部基于数学原理和合成数据
    
    整合到天道系统中，作为现有系统的轻量级替代方案
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化轻量级认知系统
        
        Args:
            config: 可选配置字典
        """
        super().__init__(name='LightweightCognitiveSystem')
        self.config = config or {}
        
        # 1. 视觉特征提取（不用CNN，用传统CV）
        self.vision = TraditionalVision()
        
        # 2. 运动感知（光流场）
        self.motion = OpticalFlowCognitiveSystem()
        
        # 3. 知识存储（轻量级向量数据库）
        kb_dim = self.config.get('kb_dimension', 256)
        max_entries = self.config.get('max_kb_entries', 1000)
        self.knowledge = LightweightKnowledgeBase(max_entries=max_entries, dimension=kb_dim)
        
        # 4. 认知状态（小规模张量）
        state_shape = self.config.get('state_shape', (4, 32, 32, 32))
        self.cognitive_state = np.zeros(state_shape, dtype=np.float32)
        
        # 5. 学习器（在线学习，不用反向传播）
        input_dim = self.config.get('input_dim', 256)
        output_dim = self.config.get('output_dim', 64)
        self.learner = OnlineLearner(input_dim=input_dim, output_dim=output_dim)
        
        # 6. 自监督数据生成器
        self.data_generator = SyntheticDataGenerator()
        
        # 7. 训练器
        self.trainer = SelfSupervisedTrainer(self)
        
        # 统计
        self.frame_count = 0
        self.processing_times = []
    
    def process(self, frame: np.ndarray) -> ProcessingResult:
        """
        处理一帧
        不需要任何预训练模型
        """
        start_time = time.time()
        
        # 1. 传统视觉特征
        features = self.vision.extract(frame)
        
        # 2. 运动特征
        flow = self.motion.compute(frame)
        
        # 3. 查询知识库
        knowledge = self.knowledge.query(features)
        
        # 4. 更新认知状态
        self.cognitive_state = self._update_state(
            self.cognitive_state, features, flow, knowledge
        )
        
        # 5. 在线学习（推理时也可以继续学习）
        # 使用特征的新颖性作为奖励信号
        novelty = self._compute_novelty(features, knowledge)
        self.learner.update(self.cognitive_state, reward=novelty)
        
        elapsed_ms = (time.time() - start_time) * 1000
        self.processing_times.append(elapsed_ms)
        self.frame_count += 1
        
        return ProcessingResult(
            features=features,
            flow=flow,
            knowledge=knowledge,
            state=self.cognitive_state.copy(),
            processing_time_ms=elapsed_ms
        )
    
    def _update_state(self, state: np.ndarray, features: np.ndarray, 
                     flow: Optional[np.ndarray], 
                     knowledge: List[Tuple]) -> np.ndarray:
        """简单的状态更新（指数滑动平均）"""
        new_state = state * 0.9
        
        # 将特征写入状态
        flat_features = features.flatten()
        state_size = state.size
        
        # 确保不越界
        copy_size = min(len(flat_features), state_size // 4)
        new_state.flat[:copy_size] += flat_features[:copy_size] * 0.1
        
        # 将运动信息写入状态
        if flow is not None:
            flat_flow = flow.flatten()
            flow_start = state_size // 4
            flow_size = min(len(flat_flow), state_size // 4)
            new_state.flat[flow_start:flow_start + flow_size] += flat_flow[:flow_size] * 0.1
        
        return new_state
    
    def _compute_novelty(self, features: np.ndarray, 
                        knowledge: List[Tuple[str, float, Dict]]) -> float:
        """计算特征的新颖性"""
        if not knowledge:
            return 1.0
        
        # 最相似的相似度越高，新颖性越低
        top_similarity = knowledge[0][1]
        novelty = 1.0 - top_similarity
        
        return max(0.0, novelty)
    
    def train_self_supervised(self, steps: int = 1000, verbose: bool = True):
        """自监督训练"""
        self.trainer.train(steps=steps, verbose=verbose)
    
    def get_statistics(self) -> Dict:
        """获取系统统计信息"""
        avg_time = np.mean(self.processing_times) if self.processing_times else 0
        
        return {
            'frame_count': self.frame_count,
            'avg_processing_time_ms': float(avg_time),
            'cognitive_state_shape': self.cognitive_state.shape,
            'knowledge': self.knowledge.get_statistics(),
            'learner': self.learner.get_statistics(),
            'training_steps': self.trainer.step_count,
            'has_cv2': HAS_CV2
        }


# 测试函数
def test_lightweight_system():
    """测试轻量级认知系统"""
    print("=" * 60)
    print("测试轻量级认知系统")
    print("=" * 60)
    
    # 创建系统
    system = LightweightCognitiveSystem()
    
    # 自监督训练
    print("\n开始自监督训练...")
    system.train_self_supervised(steps=500, verbose=True)
    
    # 测试
    print("\n" + "=" * 60)
    print("测试系统")
    print("=" * 60)
    
    data_gen = SyntheticDataGenerator()
    
    for i in range(5):
        # 生成测试帧
        frame, label = data_gen.generate_frame()
        
        # 处理
        result = system.process(frame)
        
        # 输出
        print(f"\n测试 {i+1}:")
        print(f"  实际: {label['shape']} {label['color']}")
        print(f"  特征维度: {result.features.shape}")
        if result.flow is not None:
            print(f"  运动幅度: {np.mean(np.abs(result.flow)):.4f}")
        print(f"  处理时间: {result.processing_time_ms:.2f}ms")
        
        # 查询知识库
        if result.knowledge:
            top_match = result.knowledge[0]
            print(f"  最相似: {top_match[0]} (相似度={top_match[1]:.2f})")
    
    # 统计
    print("\n" + "=" * 60)
    print("系统统计")
    print("=" * 60)
    stats = system.get_statistics()
    for key, val in stats.items():
        if isinstance(val, dict):
            print(f"  {key}:")
            for sub_key, sub_val in val.items():
                print(f"    {sub_key}: {sub_val}")
        else:
            print(f"  {key}: {val}")
    
    print("\n✅ 测试完成!")
    return system


if __name__ == "__main__":
    test_lightweight_system()
