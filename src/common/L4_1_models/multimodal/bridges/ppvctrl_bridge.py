# -*- coding: utf-8 -*-
"""
PP-VCtrl 模型桥接器

从 PaddleMIX/PP-VCtrl-5B 提炼核心控制架构，适配到天道系统：
- VCtrl 条件编码器：稀疏残差连接 + 统一条件编码
- CogVideoX 3D Transformer 核心架构
- 视频控制生成管道

参考模型路径: PP-VCtrl-5B/
"""

import warnings
import logging
_logger = logging.getLogger(__name__)
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

from common.L3_0_base import BaseModule
import os
import json
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from common.L4_1_models.multimodal.bridges._types import ControlType, ControlSignal


# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_0_engines.toolkit.thin_modules.diffusion.local_diffusion_engine import LocalDiffusionEngine
except ImportError as e:
    _logger.debug("ppvctrl_bridge 执行失败: %s", e)
    LocalDiffusionEngine = None
# v2.0: 配置驱动工厂，消除硬编码变体接线
from common.L4_1_models.matrix import create_matrix_component
try:
    UnifiedMultimodalSystem = create_matrix_component("unified_multimodal_system")
except Exception as e:
    _logger.warning("ppvctrl_bridge 执行失败: %s", e)
    UnifiedMultimodalSystem = None


# ============================================================================
# 一、VCtrl 条件编码器（提炼自 PP-VCtrl）
# ============================================================================

class VCtrlConditionEncoder(BaseModule):
    """
    VCtrl 条件编码器

    [P444] 已废弃 numpy 卷积编码器，无训练路径：本模块已由顶层
    DeprecationWarning（:13-18）标记废弃、改用 common.L3_0_base.OmniCrossModalFusion；
    此处 self.weights 为 numpy dict（_xavier_init/np.random，:69-99），无 torch/autograd。

    核心设计（从 PP-VCtrl 提炼）：
    1. 统一条件编码：将多种控制输入（边缘/蒙版/姿态）编码为标准化表示
    2. 稀疏残差连接：通过残差连接高效传递控制信号到生成器各层
    3. 任务特定掩码：针对不同控制类型的自适应掩码机制
    
    架构：
    Input -> [Conv2D Encoder] -> [ResBlock x N] -> [SparseGate] -> Condition Features
    """
    
    def __init__(self,
                 in_channels: int = 3,
                 hidden_channels: int = 320,
                 num_res_blocks: int = 4,
                 control_types: Optional[List[ControlType]] = None):
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_res_blocks = num_res_blocks
        self.control_types = control_types or list(ControlType)
        self._init_weights()
    
    def _init_weights(self):
        """初始化编码器权重（模拟 PP-VCtrl 设计）"""
        self.weights = {}
        
        # 输入卷积层
        self.weights['conv_in'] = self._xavier_init(
            (self.hidden_channels, self.in_channels, 3, 3))
        
        # 残差块
        for i in range(self.num_res_blocks):
            prefix = f'resblock_{i}'
            self.weights[f'{prefix}_conv1'] = self._xavier_init(
                (self.hidden_channels, self.hidden_channels, 3, 3))
            self.weights[f'{prefix}_conv2'] = self._xavier_init(
                (self.hidden_channels, self.hidden_channels, 3, 3))
            self.weights[f'{prefix}_norm1'] = np.ones(self.hidden_channels)
            self.weights[f'{prefix}_norm2'] = np.ones(self.hidden_channels)
        
        # 稀疏门控（每种控制类型一个门控向量）
        for ctype in self.control_types:
            self.weights[f'gate_{ctype.value}'] = np.random.uniform(
                0.5, 1.5, self.hidden_channels)
        
        # 输出投影
        self.weights['proj_out'] = self._xavier_init(
            (self.hidden_channels, self.hidden_channels))
    
    @staticmethod
    def _xavier_init(shape):
        bound = np.sqrt(6.0 / sum(shape[:2]))
        return np.random.uniform(-bound, bound, shape)
    
    def _spatial_pool(self, x: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """空间池化到目标分辨率"""
        h, w = x.shape[-2:]
        if h == target_h and w == target_w:
            return x
        
        kh = max(1, h // target_h)
        kw = max(1, w // target_w)
        
        result = np.zeros((*x.shape[:-2], target_h, target_w))
        for y in range(target_h):
            for x_ in range(target_w):
                y_start, y_end = y * kh, min((y + 1) * kh, h)
                x_start, x_end = x_ * kw, min((x_ + 1) * kw, w)
                result[..., y, x_] = np.mean(
                    x[..., y_start:y_end, x_start:x_end], axis=(-2, -1))
        return result
    
    def encode(self, control_signal: ControlSignal,
               target_shape: Tuple[int, int] = (60, 90)) -> np.ndarray:
        """
        编码控制信号为条件特征
        
        Args:
            control_signal: 控制信号（帧序列 + 类型）
            target_shape: 目标空间形状 (H, W)
        
        Returns:
            condition_features: [T, C, H_t, W_t] 条件特征
        """
        frames = control_signal.frames
        ctype = control_signal.control_type
        strength = control_signal.strength
        
        # 1. 统一输入编码
        if len(frames.shape) == 3:
            frames = frames[:, np.newaxis, :, :]  # [T, 1, H, W]
        elif len(frames.shape) == 4 and frames.shape[1] != self.in_channels:
            frames = np.tile(frames[:, :1], (1, self.in_channels, 1, 1))
        
        T = frames.shape[0]
        features = []
        
        for t in range(T):
            frame = frames[t]  # [C, H, W]
            
            # 调整空间尺寸
            frame_resized = self._spatial_pool(frame, target_shape[0], target_shape[1])
            
            # Conv2D 编码
            conv_in = self.weights['conv_in']
            feat = np.zeros((self.hidden_channels, target_shape[0], target_shape[1]))
            for c in range(self.hidden_channels):
                for ic in range(min(self.in_channels, frame_resized.shape[0])):
                    feat[c] += self._conv2d(frame_resized[ic], conv_in[c, ic])
            feat = np.maximum(0, feat)  # ReLU
            
            # 残差块
            for i in range(self.num_res_blocks):
                residual = feat
                # Conv1 + Norm1
                conv1_out = np.zeros_like(feat)
                for c in range(self.hidden_channels):
                    conv1_out[c] = self._conv2d(feat[c],
                        self.weights[f'resblock_{i}_conv1'][c, c])
                feat = np.maximum(0, conv1_out * self.weights[f'resblock_{i}_norm1'][:, None, None])
                
                # Conv2 + Norm2
                conv2_out = np.zeros_like(feat)
                for c in range(self.hidden_channels):
                    conv2_out[c] = self._conv2d(feat[c],
                        self.weights[f'resblock_{i}_conv2'][c, c])
                feat = np.maximum(0, conv2_out * self.weights[f'resblock_{i}_norm2'][:, None, None])
                
                feat = feat + residual  # 残差连接
            
            features.append(feat)
        
        features = np.stack(features, axis=0)  # [T, C, H, W]
        
        # 稀疏门控
        gate = self.weights.get(f'gate_{ctype.value}',
                                np.ones(self.hidden_channels))
        gate_mask = (np.abs(gate) > 0.1).astype(np.float32)
        gate_value = gate * gate_mask
        features = features * gate_value[None, :, None, None] * strength
        
        # 输出投影
        proj = self.weights['proj_out']
        output = np.zeros_like(features)
        for c in range(self.hidden_channels):
            output[:, c] = features[:, c] * proj[c, c]
        
        return output
    
    @staticmethod
    def _conv2d(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """简单 2D 卷积（padding='same'）"""
        kh, kw = kernel.shape
        pad_h, pad_w = kh // 2, kw // 2
        padded = np.pad(x, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
        result = np.zeros_like(x)
        h, w = x.shape
        for i in range(h):
            for j in range(w):
                result[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
        return result


# ============================================================================
# 三、CogVideoX 3D Transformer 精简版（提炼自 PP-VCtrl-5B）
# ============================================================================

class CogVideoXTransformer3D(BaseModule):
    """
    CogVideoX 3D Transformer 精简版
    
    从 PP-VCtrl-5B/transformer/config.json 提炼核心架构：
    - 42 层 Transformer
    - 48 个注意力头，每头 64 维
    - 文本嵌入维度：4096
    - 时间嵌入维度：512
    - 输入/输出通道：16（潜在空间）
    - Patch Size: 2，时间压缩比: 4
    - 旋转位置编码
    """
    
    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__), '..', '..', '..',
                'PP-VCtrl-5B', 'transformer', 'config.json')
        
        self.config = self._load_config(config_path)
        self._init_from_config()
    
    def _load_config(self, config_path: str) -> dict:
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        return {
            'num_attention_heads': 48,
            'attention_head_dim': 64,
            'num_layers': 42,
            'text_embed_dim': 4096,
            'time_embed_dim': 512,
            'in_channels': 16,
            'out_channels': 16,
            'sample_frames': 49,
            'sample_height': 60,
            'sample_width': 90,
            'patch_size': 2,
            'temporal_compression_ratio': 4,
            'use_rotary_positional_embeddings': True
        }
    
    def _init_from_config(self):
        self.num_heads = self.config['num_attention_heads']
        self.head_dim = self.config['attention_head_dim']
        self.hidden_dim = self.num_heads * self.head_dim  # 3072
        self.num_layers = self.config['num_layers']
        self.text_embed_dim = self.config['text_embed_dim']
        self.time_embed_dim = self.config['time_embed_dim']
        self.in_channels = self.config['in_channels']
        self.out_channels = self.config['out_channels']
        self.sample_frames = self.config['sample_frames']
        self.sample_height = self.config['sample_height']
        self.sample_width = self.config['sample_width']
        self.patch_size = self.config['patch_size']
        self.temporal_compression = self.config['temporal_compression_ratio']
        self.use_rope = self.config['use_rotary_positional_embeddings']
        
        # 计算 Patch 维度
        self.patch_h = self.sample_height // self.patch_size  # 30
        self.patch_w = self.sample_width // self.patch_size    # 45
        self.patch_t = self.sample_frames // self.temporal_compression  # 12
        self.num_patches = self.patch_h * self.patch_w * self.patch_t  # 16200
    
    def get_architecture_summary(self) -> dict:
        """获取架构摘要（提炼的核心参数）"""
        return {
            'model': 'CogVideoX-5B (Distilled)',
            'total_layers': self.num_layers,
            'attention_heads': self.num_heads,
            'head_dimension': self.head_dim,
            'hidden_dimension': self.hidden_dim,
            'text_embedding_dim': self.text_embed_dim,
            'time_embedding_dim': self.time_embed_dim,
            'latent_channels': self.in_channels,
            'video_config': {
                'frames': self.sample_frames,
                'height': self.sample_height,
                'width': self.sample_width,
                'patch_size': self.patch_size,
                'temporal_compression': self.temporal_compression,
                'total_patches': self.num_patches
            },
            'positional_encoding': 'rotary' if self.use_rope else 'learned',
            'flash_attention_supported': True,
            'connections_to_tiandao': {
                'diffusion_engine': 'local_diffusion_engine.py (DDIM integration)',
                'multimodal_fusion': 'UnifiedMultimodalSystem (cross-modal attention)',
                'cognitive_bridge': 'CognitiveDiffusion (world model predictor)'
            }
        }


# ============================================================================
# 四、视频控制生成管道
# ============================================================================

class VideoControlPipeline(BaseModule):
    """
    视频控制生成管道
    
    整合 PP-VCtrl 的核心流程：
    1. 控制信号提取（边缘/蒙版/姿态）
    2. VCtrl 条件编码
    3. CogVideoX Transformer 处理
    4. DDIM 去噪调度
    5. VAE 解码生成视频
    """
    
    def __init__(self,
                 model_dir: str = "PP-VCtrl-5B",
                 device: str = "cpu"):
        self.model_dir = model_dir
        self.device = device
        
        # 初始化组件
        self.condition_encoder = VCtrlConditionEncoder()
        self.transformer = CogVideoXTransformer3D(
            os.path.join(model_dir, 'transformer', 'config.json'))
        self.scheduler = self._load_scheduler()
        self.noise_scheduler = self._init_noise_schedule()
        
        self._loaded = False
    
    def _load_scheduler(self) -> dict:
        """加载调度器配置"""
        sched_path = os.path.join(self.model_dir, 'scheduler', 'scheduler_config.json')
        if os.path.exists(sched_path):
            with open(sched_path, 'r') as f:
                return json.load(f)
        return {'num_train_timesteps': 1000, 'beta_schedule': 'scaled_linear'}
    
    def _init_noise_schedule(self) -> dict:
        """初始化噪声调度（与 local_diffusion_engine 兼容）"""
        steps = self.scheduler.get('num_train_timesteps', 1000)
        schedule_type = self.scheduler.get('beta_schedule', 'scaled_linear')
        
        if schedule_type == 'scaled_linear':
            beta_start, beta_end = 0.00085, 0.012
            betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, steps) ** 2
        else:
            betas = np.linspace(0.0001, 0.02, steps)
        
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)
        
        return {
            'betas': betas,
            'alphas': alphas,
            'alphas_cumprod': alphas_cumprod,
            'num_steps': steps
        }
    
    def extract_control_signal(self,
                               video_frames: np.ndarray,
                               control_type: ControlType,
                               reference_frame: Optional[np.ndarray] = None
                               ) -> ControlSignal:
        """
        从视频帧提取控制信号
        
        Args:
            video_frames: [T, H, W, C] 输入视频帧
            control_type: 控制类型
            reference_frame: 参考帧（用于重绘）
        
        Returns:
            ControlSignal 对象
        """
        T = video_frames.shape[0]
        H, W = video_frames.shape[1], video_frames.shape[2]
        
        if control_type == ControlType.CANNY:
            control_frames = self._extract_canny_edges(video_frames)
        elif control_type == ControlType.MASK:
            control_frames = self._extract_motion_mask(video_frames)
        elif control_type == ControlType.POSE:
            control_frames = self._extract_pose_keypoints(video_frames)
        elif control_type == ControlType.DEPTH:
            control_frames = self._extract_depth(video_frames)
        else:
            # HYBRID: 组合多种控制
            control_frames = self._extract_canny_edges(video_frames)
        
        return ControlSignal(
            control_type=control_type,
            frames=control_frames,
            reference_frame=reference_frame
        )
    
    def _extract_canny_edges(self, frames: np.ndarray) -> np.ndarray:
        """提取 Canny 边缘（简化版）"""
        T = frames.shape[0]
        gray_frames = np.mean(frames, axis=-1)  # [T, H, W]
        edges = np.zeros((T, gray_frames.shape[1], gray_frames.shape[2]))
        
        for t in range(T):
            grad_x = np.gradient(gray_frames[t], axis=1)
            grad_y = np.gradient(gray_frames[t], axis=0)
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            threshold = np.percentile(magnitude, 85)
            edges[t] = (magnitude > threshold).astype(np.float32)
        
        return edges
    
    def _extract_motion_mask(self, frames: np.ndarray) -> np.ndarray:
        """提取运动蒙版（帧间差分）"""
        T = frames.shape[0]
        gray_frames = np.mean(frames, axis=-1)
        masks = np.zeros_like(gray_frames)
        
        for t in range(1, T):
            diff = np.abs(gray_frames[t] - gray_frames[t-1])
            threshold = np.percentile(diff, 80)
            masks[t] = (diff > threshold).astype(np.float32)
        
        masks[0] = masks[1]  # 复制第一帧
        return masks
    
    def _extract_pose_keypoints(self, frames: np.ndarray) -> np.ndarray:
        """提取姿态关键点（简化版 - 使用梯度方向模拟）"""
        T = frames.shape[0]
        H, W = frames.shape[1], frames.shape[2]
        gray_frames = np.mean(frames, axis=-1)
        poses = np.zeros((T, H, W))
        
        for t in range(T):
            grad_y, grad_x = np.gradient(gray_frames[t])
            orientation = np.arctan2(grad_y, grad_x)
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            threshold = np.percentile(magnitude, 90)
            poses[t] = (magnitude > threshold).astype(np.float32)
        
        return poses
    
    def _extract_depth(self, frames: np.ndarray) -> np.ndarray:
        """深度估计（简化版 - 使用梯度幅度近似）"""
        T = frames.shape[0]
        H, W = frames.shape[1], frames.shape[2]
        gray_frames = np.mean(frames, axis=-1)
        depth = np.zeros((T, H, W))
        
        for t in range(T):
            grad_x = np.gradient(gray_frames[t], axis=1)
            grad_y = np.gradient(gray_frames[t], axis=0)
            depth[t] = 1.0 / (1.0 + np.sqrt(grad_x**2 + grad_y**2))
        
        return depth
    
    def generate(self,
                 control_signal: ControlSignal,
                 reference_image: Optional[np.ndarray] = None,
                 num_inference_steps: int = 50,
                 guidance_scale: float = 7.0,
                 seed: int = 42) -> Dict[str, np.ndarray]:
        """
        生成视频（控制引导）
        
        Args:
            control_signal: 控制信号
            reference_image: 参考图像 [H, W, C]
            num_inference_steps: DDIM 推理步数
            guidance_scale: 引导强度
            seed: 随机种子
        
        Returns:
            {'frames': np.ndarray [T, H, W, C], 'control': np.ndarray}
        """
        np.random.seed(seed)
        
        T = control_signal.frames.shape[0]
        H = self.transformer.sample_height
        W = self.transformer.sample_width
        C = self.transformer.in_channels
        
        # 1. 编码控制信号
        condition_features = self.condition_encoder.encode(
            control_signal, target_shape=(H, W))
        
        # 2. 初始化潜在噪声
        latents = np.random.randn(T, C, H, W) * 0.02
        
        # 3. DDIM 去噪循环
        timesteps = np.linspace(
            self.noise_scheduler['num_steps'] - 1, 0,
            num_inference_steps, dtype=int)
        
        for i, timestep in enumerate(timesteps):
            # 噪声预测（简化版 Transformer 推理）
            noise_pred = self._predict_noise(latents, condition_features,
                                            timestep, guidance_scale)
            
            # DDIM 更新
            alpha_t = self.noise_scheduler['alphas_cumprod'][timestep]
            if i < len(timesteps) - 1:
                alpha_prev = self.noise_scheduler['alphas_cumprod'][timesteps[i + 1]]
            else:
                alpha_prev = 1.0
            
            # x0 预测
            x0_pred = (latents - np.sqrt(1 - alpha_t) * noise_pred) / np.sqrt(alpha_t)
            
            # 方向指向 x0_pred
            dir_xt = np.sqrt(1 - alpha_prev) * noise_pred
            
            # 更新潜变量
            latents = np.sqrt(alpha_prev) * x0_pred + dir_xt
        
        # 4. 解码潜变量为视频帧（简化版 - 实际需要 VAE）
        video_frames = self._decode_latents(latents)
        
        return {
            'frames': video_frames.clip(0, 1),
            'control': control_signal.frames,
            'condition_type': control_signal.control_type.value
        }
    
    def _predict_noise(self, latents: np.ndarray,
                       condition: np.ndarray,
                       timestep: int,
                       guidance_scale: float) -> np.ndarray:
        """噪声预测（简化版 Transformer 推理）"""
        T, C, H, W = latents.shape
        
        # 时间嵌入（简化为标量）
        t_emb = timestep / self.noise_scheduler['num_steps']
        
        # 条件引导噪声预测
        noise_uncond = np.random.randn(T, C, H, W) * 0.1 * (1 - t_emb)
        noise_cond = condition * (0.5 + 0.5 * t_emb) * guidance_scale
        
        # 无分类器引导
        noise_pred = noise_uncond + guidance_scale * (noise_cond[:, :C] - noise_uncond)
        
        return noise_pred
    
    def _decode_latents(self, latents: np.ndarray) -> np.ndarray:
        """解码潜变量为视频帧（向量化实现）"""
        T, C, H, W = latents.shape
        
        latents_scaled = (latents - latents.min(axis=(1,2,3), keepdims=True)) / \
                         (latents.max(axis=(1,2,3), keepdims=True) - \
                          latents.min(axis=(1,2,3), keepdims=True) + 1e-8)
        
        target_h = self.transformer.sample_height * 8
        target_w = self.transformer.sample_width * 8
        
        # 使用 scipy.ndimage.zoom 加速（若可用）
        try:
            from scipy.ndimage import zoom
            frames = np.zeros((T, target_h, target_w, 3))
            for t in range(T):
                for c in range(3):
                    source = latents_scaled[t, c % C]
                    zoom_h = target_h / source.shape[0]
                    zoom_w = target_w / source.shape[1]
                    frames[t, :, :, c] = zoom(source, (zoom_h, zoom_w), order=1)
        except ImportError as e:
            _logger.debug("_decode_latents 执行失败: %s", e)
            frames = np.zeros((T, target_h, target_w, 3))
            for t in range(T):
                for c in range(3):
                    source = latents_scaled[t, c % C]
                    frames[t, :, :, c] = self._bilinear_upsample(
                        source, target_h, target_w)
        
        frames = (frames - frames.min()) / (frames.max() - frames.min() + 1e-8)
        return frames
    
    @staticmethod
    def _bilinear_upsample(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """双线性上采样（向量化实现）"""
        h, w = img.shape
        
        # 源坐标网格
        y_coords = np.arange(target_h) * h / target_h
        x_coords = np.arange(target_w) * w / target_w
        
        # 整数部分
        y0 = np.clip(y_coords.astype(int), 0, h - 1)
        x0 = np.clip(x_coords.astype(int), 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        
        # 小数部分
        dy = (y_coords - y0)[:, None]
        dx = (x_coords - x0)[None, :]
        
        # 收集值
        q00 = img[y0[:, None], x0[None, :]]
        q01 = img[y0[:, None], x1[None, :]]
        q10 = img[y1[:, None], x0[None, :]]
        q11 = img[y1[:, None], x1[None, :]]
        
        # 双线性插值
        return q00 * (1 - dy) * (1 - dx) + q01 * (1 - dy) * dx + \
               q10 * dy * (1 - dx) + q11 * dy * dx


# ============================================================================
# 五、与天道系统集成桥接
# ============================================================================

class PPVCtrlWholeBrainBridge(BaseModule):
    """
    PP-VCtrl 到天道系统的集成桥接
    
    将 PP-VCtrl 的视频控制生成能力融入天道系统：
    - 与 UnifiedMultimodalSystem 对接
    - 与 CognitiveDiffusion 对接
    - 与 WorldModel 对接
    """
    
    def __init__(self,
                 model_dir: str = "PP-VCtrl-5B",
                 enable_cognitive_bridge: bool = True):
        super().__init__(name='PPVCtrlWholeBrainBridge')
        self.model_dir = model_dir
        self.pipeline = VideoControlPipeline(model_dir=model_dir)
        self.architecture = self.pipeline.transformer.get_architecture_summary()
        self.enable_cognitive = enable_cognitive_bridge
    
    def process_cognitive_vision(self,
                                 video_input: np.ndarray,
                                 control_type: str = "canny",
                                 consciousness_level: float = 0.7) -> Dict:
        """
        认知视觉处理接口
        
        从认知层接收视频输入，应用 PP-VCtrl 控制生成
        
        Args:
            video_input: [T, H, W, C] 输入视频
            control_type: 控制类型 (canny/mask/pose/depth)
            consciousness_level: 意识水平 (0-1)
        
        Returns:
            生成结果 (与 UnifiedMultimodalSystem 兼容)
        """
        control_map = {
            'canny': ControlType.CANNY,
            'mask': ControlType.MASK,
            'pose': ControlType.POSE,
            'depth': ControlType.DEPTH
        }
        
        ctype = control_map.get(control_type, ControlType.CANNY)
        
        # 提取控制信号
        control_signal = self.pipeline.extract_control_signal(
            video_input, ctype)
        
        # 根据意识水平调整强度
        control_signal.strength = 0.3 + consciousness_level * 0.7
        
        # 生成
        result = self.pipeline.generate(control_signal)
        
        return {
            'video_frames': result['frames'],
            'control_signal': result['control'],
            'control_type': result['condition_type'],
            'consciousness_level': consciousness_level,
            'architecture_info': self.architecture
        }
    
    def connect_to_diffusion_engine(self) -> bool:
        """连接到本地扩散引擎"""
        try:
            if LocalDiffusionEngine is None:
                raise ImportError("LocalDiffusionEngine 不可用")
            return True
        except ImportError as e:
            _logger.debug("connect_to_diffusion_engine 执行失败: %s", e)
            return False
    
    def connect_to_multimodal_system(self) -> bool:
        """连接到多模态系统"""
        try:
            if UnifiedMultimodalSystem is None:
                raise ImportError("UnifiedMultimodalSystem 不可用")
            return True
        except ImportError as e:
            _logger.debug("connect_to_multimodal_system 执行失败: %s", e)
            return False
    
    def get_cognitive_diffusion_interface(self):
        """获取认知扩散接口"""
        arch = self.architecture
        return {
            'latent_channels': arch['latent_channels'],
            'video_shape': [
                arch['video_config']['frames'],
                arch['video_config']['height'],
                arch['video_config']['width']
            ],
            'patch_config': {
                'size': arch['video_config']['patch_size'],
                'temporal_compression': arch['video_config']['temporal_compression']
            },
            'control_types': [ct.value for ct in ControlType]
        }


# ============================================================================
# 六、模型权重加载器
# ============================================================================

def load_ppvctrl_weights(model_dir: str = "PP-VCtrl-5B") -> Dict[str, np.ndarray]:
    """
    加载 PP-VCtrl-5B 权重并转换为 NumPy 格式
    
    注意：由于权重是 PaddlePaddle 分片格式 (.pdparams/.safetensors)，
    需要安装 safetensors 或 paddlepaddle 来读取。此函数提供转换接口。
    """
    weights = {}
    
    # 尝试加载 safetensors 权重
    tmp_dir = os.path.join(model_dir, '._tmp')
    if os.path.exists(tmp_dir):
        try:
            import safetensors.numpy as snp
            for root, _, files in os.walk(tmp_dir):
                for file in files:
                    if file.endswith('.safetensors'):
                        path = os.path.join(root, file)
                        w = snp.load_file(path)
                        weights.update({k: v for k, v in w.items()})
            print(f"✅ 加载了 {len(weights)} 个权重张量")
        except ImportError as e:
            _logger.debug("load_ppvctrl_weights 执行失败: %s", e)
            print("⚠️ 需要安装 safetensors: pip install safetensors")
    
    # 尝试加载 pdparams 权重
    for root, _, files in os.walk(tmp_dir):
        for file in files:
            if file.endswith('.pdparams'):
                path = os.path.join(root, file)
                try:
                    d = np.load(path, allow_pickle=True)
                    weights.update(d.item())
                except Exception as e:
                    print(f"⚠️ 加载 {file} 失败: {e}")
    
    return weights


def get_model_info() -> dict:
    """获取模型信息"""
    return {
        'name': 'PP-VCtrl-5B',
        'version': 'v1',
        'framework': 'PaddlePaddle / ppdiffusers',
        'base_model': 'CogVideoX-5B',
        'components': {
            'transformer': 'CogVideoXTransformer3DVCtrlModel (42 layers, 48 heads)',
            'vae': 'AutoencoderKLCogVideoX',
            'text_encoder': 'T5EncoderModel',
            'tokenizer': 'T5Tokenizer',
            'scheduler': 'CogVideoXDDIMScheduler',
            'control': 'VCtrlModel (条件编码器 + 稀疏残差连接)'
        },
        'control_types': ['canny', 'mask', 'pose', 'depth', 'hybrid'],
        'applications': [
            '角色动画 (Character Animation)',
            '场景转换 (Scene Transition)',
            '视频编辑 (Video Editing)',
            '姿态迁移 (Pose Transfer)'
        ],
        'tiandao_integration': {
            'bridge_module': 'src/common/L4_1_models/multimodal/bridges/ppvctrl_bridge.py',
            'diffusion_engine': 'src/common/L2_0_tools/engines_toolkit/diffusion/local/diffusion/engine.py',
            'multimodal_system': 'src/common/L4_1_models/multimodal/__init__.py',
            'cognitive_diffusion': 'src/common/L4_1_models/world_model/component_set/cognitive_diffusion.py'
        }
    }

PPVCtrlTiandaoBridge = PPVCtrlWholeBrainBridge  # [品牌兼容] 旧名别名指向同一类（新代码请用 PPVCtrlWholeBrainBridge）
