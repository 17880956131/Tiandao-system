# -*- coding: utf-8 -*-
"""视频模型节点 — 管理第三方视频生成模型权重

P323: 用于MiniMax-H3等视频生成模型
功能：
1. 视频模型权重加载
2. 视频模型特有参数（分辨率/帧率/VAE等）
3. 与视觉/世界模型脑区对接
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .model_arch_tree_base import ModelArchTreeNode

_logger = logging.getLogger("VideoModelNode")


class VideoModelNode(ModelArchTreeNode):
    """视频模型节点 — 代表一个第三方视频生成模型

    如：MiniMax-H3、CogVideo、AnimateDiff等
    """

    def __init__(
        self,
        model_name: str,
        model_brand: str,
        model_generation: str,
        weights_path: Optional[str] = None,
        vae_path: Optional[str] = None,
        mapping_config: Optional[str] = None,
        hidden_dim: int = 1024,
        num_layers: int = 24,
        # 视频特有参数
        video_frames: int = 16,
        image_size: int = 256,
        frame_rate: int = 8,
        vae_scale_factor: int = 8,
    ):
        """初始化视频模型节点

        Args:
            model_name: 模型名称
            model_brand: 品牌
            model_generation: 世代
            weights_path: 权重文件路径
            vae_path: VAE权重路径
            mapping_config: 参数名映射配置
            hidden_dim: 模型hidden_dim
            num_layers: 层数
            video_frames: 视频帧数
            image_size: 图像大小
            frame_rate: 帧率
            vae_scale_factor: VAE缩放因子
        """
        super().__init__(
            model_name=model_name,
            model_brand=model_brand,
            model_generation=model_generation,
            model_modality="video",
            weights_path=weights_path,
            mapping_config=mapping_config,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.vae_path = Path(vae_path) if vae_path else None
        self.video_frames = video_frames
        self.image_size = image_size
        self.frame_rate = frame_rate
        self.vae_scale_factor = vae_scale_factor

        # VAE加载状态
        self.vae_loaded = False
        self.vae_state_dict: Optional[Dict[str, torch.Tensor]] = None

    def load_weights(self, target_model: torch.nn.Module, device: str = "cpu") -> bool:
        """加载视频模型权重到目标模型

        Args:
            target_model: 目标模型（世界模型/视频生成脑区）
            device: 设备

        Returns:
            是否加载成功
        """
        if self.weights_path is None:
            _logger.warning(f"模型 {self.model_name} 无权重路径")
            return False

        try:
            _logger.info(f"加载视频模型 {self.model_name} 权重: {self.weights_path}")
            # [2026-10-04] 实现原 TODO：GGUFWeightLoader 尽力加载到目标模型（P189，
            # 逐键形状匹配，不崩溃；键名差异记入 skipped_mismatch，不重复造轮子）。
            if target_model is None:
                _logger.warning(f"模型 {self.model_name} 目标模型为空，跳过加载")
                return False
            from common.L4_1_models.transformer.gguf_weight_loader import GGUFWeightLoader
            stats = GGUFWeightLoader(str(self.weights_path)).load_to_model(
                target_model, strict=False, freeze_loaded=False)
            self.is_loaded = True
            self.load_report = {
                "status": "success",
                "weights_path": str(self.weights_path),
                "loaded_tensors": stats.get("loaded_tensors", 0),
                "skipped_mismatch": stats.get("skipped_mismatch", 0),
            }
            return True
        except Exception as e:
            _logger.error(f"加载视频模型 {self.model_name} 失败: {e}")
            self.load_report = {
                "status": "failed",
                "error": str(e),
            }
            return False

    def load_vae(self, target_model: torch.nn.Module, device: str = "cpu") -> bool:
        """加载VAE权重

        Args:
            target_model: 目标VAE模型
            device: 设备

        Returns:
            是否加载成功
        """
        if self.vae_path is None:
            _logger.warning(f"模型 {self.model_name} 无VAE路径")
            return False

        try:
            _logger.info(f"加载VAE权重: {self.vae_path}")
            # [2026-10-04] 实现原 TODO：实际VAE权重加载。
            # safetensors 用 safetensors.torch.load_file；其他格式用 torch.load；
            # 尽力加载到目标模型（strict=False）。
            if target_model is None:
                _logger.warning(f"模型 {self.model_name} 目标VAE模型为空，跳过加载")
                return False
            path = str(self.vae_path)
            if path.endswith(".safetensors"):
                try:
                    from safetensors.torch import load_file
                except ImportError as e:
                    _logger.warning(f"safetensors 未安装，无法加载 {path}: {e}")
                    return False
                state_dict = load_file(path)
            else:
                state_dict = torch.load(path, map_location=device)
            target_model.load_state_dict(state_dict, strict=False)
            self.vae_state_dict = state_dict
            self.vae_loaded = True
            return True
        except Exception as e:
            _logger.error(f"加载VAE失败: {e}")
            return False

    def get_model_info(self) -> Dict[str, Any]:
        """获取视频模型信息"""
        info = super().get_model_info()
        info.update({
            "video_frames": self.video_frames,
            "image_size": self.image_size,
            "frame_rate": self.frame_rate,
            "vae_loaded": self.vae_loaded,
        })
        return info


class MiniMaxH3Node(VideoModelNode):
    """MiniMax-H3视频生成模型节点

    特定配置的MiniMax-H3模型节点
    """

    def __init__(
        self,
        quantization: str = "Q4_K",
        weights_dir: Optional[str] = None,
        **kwargs,
    ):
        """初始化MiniMax-H3节点

        Args:
            quantization: 量化版本（Q2_K/Q3_K/Q4_K/Q5_0/Q6_K/Q8_0）
            weights_dir: 权重文件目录
        """
        # MiniMax-H3默认参数
        super().__init__(
            model_name=f"minimax-h3-{quantization.lower()}",
            model_brand="MiniMax",
            model_generation="h3",
            video_frames=16,
            image_size=512,
            frame_rate=8,
            vae_scale_factor=8,
            **kwargs,
        )

        # 设置权重路径
        if weights_dir:
            self.weights_path = Path(weights_dir) / f"minimax_h3_fl2va_pruned-{quantization}.gguf"
            self.vae_path = Path(weights_dir) / "vae/minimax_h3_audio_vae_fp32.safetensors"


__all__ = [
    "VideoModelNode",
    "MiniMaxH3Node",
]
