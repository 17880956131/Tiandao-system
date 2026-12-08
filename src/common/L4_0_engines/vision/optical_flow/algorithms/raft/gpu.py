# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
"""RAFT光流算法GPU实现"""

import torch
from torchvision import transforms
import numpy as np
import logging
_logger = logging.getLogger(__name__)


class RAFT_GPU(BaseModule):
    """RAFT光流算法GPU实现"""

    def __init__(self, num_iterations=20, device=None):
        """初始化RAFT模型

        Args:
          num_iterations: 迭代次数
          device: 设备（None=按注册表 perception.optical_flow 解析，配置驱动）
        """
        # [收口 2026-08-18] 原默认 device="cuda" 硬编码 → 注册表降级链（xpu→cuda→cpu）
        from common.L2_0_tools.hardware.device_role import resolve_device_default
        self.num_iterations = num_iterations
        self.device = resolve_device_default(device, "perception.optical_flow")

        import os
        ckpt_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
        cached = os.path.isdir(ckpt_dir) and any(
            f.startswith("raft_large") for f in os.listdir(ckpt_dir)
        )
        if not cached:
            raise RuntimeError(
                "RAFT_GPU: raft_large 权重未命中本地缓存，跳过加载以避免联网下载")

        # 加载RAFT模型
        try:
            from torchvision.models.optical_flow import raft_large
            self.model = raft_large(pretrained=True).to(self.device)
            self.model.eval()
        except ImportError as e:
            _logger.debug("__init__ 执行失败: %s", e)
            raise ImportError(
                "RAFT model not available. Please install torchvision>=0.15.0")

    def compute(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算光流

        Args:
          frame1: 第一帧图像
          frame2: 第二帧图像

        Returns:
          光流场 (H, W, 2)
        """
        # 预处理图像
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((520, 960))  # RAFT默认输入尺寸
        ])

        img1 = transform(frame1).unsqueeze(0).to(self.device)
        img2 = transform(frame2).unsqueeze(0).to(self.device)

        # 计算光流
        with torch.no_grad():
            flow = self.model(img1, img2)[-1]

        # 转换为numpy数组
        flow_np = flow.squeeze().permute(1, 2, 0).cpu().numpy()

        return flow_np
