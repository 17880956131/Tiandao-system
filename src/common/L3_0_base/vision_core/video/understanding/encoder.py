# -*- coding: utf-8 -*-
"""
视频理解管道 — CNN特征提取 + 光流计算 Mixin

语义边界：将视频帧转换为特征向量的所有底层编码逻辑
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Tuple

import numpy as np

_logger = get_logger("video.encoder")


class CNNEncoderMixin:
    """CNN特征提取 + 光流计算（通过 _init_* 初始化，_extract/*compute 推理）"""

    def _init_cnn_encoder(self):
        try:
            import torch
            import torchvision.models as models

            import os

            def _cached_or_none(weights_enum):
                if weights_enum is None:
                    return None
                ckpt = os.path.join(
                    torch.hub.get_dir(), "checkpoints",
                    os.path.basename(weights_enum.url)
                )
                return weights_enum if os.path.exists(ckpt) else None

            model_name = self._config.cnn_model
            if model_name == "mobilenet_v2":
                # [P494 修复] 取枚举类后必须用 .DEFAULT 实例——传类本身时 .url 是 property
                # 描述符对象(非 str)，os.path.basename 报 "not property"
                _w_cls = getattr(models, "MobileNet_V2_Weights", None)
                _w = _cached_or_none(_w_cls.DEFAULT if _w_cls is not None else None)
                model = models.mobilenet_v2(weights=_w)
                self._cnn_encoder = model.features
                self._feature_dim = 1280
            elif model_name == "resnet18":
                _w_cls = getattr(models, "ResNet18_Weights", None)
                _w = _cached_or_none(_w_cls.DEFAULT if _w_cls is not None else None)
                model = models.resnet18(weights=_w)
                self._cnn_encoder = torch.nn.Sequential(*list(model.children())[:-1])
                self._feature_dim = 512
            else:
                self._cnn_encoder = self._create_simple_cnn()
                self._feature_dim = 256

            self._cnn_encoder.eval()

            # [收口 2026-08-18] 原 cuda 三元判断硬编码 → 注册表 perception.video_encoder 降级链
            from common.L2_0_tools.hardware.device_role import resolve_device_default
            self._device = resolve_device_default(None, "perception.video_encoder")
            if self._device != "cpu":
                self._cnn_encoder = self._cnn_encoder.to(self._device)

            _logger.info("CNN编码器: %s, 特征维度: %d", model_name, self._feature_dim)

        except Exception as e:
            _logger.warning("CNN初始化失败，使用简化版本: %s", e)
            self._cnn_encoder = self._create_simple_cnn()
            self._feature_dim = 256
            self._device = "cpu"

    def _create_simple_cnn(self):
        import torch.nn as nn

        return nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

    def _init_optical_flow(self):
        if not self._config.use_optical_flow:
            self._optical_flow = None
            _logger.info("光流已禁用")
            return

        try:
            import cv2
            self._optical_flow = {"type": "farneback", "last_gray": None}
            self._flow_dim = 2
            _logger.info("光流计算器: Farneback (OpenCV)")
        except ImportError:
            _logger.warning("OpenCV未安装，光流已禁用")
            self._optical_flow = None

    def _compute_optical_flow(self, frame: np.ndarray, prev_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._optical_flow is None:
            return np.zeros((frame.shape[0] // 4, frame.shape[1] // 4, 2))

        import cv2

        h, w = frame.shape[0] // 4, frame.shape[1] // 4
        small = cv2.resize(frame, (w, h))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if prev_gray is None:
            return np.zeros((h, w, 2)), gray

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        return flow, gray

    def _init_depth(self):
        """[P509] 深度通道（与光流对称统一）。不硬编码估计器——按配置可选导入，失败降级灰度反比（零依赖）。"""
        if not self._config.use_depth:
            self._depth = None
            _logger.info("深度通道已禁用")
            return
        self._depth = {"estimator": None, "last_depth": None}
        est_path = (self._config.depth_estimator or "").strip()
        if est_path:
            try:
                import importlib
                module_path, _, attr = est_path.rpartition(".")
                mod = importlib.import_module(module_path)
                est_cls = getattr(mod, attr)
                self._depth["estimator"] = est_cls()
                _logger.info("深度估计器加载: %s", est_path)
            except Exception as e:
                _logger.warning("深度估计器 %s 加载失败(%s)，降级灰度反比", est_path, str(e)[:40])
        else:
            _logger.info("深度估计器未配置，降级灰度反比（零依赖）")

    def _compute_depth(self, frame: np.ndarray) -> float:
        """[P509] 单目深度估计 → 深度标量（对称光流的 norm 处理）。

        优先用配置的估计器 process(frame) 得深度图取均值；否则灰度反比降级（零依赖）。
        """
        if self._depth is None:
            return 0.5
        est = self._depth.get("estimator")
        if est is not None:
            try:
                import numpy as _np
                dmap = est.process(frame)
                arr = _np.asarray(dmap, dtype=_np.float32)
                if arr.size:
                    return float(arr.mean())
            except Exception as e:
                _logger.debug("深度估计失败: %s", str(e)[:50])
        # 灰度反比降级（对称 spatialclaw P1 降级）
        try:
            import cv2
            h, w = frame.shape[0] // 4, frame.shape[1] // 4
            small = cv2.resize(frame, (w, h))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            depth_map = (1.0 - gray / 255.0 + 0.05)
            return float(depth_map.mean())
        except Exception:
            return 0.5


    def _extract_cnn_features(self, frame: np.ndarray) -> np.ndarray:
        import torch
        import torchvision.transforms as transforms

        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self._config.resize_width, self._config.resize_height)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        tensor = transform(frame).unsqueeze(0)

        # [收口 2026-08-18] 跟随解析后设备（xpu/cuda/cpu），不再只认 cuda
        if self._device != "cpu":
            tensor = tensor.to(self._device)

        with torch.no_grad():
            features = self._cnn_encoder(tensor)

            if features.dim() > 2:
                features = features.mean(dim=[2, 3])

            features = features.view(-1)

            target_dim = self._feature_dim
            current_dim = features.shape[0]
            if current_dim > target_dim:
                features = features[:target_dim]
            elif current_dim < target_dim:
                features = torch.nn.functional.pad(features, (0, target_dim - current_dim))

        return features.cpu().numpy()
