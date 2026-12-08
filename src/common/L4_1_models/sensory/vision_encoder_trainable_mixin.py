# -*- coding: utf-8 -*-
"""
[P239] VisionTrainableComponentMixin — 视觉区域全脑训练接入

职责（环环相扣，P145/P168 合规）：
  1. 让 VisionEncoderL425 实现 TrainableComponent 协议（get_trainable_params /
     train_step / is_trainable / get_component_name），可被
     WholeBrainTrainingEngine.train_component_step / train_joint_step 统一调度。
  2. 视觉自监督重建损失（图像重建 MSE，复用已有 decoder/input_projection
     链路，但**不自 backward**——统一由引擎 backward，P145 铁律）。
  3. 幂等注册：register_as_trainable_component() 进 ComponentRegistry，
     与语言区域（P235）同表，train_joint_step 拓扑排序后同一计算图
     一次 backward → 跨脑区梯度流动（视觉参数收到语言梯度，反之亦然）。

用法：
    enc = VisionEncoderL425(enable_decoder=True, ...)   # 需要重建头
    enc.register_as_trainable_component()
    engine.train_joint_step(
        {"vision_region": {"image_flat": x}, "language_region": {"input_ids": ids}}, step)

batch 契约：
    {"image_flat": [B, 3*image_size*image_size] 或 [3*image_size*image_size]}
    （encode_flat 的展平输入；单张自动升维 [1, D]）

L8 纪律：
    无解码器（enable_decoder=False）时 raise ValueError——train_joint_step
    会跳过该组件不阻塞整体；配置层面应 enable_decoder=True 才纳入视觉训练。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.trainer.trainable_component import (
    TrainStepResult,
    ComponentTrainConfig,
    ComponentRegistry,
)

logger = logging.getLogger(__name__)


class VisionTrainableComponentMixin:
    """VisionEncoderL425 的 TrainableComponent 实现（视觉区域，P145 协议）"""

    # ── TrainableComponent 协议 ─────────────────────────────

    def get_component_name(self) -> str:
        return getattr(self, "_component_name", "vision_region")

    def get_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name=self.get_component_name(),
            learning_rate=1e-4,
            loss_weight=1.0,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        return self.get_default_train_config()

    def is_trainable(self) -> bool:
        return len(self.get_trainable_params()) > 0

    def train_step(self, batch: Dict[str, Any],
                   global_step: int) -> TrainStepResult:
        """视觉自监督重建步：encode_flat → decoder → MSE（不自 backward）

        batch: {"image_flat": [B,D] 或 [D]}（D=3*image_size^2）
        """
        image = batch.get("image_flat")
        if image is None:
            image = batch.get("image")
        if image is None:
            # [P886] 媒体帧摄入回退链：batch 无视觉输入且 media_source 配置启用时，
            # 从本地媒体目录抽真实帧（非随机模拟——L6 数据真实性闸门）。
            # 真实链路不可用时显式返回 None 由上层标记，禁止 randn 冒充。
            image = self._sample_media_frame()
        if image is None:
            raise ValueError("视觉 batch 缺少 image_flat/image，且媒体源未提供真实帧")
        if self.decoder is None or not getattr(self, "enable_decoder", False):
            raise ValueError("视觉训练需要 enable_decoder=True（重建头）")
        img_flat = image.float()
        if img_flat.dim() == 1:
            img_flat = img_flat.unsqueeze(0)
        features = self.encode_flat(img_flat)
        # [P886] 感知特征写回 batch——修复多模态桥感知侧恒缺断点：
        # unified_training.yaml vision 段 source_key: image_flat → output_key: visual_features
        # 此前 encode_flat 输出仅内部喂 decoder 重建、从不写回 batch，
        # 导致 multimodal_language_bridge 感知侧恒缺、只能零补（P707 观察）。
        # detach：禁止跨组件共享有计算图的张量（P0-2 计算图安全）。
        batch["visual_features"] = features.detach()
        recon = self.decoder(features)
        loss = F.mse_loss(recon, img_flat)
        # [P284] 多视角融合自监督分支：multi_view 融合特征进视觉
        # 自监督重建主路径（融合编码器随视觉区域统一优化器训练，
        # P279 batch 键 (B,N,3,64,64) → 融合 → 重建主视角）
        multi = batch.get("multi_view")
        metrics = {"recon_loss": float(loss.detach())}
        if multi is not None:
            mv = multi.float()
            if mv.dim() == 4:
                mv = mv.unsqueeze(0)
            fe = getattr(self, "fusion_encoder", None)
            if fe is None:
                from common.L4_1_models.sensory.vision_encoder import (
                    MultiViewFusionEncoder)
                fe = MultiViewFusionEncoder(n_views=mv.shape[1])
                self.fusion_encoder = fe
                self.fusion_proj = nn.Linear(
                    fe.fuse.out_features, self.feature_dim)
            fe.train()
            fused = self.fusion_proj(self.fusion_encoder(mv))
            recon_mv = self.decoder(fused)
            fusion_loss = F.mse_loss(recon_mv, img_flat)
            loss = loss + 0.3 * fusion_loss
            metrics["fusion_recon_loss"] = float(fusion_loss.detach())
        return TrainStepResult(
            loss=loss,
            metrics=metrics,
            auxiliary_losses={},
        )

    def _sample_media_frame(self) -> Optional[torch.Tensor]:
        """[P886] 本地媒体帧摄入——真实帧抽帧回退链（非随机模拟）

        yt-dlp 流水线洞察落点：外部媒体（视频/图片）是机器可处理的真实数据源，
        视觉训练批次缺图时从本地媒体目录抽真实帧喂入，绝不 randn/占位冒充（L6）。

        支持（配置 media_source.dir 扫描）：
          - 图像文件 .jpg/.jpeg/.png/.bmp（cv2 真实解码）
          - numpy 数组 .npy/.npz（np.load）
          - 视频文件 .mp4/.avi/.mov/.mkv（cv2.VideoCapture 真实抽帧，按 stride 抽样）
        帧轮转：多文件按序取用，避免同帧反复（防过拟合单帧）。

        返回 [1, 3*image_size^2] 的归一化 image_flat；未启用/无可用媒体/解码失败
        返回 None（由上层显式标记，禁止静默降级模拟）。
        """
        cfg = getattr(self, "_media_source_cfg", None) or {}
        if not cfg.get("enabled", False):
            return None
        media_dir = cfg.get("dir", "data/datasets/media")
        img_size = int(cfg.get("image_size", getattr(self, "image_size", 64)))
        stride = int(cfg.get("stride", 5))
        try:
            from pathlib import Path
            root = Path(media_dir)
            if not root.is_dir():
                logger.warning("[P886] 媒体摄入目录不存在: %s", media_dir)
                return None
            files = sorted(
                p for p in root.iterdir()
                if p.suffix.lower() in
                (".jpg", ".jpeg", ".png", ".bmp", ".npy", ".npz",
                 ".mp4", ".avi", ".mov", ".mkv")
            )
            if not files:
                logger.warning("[P886] 媒体目录无可用媒体文件: %s", media_dir)
                return None
            idx = getattr(self, "_media_frame_idx", 0) % len(files)
            path = files[idx]
            self._media_frame_idx = idx + 1
            frame = None
            if path.suffix.lower() in (".npy", ".npz"):
                arr = np.load(str(path))
                if arr.ndim == 2:  # 灰度升维
                    arr = np.stack([arr] * 3, axis=-1)
                elif arr.ndim == 3 and arr.shape[-1] == 1:
                    arr = np.concatenate([arr] * 3, axis=-1)
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    frame = arr.astype(np.float32)
            elif path.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
                import cv2  # 真实视频解码（非随机帧）
                cap = cv2.VideoCapture(str(path))
                try:
                    for _ in range(stride):
                        ok, f = cap.read()
                        if not ok:
                            break
                    else:
                        ok, f = cap.read()
                    if ok:
                        frame = cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32)
                finally:
                    cap.release()
            else:
                import cv2
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is not None:
                    frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            if frame is None:
                logger.warning("[P886] 媒体文件解码失败: %s", path)
                return None
            h, w = frame.shape[:2]
            if h != img_size or w != img_size:
                import cv2 as _cv2
                frame = _cv2.resize(frame, (img_size, img_size))
            flat = frame.reshape(-1).astype(np.float32) / 255.0
            if flat.shape[0] != 3 * img_size * img_size:
                logger.warning("[P886] 媒体帧尺寸异常: %s", path)
                return None
            return torch.from_numpy(flat).unsqueeze(0)
        except Exception as e:  # 显式暴露，不静默降级模拟
            logger.warning("[P886] 媒体摄入异常: %s", e)
            return None

    def register_as_trainable_component(self) -> bool:
        """幂等注册进 ComponentRegistry（重复实例化时覆盖旧实例）"""
        reg = ComponentRegistry.get_instance()
        name = self.get_component_name()
        cur = reg.get(name)
        if cur is not self:
            if cur is not None:
                reg.unregister(name)
            reg.register(self)
        return True
