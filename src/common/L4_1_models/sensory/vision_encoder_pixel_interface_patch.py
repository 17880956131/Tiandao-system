# -*- coding: utf-8 -*-
"""
PixelUMM 视觉接口统一补丁（P573）
================================================

扩展 VisionEncoderL425 附加 PixelPatchInterface，落地 PixelUMM
encoder-free 模式：
  1. 图像 16×16 patch 化（unfold 切块，无卷积）
  2. 视频 tubelet 化（tubelet_frames 帧分组，组内均值 → 时空 patch）
  3. 单层线性投影（patch_dim → feature_dim）直连主干
  4. patch 均值池化 → (B, feature_dim)，与 encode_flat() 输出契约一致

基类: VisionEncoderL425（src/common/L4_1_models/sensory/vision_encoder.py）
扩展方式: 函数式扩展（主文件 __init__ 末尾调用
          extend_vision_encoder_with_pixel_interface）
不动 forward / encode_flat / extract_features 主逻辑，纯附加 encode_patches。

设计依据：docs/validation/P573_PixelUMM视觉接口统一专项.md
参考来源：PixelUMM（NVIDIA nv-tlabs × Waterloo，arXiv:2609.38597）

零回归兜底：
  - vision.yaml → pixel_interface.enabled=false 时不接入（默认）
  - 配置缺失或加载失败时跳过接入 + 日志警告（不崩溃）

创建时间：2026-10-09（P573）
"""
from __future__ import annotations

import logging
import types
from typing import Any, Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# =============================================================================
# PixelPatchInterface —— patch/tubelet + 单层线性投影（PixelUMM encoder-free）
# =============================================================================
class PixelPatchInterface(nn.Module):
    """像素级统一接口：图像/视频 → patch/tubelet → 单层线性投影。

    输入:
      图像 (B, C, H, W)      —— H=W=image_size
      视频 (B, C, T, H, W)   —— T 维按 tubelet_frames 分组
    输出: (B, feature_dim)   —— 与 encode_flat() 同形同语义

    机制链（前向）：
      1. patch 化：unfold 切 patch_size×patch_size 块（边缘不整除则裁剪）
      2. tubelet 化（仅视频）：T 维分组组内均值 → 时空 patch
      3. 单层线性投影：Linear(C*patch_size², feature_dim)
      4. patch 均值池化 → 全局特征向量
    """

    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 16,
        feature_dim: int = 128,
        tubelet_frames: int = 4,
        in_channels: int = 3,
    ):
        super().__init__()
        if image_size <= 0:
            raise ValueError(f"image_size 必须 > 0，当前 = {image_size}")
        if patch_size <= 0:
            raise ValueError(f"patch_size 必须 > 0，当前 = {patch_size}")
        if feature_dim <= 0:
            raise ValueError(f"feature_dim 必须 > 0，当前 = {feature_dim}")
        if tubelet_frames < 1:
            raise ValueError(
                f"tubelet_frames 必须 >= 1，当前 = {tubelet_frames}"
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.feature_dim = feature_dim
        self.tubelet_frames = tubelet_frames
        self.in_channels = in_channels

        # 单层线性投影（PixelUMM encoder-free 核心：无独立视觉编码器）
        patch_dim = in_channels * patch_size * patch_size
        self.patch_dim = patch_dim
        self.projection = nn.Linear(patch_dim, feature_dim)
        nn.init.normal_(self.projection.weight, std=1.0 / (patch_dim ** 0.5))
        nn.init.zeros_(self.projection.bias)

    # ------------------------------------------------------------------
    # patch 化（图像）
    # ------------------------------------------------------------------
    def _image_to_patches(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (B, N, patch_dim)，N = (H//ps) * (W//ps)。"""
        b, c, h, w = x.shape
        ps = self.patch_size
        h_crop = (h // ps) * ps
        w_crop = (w // ps) * ps
        if h_crop != h or w_crop != w:
            logger.debug(
                f"[P573] 图像尺寸 ({h},{w}) 不被 patch_size={ps} 整除，"
                f"边缘裁剪至 ({h_crop},{w_crop})"
            )
            x = x[:, :, :h_crop, :w_crop]
        # unfold H/W 两维 → (B, C, nH, nW, ps, ps)
        patches = x.unfold(2, ps, ps).unfold(3, ps, ps)
        # → (B, nH, nW, C, ps, ps) → (B, N, C*ps*ps)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
            b, -1, c * ps * ps
        )
        return patches

    # ------------------------------------------------------------------
    # tubelet 化（视频）：T 维分组 → 组内帧均值 → 图像 patch 路径
    # ------------------------------------------------------------------
    def _video_to_patches(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T, H, W) → (B, N_total, patch_dim)。

        T 维按 tubelet_frames 分组，组内帧均值压缩为一个时空帧，
        再按图像 patch 化；所有 tubelet 的 patch 沿 N 维拼接。
        """
        b, c, t, h, w = x.shape
        tf = self.tubelet_frames
        t_crop = (t // tf) * tf
        if t_crop == 0:
            # 帧数不足一个 tubelet：整体均值压缩为单帧
            logger.debug(
                f"[P573] 视频帧数 T={t} < tubelet_frames={tf}，"
                f"整体均值压缩为单帧"
            )
            frame = x.mean(dim=2)  # (B, C, H, W)
            return self._image_to_patches(frame)
        if t_crop != t:
            logger.debug(
                f"[P573] 视频帧数 T={t} 不被 tubelet_frames={tf} 整除，"
                f"尾部裁剪至 {t_crop}"
            )
            x = x[:, :, :t_crop]
        # (B, C, nT, tf, H, W) → 组内均值 → (B, C, nT, H, W)
        grouped = x.reshape(b, c, t_crop // tf, tf, h, w).mean(dim=3)
        n_t = grouped.shape[2]
        # 逐 tubelet 帧走图像 patch 路径，N 维拼接
        patch_groups = [
            self._image_to_patches(grouped[:, :, i]) for i in range(n_t)
        ]
        return torch.cat(patch_groups, dim=1)  # (B, nT*N, patch_dim)

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """图像 (B,C,H,W) 或视频 (B,C,T,H,W) → (B, feature_dim)。"""
        if x.dim() == 4:
            patches = self._image_to_patches(x)
        elif x.dim() == 5:
            patches = self._video_to_patches(x)
        else:
            raise ValueError(
                f"[P573] 输入须为 4D 图像或 5D 视频，当前 dim={x.dim()}"
            )
        tokens = self.projection(patches)      # (B, N, feature_dim)
        features = tokens.mean(dim=1)          # patch 均值池化
        # [P573 L5] 缓存统计供监控消费（detach 避免监控触发反向图）
        with torch.no_grad():
            self._last_num_patches = patches.shape[1]
            self._last_proj_norm = float(
                self.projection.weight.norm().item()
            )
        return features

    def get_stats(self) -> Dict[str, float]:
        """供训练监控消费：投影范数 / patch 数统计。"""
        return {
            "num_patches": float(getattr(self, "_last_num_patches", 0)),
            "projection_weight_norm": float(
                getattr(self, "_last_proj_norm", 0.0)
            ),
            "patch_size": float(self.patch_size),
            "tubelet_frames": float(self.tubelet_frames),
        }


# =============================================================================
# encode_patches 实现 —— 绑定到 VisionEncoderL425 实例
# =============================================================================
def _encode_patches(self: Any, pixel_tensor: torch.Tensor) -> torch.Tensor:
    """PixelUMM 模式编码：patch/tubelet → 单层投影 → 主干投影归一链。

    Args:
        pixel_tensor: 图像 (B, C, H, W) 或视频 (B, C, T, H, W)

    Returns:
        特征向量 (B, feature_dim)，与 encode_flat() 输出契约一致，
        可继续喂 decoder 做重建自监督。
    """
    interface = getattr(self, "pixel_interface", None)
    if interface is None:
        raise RuntimeError(
            "[P573] pixel_interface 未启用，请在 vision.yaml 设置 "
            "pixel_interface.enabled: true"
        )
    features = interface(pixel_tensor)
    features = self.feature_projection(features)
    features = self.feature_norm(features)
    return features


# =============================================================================
# 扩展接入函数 —— 主文件 __init__ 末尾调用
# =============================================================================
def extend_vision_encoder_with_pixel_interface(encoder_instance: Any) -> None:
    """给 VisionEncoderL425 实例附加 PixelPatchInterface。

    读取 vision.yaml → pixel_interface 段；enabled=false 或配置缺失
    时直接返回（零回归，实例无 pixel_interface 属性）。

    接入后实例新增：
      - pixel_interface: PixelPatchInterface 子模块（参数入模块树）
      - encode_patches(pixel_tensor): PixelUMM 模式编码入口
    """
    # --- 1. 读配置（真伪一致：load_yaml_config 是 L2 真实接口） ---
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        cfg = load_yaml_config("vision", required=False) or {}
        pi_cfg = cfg.get("pixel_interface", {}) or {}
    except Exception as e:
        logger.warning(
            f"[P573] pixel_interface 配置加载失败，跳过接入: {e}"
        )
        return

    if not pi_cfg.get("enabled", False):
        logger.debug("[P573] pixel_interface.enabled=false，跳过接入")
        return

    # --- 2. 解析超参数（从 yaml 读，禁硬编码） ---
    try:
        patch_size = int(pi_cfg.get("patch_size", 16))
        tubelet_frames = int(pi_cfg.get("tubelet_frames", 4))
    except (TypeError, ValueError) as e:
        logger.warning(
            f"[P573] pixel_interface 参数解析失败，回退默认值: {e}"
        )
        patch_size, tubelet_frames = 16, 4

    # --- 3. 构造接口层并挂载（nn.Module 属性赋值，参数自动入模块树） ---
    interface = PixelPatchInterface(
        image_size=encoder_instance.image_size,
        patch_size=patch_size,
        feature_dim=encoder_instance.feature_dim,
        tubelet_frames=tubelet_frames,
    )
    encoder_instance.pixel_interface = interface
    # 绑定 encode_patches 方法（实例级，不动类定义）
    encoder_instance.encode_patches = types.MethodType(
        _encode_patches, encoder_instance
    )

    logger.info(
        "[P573] pixel_interface 扩展接入: "
        f"image_size={encoder_instance.image_size}, "
        f"patch_size={patch_size}, tubelet_frames={tubelet_frames}, "
        f"patch_dim={interface.patch_dim} → "
        f"feature_dim={encoder_instance.feature_dim}"
    )


def get_pixel_interface_stats(encoder_instance: Any) -> Dict[str, float]:
    """供训练监控消费：返回像素接口统计。

    若未启用 pixel_interface，返回空 dict（不抛异常，零回归）。
    """
    interface = getattr(encoder_instance, "pixel_interface", None)
    if interface is None:
        return {}
    return interface.get_stats()
