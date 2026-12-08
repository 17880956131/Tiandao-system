"""
AssembledModel 特征提取辅助模块
===============================

提供视觉特征提取、认知桥接等辅助功能。
"""

from __future__ import annotations

from typing import Any, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


import logging
_logger = logging.getLogger(__name__)
def resolve_feature_from_module(module) -> Optional[torch.Tensor]:
    """从模块获取最新的特征向量（heuristic-based）。"""
    if module is None:
        return None
    for attr_name in ("last_features", "_last_features", "features",
                      "last_output", "_last_vision_features"):
        feat = getattr(module, attr_name, None)
        if feat is not None:
            try:
                return torch.as_tensor(feat, dtype=torch.float32)
            except Exception:
                continue
    return None


def extract_vision_features_impl(
    vision_encoder,
    raw_frame: Any,
    sensory_target_dim: int = 256,
) -> Optional[torch.Tensor]:
    """通过 vision_encoder 从原始帧提取视觉特征。

    Args:
        vision_encoder: 视觉编码器实例
        raw_frame: numpy 数组 (H, W, C) 或 (H, W, 3)
        sensory_target_dim: 目标特征维度

    Returns:
        256-dim torch tensor，失败时返回 None
    """
    if vision_encoder is None:
        return None

    try:
        encoder = vision_encoder
        # 优先调用 extract_features（VisionEncoder API）
        if hasattr(encoder, "extract_features") and callable(encoder.extract_features):
            result = encoder.extract_features(raw_frame)
            feat_val = None
            if isinstance(result, dict):
                feat_val = result.get("visual_features")
                if feat_val is None:
                    for v in result.values():
                        if isinstance(v, (np.ndarray, torch.Tensor)):
                            feat_val = v
                            break
            elif isinstance(result, (np.ndarray, torch.Tensor)):
                feat_val = result

            if feat_val is not None:
                feat = torch.as_tensor(feat_val, dtype=torch.float32).flatten()
                target = sensory_target_dim
                if feat.numel() < target:
                    padding = torch.zeros(target - feat.numel(), dtype=torch.float32)
                    feat = torch.cat([feat, padding])
                elif feat.numel() > target:
                    feat = feat[:target]
                return feat
    except Exception as e:
        _logger.debug("extract_vision_features_impl 操作失败: %s", e)

    # 回退：如果 raw_frame 是张量/ndarray，直接降采样为 16x16
    try:
        if _HAS_TORCH and isinstance(raw_frame, torch.Tensor):
            feat = torch.nn.functional.interpolate(
                raw_frame.unsqueeze(0).float().permute(0, 3, 1, 2)
                if raw_frame.dim() == 3 else raw_frame.unsqueeze(0),
                size=(16, 16), mode='bilinear', align_corners=False,
            ).flatten()
        elif isinstance(raw_frame, np.ndarray):
            import cv2
            small = cv2.resize(raw_frame, (16, 16))
            feat = torch.from_numpy(small.astype(np.float32)).flatten() / 255.0
        else:
            return None

        target = sensory_target_dim
        if feat.numel() < target:
            padding = torch.zeros(target - feat.numel(), dtype=torch.float32)
            feat = torch.cat([feat, padding])
        elif feat.numel() > target:
            feat = feat[:target]
        return feat
    except Exception:
        return None


def bridge_to_cognitive_impl(
    consciousness_bridge,
    vision_features: torch.Tensor,
    bridge_target_dim: int = 256,
) -> dict:
    """将视觉特征传递给 consciousness_bridge，返回认知状态。

    Returns:
        {'state': tensor, 'coherence': float, 'entropy': float, 'purity': float}
    """
    result = {"state": None, "coherence": 0.5, "entropy": 0.3, "purity": 0.6}
    if consciousness_bridge is None:
        # 回退：返回视觉特征本身的一部分作为认知状态
        feat = vision_features.flatten()
        target = bridge_target_dim
        if feat.numel() < target:
            padding = torch.zeros(target - feat.numel(), dtype=feat.dtype)
            feat = torch.cat([feat, padding])
        elif feat.numel() > target:
            feat = feat[:target]
        result["state"] = feat
        return result

    try:
        bridge = consciousness_bridge
        if hasattr(bridge, "inject_vision_features") and callable(bridge.inject_vision_features):
            bridge.inject_vision_features(vision_features)

            # 读取可能的指标
            for key in ("_last_coherence", "coherence"):
                val = getattr(bridge, key, None)
                if val is not None:
                    result["coherence"] = float(val)
                    break
            for key in ("_last_entropy", "entropy"):
                val = getattr(bridge, key, None)
                if val is not None:
                    result["entropy"] = float(val)
                    break
            for key in ("_last_purity", "purity"):
                val = getattr(bridge, key, None)
                if val is not None:
                    result["purity"] = float(val)
                    break

            # 读取桥接后的状态（查找可能的输出张量）
            for attr_name in ("last_state", "_last_state", "hilbert_state",
                              "_state", "consciousness_state"):
                state = getattr(bridge, attr_name, None)
                if state is not None and isinstance(state, (torch.Tensor, np.ndarray)):
                    result["state"] = torch.as_tensor(state, dtype=torch.float32).flatten()
                    break

            # 如果没有找到，构造一个简单的认知状态：从视觉特征派生
            if result["state"] is None:
                result["state"] = vision_features.flatten()
    except Exception:
        result["state"] = vision_features.flatten()[:bridge_target_dim]

    # 对齐维度到 core_model 的要求
    if result["state"] is not None:
        target = bridge_target_dim
        state = result["state"]
        if state.numel() < target:
            padding = torch.zeros(target - state.numel(), dtype=state.dtype)
            result["state"] = torch.cat([state, padding])
        elif state.numel() > target:
            result["state"] = state[:target]

    return result
