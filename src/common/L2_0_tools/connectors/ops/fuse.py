# -*- coding: utf-8 -*-
"""
融合算子（fuse_mean / fuse_weighted）

从 dynamic.py _run_fusion_stage 提取的通用逻辑：
  多输入向量 → 按均值或加权平均融合

剥离了具体输入来源，只保留"多向量融合"的通用模式。
"""

from typing import Dict, Any, List, Optional
import logging

_logger = logging.getLogger("connectors.fuse")


def fuse_mean(
    vectors: List[Any],
    dim: int = 64,
    fallback_noise: float = 0.01,
) -> Dict[str, Any]:
    """多输入向量取平均融合。

    通用模式（从 _run_fusion_stage 提取）：
      1. 收集所有输入向量
      2. 堆叠后沿 batch 维度取平均
      3. 无输入时回退到随机噪声

    Args:
        vectors: 输入向量列表（每个元素为 numpy 数组或 tensor）
        dim: 输出向量维度
        fallback_noise: 无输入时的回退噪声系数

    Returns:
        {"fused": vector, "fused_dim": int}
    """
    try:
        import numpy as np
    except Exception as e:
        _logger.error("numpy 不可用: %s", e)
        return {"fused": None, "fused_dim": dim}

    valid_vectors = []
    for v in vectors:
        try:
            arr = np.asarray(v, dtype=np.float32).flatten()[:dim]
            if len(arr) > 0:
                valid_vectors.append(arr)
        except Exception:
            continue

    if valid_vectors:
        max_len = max(len(v) for v in valid_vectors)
        padded = []
        for v in valid_vectors:
            if len(v) < max_len:
                v = np.pad(v, (0, max_len - len(v)), mode="constant")
            padded.append(v)
        fused = np.mean(np.stack(padded), axis=0)
    else:
        fused = np.random.randn(dim).astype(np.float32) * fallback_noise

    return {"fused": fused, "fused_dim": int(fused.shape[0]) if hasattr(fused, "shape") else dim}


def fuse_weighted(
    vectors: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
    dim: int = 64,
    fallback_noise: float = 0.01,
) -> Dict[str, Any]:
    """多输入向量按权重融合。

    Args:
        vectors: 输入向量字典 {name: vector}
        weights: 权重字典 {name: weight}，若为 None 则等权
        dim: 输出向量维度
        fallback_noise: 无输入时的回退噪声系数

    Returns:
        {"fused": vector, "fused_dim": int, "weights_used": {name: weight}}
    """
    try:
        import numpy as np
    except Exception as e:
        _logger.error("numpy 不可用: %s", e)
        return {"fused": None, "fused_dim": dim, "weights_used": {}}

    valid_vectors = []
    valid_weights = []

    for name, vec in vectors.items():
        try:
            arr = np.asarray(vec, dtype=np.float32).flatten()[:dim]
            if len(arr) > 0:
                valid_vectors.append(arr)
                w = weights.get(name, 1.0) if weights else 1.0
                valid_weights.append(w)
        except Exception:
            continue

    if valid_vectors:
        max_len = max(len(v) for v in valid_vectors)
        padded = []
        for v in valid_vectors:
            if len(v) < max_len:
                v = np.pad(v, (0, max_len - len(v)), mode="constant")
            padded.append(v)

        total_weight = sum(valid_weights) or 1.0
        normalized_weights = [w / total_weight for w in valid_weights]

        fused = np.zeros(max_len, dtype=np.float32)
        for v, w in zip(padded, normalized_weights):
            fused += v * w
    else:
        fused = np.random.randn(dim).astype(np.float32) * fallback_noise
        normalized_weights = []

    weights_used = {
        name: normalized_weights[i] if i < len(normalized_weights) else 0.0
        for i, name in enumerate(vectors.keys())
    }

    return {
        "fused": fused,
        "fused_dim": int(fused.shape[0]) if hasattr(fused, "shape") else dim,
        "weights_used": weights_used,
    }
