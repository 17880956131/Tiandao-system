# -*- coding: utf-8 -*-
"""
编码/变换算子（encode_instances）

从 dynamic.py _run_encoding_stage 提取的通用逻辑：
  遍历组件字典 → 调用 encode/forward → 张量标准化 → 异常回退

剥离了具体组件名，只保留"对一组实例执行编码并输出标准化张量"的通用模式。
"""

from typing import Dict, Any, Optional
import logging

_logger = logging.getLogger("connectors.encode")


def encode_instances(
    instances: Dict[str, Any],
    state: Dict[str, Any],
    dim: int = 64,
    fallback_noise: float = 0.01,
    name_key: Optional[str] = None,
) -> Dict[str, Any]:
    """对一组组件实例执行编码，输出标准化张量字典。

    通用模式（从 _run_encoding_stage 提取）：
      1. 遍历 instances
      2. 对每个实例调用 encode() 或 forward()
      3. 将输出转为 numpy 数组并 flatten 到指定维度
      4. 异常时回退到随机噪声向量

    Args:
        instances: 组件实例字典 {name: instance}
        state: 当前状态字典（用于获取原始输入）
        dim: 输出向量维度
        fallback_noise: 异常回退时的噪声系数
        name_key: 从 state 中获取输入的键名转换规则
                  若为 None，则直接用实例名查找 state

    Returns:
        {"encoded": {name: vector, ...}, "encoded_count": N}
    """
    try:
        import numpy as np
    except Exception as e:
        _logger.error("numpy 不可用: %s", e)
        return {"encoded": {}, "encoded_count": 0}

    encoded: Dict[str, Any] = {}

    for name, inst in instances.items():
        try:
            # 1. 从 state 获取原始输入
            if name_key is not None:
                raw_key = name.replace(name_key, "") if name_key in name else name
            else:
                raw_key = name
            raw = state.get(raw_key)

            if raw is None:
                raw = np.random.randn(dim).astype(np.float32)

            # 2. 调用 encode 或 forward
            if hasattr(inst, "encode"):
                feat = inst.encode(raw)
            elif hasattr(inst, "forward"):
                feat = inst.forward(raw) if hasattr(raw, "shape") else inst.forward()
            else:
                continue

            # 3. 张量标准化：detach → numpy → flatten → 截断/填充到 dim
            if hasattr(feat, "detach"):
                feat = feat.detach().cpu().numpy()
            arr = np.asarray(feat, dtype=np.float32).flatten()
            if len(arr) >= dim:
                arr = arr[:dim]
            else:
                arr = np.pad(arr, (0, dim - len(arr)), mode="constant")
            encoded[name] = arr

        except Exception:
            # 4. 异常回退
            encoded[name] = np.random.randn(dim).astype(np.float32) * fallback_noise

    return {"encoded": encoded, "encoded_count": len(encoded)}
