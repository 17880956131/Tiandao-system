# -*- coding: utf-8 -*-
"""
感知系统适配器 — 已降解为薄壳（单例包装器）

正本已下沉到 common.L4_0_engines.cognitive.perception.adapters.core。
本文件保留单例入口，作为系统级集成点。

整改记录：
  - 2026-07-XX: 标记为薄壳重导出
"""

from __future__ import annotations

import threading

from common.L4_0_engines.cognitive.perception.adapters.core import PerceptionSystemAdapter

# 单例实例
_adapter_instance = None
_adapter_lock = threading.Lock()

def get_perception_adapter(latent_dim: int = 256) -> PerceptionSystemAdapter:
    """
    获取 PerceptionSystemAdapter 单例

    这是系统其它模块访问感知管道的唯一入口。
    SystemOrchestrator 和 VideoPerceptionBridge 都会调用此函数。

    Args:
        latent_dim: 感知向量维度（默认 256，与主模型对齐）

    Returns:
        PerceptionSystemAdapter 单例实例

    用法：
      from common.L5_0_core.perception_system_adapter import get_perception_adapter
      adapter = get_perception_adapter()
      adapter.start(mode="camera")
      adapter.set_model(pipe._trunk)  # 关联主干模型
      sensory = adapter.get_sensory_vector()  # 获取 256 维向量
    """
    global _adapter_instance
    if _adapter_instance is None:
        _adapter_instance = PerceptionSystemAdapter(latent_dim=latent_dim)
    return _adapter_instance


def reset_perception_adapter():
    """重置单例（用于测试/重载）"""
    global _adapter_instance
    if _adapter_instance is not None:
        _adapter_instance.stop()
    _adapter_instance = None


__all__ = [
    "PerceptionSystemAdapter",
    "get_perception_adapter",
    "reset_perception_adapter"
]




