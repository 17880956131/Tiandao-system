# -*- coding: utf-8 -*-
"""
PerceptionSubscriptionBridge — 将感知订阅管道接入启动流程

问题诊断:
  感知订阅管道 (perception_subscriptions.yaml + PerceptionSubscriptionManager)
  设计完整但从未被启动。SystemOrchestrator 和 TiandaoSystem 都不引用它。
  
  所有模块 (PhysicalDataTrainer, CameraEye) 绕过订阅管道直接调用底层硬件池。

修复:
  1. 在 SystemOrchestrator Phase 2 (core_init) 之后初始化订阅管道
  2. 将订阅结果桥接到 Hilbert 意识态
  3. 提供统一的感知数据获取接口

用法:
  from common.L5_2_services.weight.export.bridge import bootstrap_subscriptions
  report = bootstrap_subscriptions()
  # → {"initialized": True, "active_subscribers": 7, ...}
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, Optional

try:
    from common.L4_0_engines.cognitive.perception.subscription import (
        PerceptionSubscriptionManager,
    )
    _SUBSCRIPTION_MANAGER_AVAILABLE = True
    _SUBSCRIPTION_MANAGER_ERROR: Optional[str] = None
except Exception as _e:  # 顶层容错: 订阅管理器模块可能不可用
    PerceptionSubscriptionManager = None  # type: ignore[assignment]
    _SUBSCRIPTION_MANAGER_AVAILABLE = False
    _SUBSCRIPTION_MANAGER_ERROR = f"{type(_e).__name__}: {_e}"

_logger = get_logger("subscription_bridge")

# 全局状态
_bridge_initialized = False
_bridge_stats: Dict[str, Any] = {}


def bootstrap_subscriptions(config_path: str = None) -> Dict[str, Any]:
    """启动感知订阅管道 — 应在 SystemOrchestrator core_init 后调用。

    Args:
        config_path: perception_subscriptions.yaml 路径, None=自动发现

    Returns:
        {'initialized': bool, 'active_subscribers': int, ...}
    """
    global _bridge_initialized, _bridge_stats

    if _bridge_initialized:
        return {**_bridge_stats, "note": "already initialized"}

    if not _SUBSCRIPTION_MANAGER_AVAILABLE:
        _bridge_stats = {
            "initialized": False,
            "error": f"ImportError: {_SUBSCRIPTION_MANAGER_ERROR}",
        }
        _logger.info(
            "[SubscriptionBridge] 订阅管道不可用: %s",
            _SUBSCRIPTION_MANAGER_ERROR,
        )
        return _bridge_stats

    try:
        mgr = PerceptionSubscriptionManager.get_instance()
        success = mgr.initialize(config_path=config_path)

        if success:
            active = mgr.get_active_subscribers()
            _bridge_initialized = True
            _bridge_stats = {
                "initialized": True,
                "active_subscribers": len(active),
                "subscriber_names": active,
                "channel_count": _count_channels(mgr),
            }
            _logger.info(
                "[SubscriptionBridge] ✅ 感知订阅管道启动 | "
                "%d 订阅者, %d 通道",
                len(active),
                _count_channels(mgr),
            )
        else:
            _bridge_stats = {
                "initialized": False,
                "error": "initialize() returned False",
            }
            _logger.warning("[SubscriptionBridge] ⚠️ 订阅管道初始化失败")

        return _bridge_stats

    except Exception as e:
        _bridge_stats = {"initialized": False, "error": str(e)[:120]}
        _logger.warning("[SubscriptionBridge] 初始化异常: %s", e)
        return _bridge_stats


def _count_channels(mgr) -> int:
    """统计配置中的通道数"""
    try:
        config = getattr(mgr, '_config', {}) or {}
        return len(config.get('sensors', {}))
    except Exception:
        return 0


def get_subscription_status() -> Dict[str, Any]:
    """获取订阅管道运行状态"""
    if not _bridge_initialized:
        return {"status": "not_initialized", **_bridge_stats}

    if not _SUBSCRIPTION_MANAGER_AVAILABLE:
        return {
            "status": "error",
            "error": f"ImportError: {_SUBSCRIPTION_MANAGER_ERROR}",
        }

    try:
        mgr = PerceptionSubscriptionManager.get_instance()
        return {
            "status": "active",
            "active_subscribers": mgr.get_active_subscribers(),
            "total_channels": _count_channels(mgr),
            **_bridge_stats,
        }
    except Exception as e:
        return {"status": "error", "error": str(e)[:120]}


def inject_to_hilbert(H, mgr=None) -> bool:
    """将订阅管道的最新感知数据注入 Hilbert 意识态。

    这是订阅管道 → 意识态的桥接点。
    在 train_step 中调用, 替代直接读 camera/mic。
    """
    try:
        if mgr is None:
            if not _SUBSCRIPTION_MANAGER_AVAILABLE:
                return False
            mgr = PerceptionSubscriptionManager.get_instance()

        import numpy as np

        # 聚合所有活跃订阅者的最新数据
        sensory_parts = []
        for name in mgr.get_active_subscribers():
            try:
                status = mgr.get_subscriber_status(name) or {}
                last_msg = status.get('last_message')
                if last_msg is not None and np.any(last_msg):
                    sensory_parts.append(np.asarray(last_msg, dtype=np.complex128))
            except Exception as e:
                _logger.debug("inject_to_hilbert 操作失败: %s", e)

        if not sensory_parts:
            return False

        # [P493] 拼接并归一化；目标维度对齐 H.dim
        # （原 [:64] 硬编码截断：注入 256 维 H 时 combined 仅 64 维 → 广播失败 → 注入静默失效）
        target_dim = int(getattr(H, "dim", 64))
        combined = np.concatenate(sensory_parts)[:target_dim]
        if len(combined) < target_dim:
            combined = np.pad(combined, (0, target_dim - len(combined)))
        nrm = np.linalg.norm(combined)
        if nrm < 1e-12:
            return False

        combined = combined / nrm

        # 注入 Hilbert 态
        H._state_vec = H._state_vec * 0.95 + combined * 0.05
        nrm = np.linalg.norm(H._state_vec)
        if nrm > 1e-12:
            H._state_vec /= nrm

        return True

    except Exception:
        return False


__all__ = [
    "bootstrap_subscriptions",
    "get_subscription_status",
    "inject_to_hilbert",
]
