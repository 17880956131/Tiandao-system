# -*- coding: utf-8 -*-
"""
OS抽象层工厂 — 根据平台自动选择适配器

P143: 统一入口，自动检测平台并返回对应的OS适配器。
用法：
    from common.L3_0_base.os_abstraction import get_os_adapter
    osal = get_os_adapter()
    hw = osal.scan_hardware()
    cfg = osal.generate_adaptive_config(hw)
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from .base import OSAbstractionLayer
from .generic import GenericOSAdapter
from .mobile_adapter import MobileOSAdapter

_logger = logging.getLogger(__name__)

_instance: Optional[OSAbstractionLayer] = None


def get_os_adapter() -> OSAbstractionLayer:
    """获取OS适配器单例（自动检测平台）

    [P196] 按平台分发：
      - Android/移动载体 → MobileOSAdapter（移动端轻量适配）
      - 桌面/服务器 → GenericOSAdapter
    """
    global _instance
    if _instance is not None:
        return _instance

    if _detect_mobile_platform():
        _instance = MobileOSAdapter()
        info = _instance.get_platform_info()
        _logger.info("OS抽象层初始化(移动端): os=%s, carrier=%s, arch=%s",
                     info.os_type, info.carrier_type, info.arch)
        return _instance

    # 桌面/服务器平台使用通用适配器
    _instance = GenericOSAdapter()
    info = _instance.get_platform_info()
    _logger.info("OS抽象层初始化: os=%s, carrier=%s, arch=%s",
                 info.os_type, info.carrier_type, info.arch)
    return _instance


def get_mobile_os_adapter(mock_sensors: bool = False) -> MobileOSAdapter:
    """显式获取移动端OS适配器（PC开发/测试用，可开模拟传感器）"""
    return MobileOSAdapter(mock_sensors=mock_sensors)


def _detect_mobile_platform() -> bool:
    """移动平台检测：Android环境 或 移动载体特征"""
    if "ANDROID_ROOT" in os.environ:
        return True
    try:
        if os.path.exists("/system/build.prop"):
            return True
    except Exception as e:
        _logger.debug("_detect_mobile_platform 操作失败: %s", e)
    return False


def reset_os_adapter() -> None:
    """重置适配器单例（仅用于测试）"""
    global _instance
    _instance = None
