# -*- coding: utf-8 -*-
"""硬件抽象层 - 子模块1"""

import logging
from typing import Dict, Any, Optional


class L0HardwareHAL:
    """硬件抽象层"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.devices = {}
        self.is_initialized = False
        self.logger.info("硬件抽象层初始化完成")

    def register_device(self, device_id: str, device_info: Dict[str, Any]):
        self.devices[device_id] = device_info
        self.logger.info("注册设备: %s", device_id)

    def unregister_device(self, device_id: str):
        if device_id in self.devices:
            del self.devices[device_id]
            self.logger.info("注销设备: %s", device_id)

    def get_device(self, device_id: str) -> Optional[Dict[str, Any]]:
        return self.devices.get(device_id)

    def list_devices(self) -> Dict[str, Dict[str, Any]]:
        return self.devices.copy()

    def initialize(self):
        self.is_initialized = True
        self.logger.info("硬件抽象层已初始化")

    def shutdown(self):
        self.is_initialized = False
        self.logger.info("硬件抽象层已关闭")

    def get_status(self):
        return {
            'is_initialized': self.is_initialized,
            'device_count': len(self.devices),
            'device_ids': list(self.devices.keys())
        }


__all__ = []
