# -*- coding: utf-8 -*-
"""硬件加速器"""

import logging
from typing import Dict, Any, List
import platform
import os

from common.L2_0_tools.dependency.manager import get_dependency_manager
try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception:  # pragma: no cover — L8
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default
try:
    from common.L2_0_tools.dependency.compatibility import get_dependency_compatibility_manager
    _HAS_COMPATIBILITY = True
except ImportError:
    _HAS_COMPATIBILITY = False
    get_dependency_compatibility_manager = None

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class HardwareAccelerator(BaseModule):
    """硬件加速器"""

    def __init__(self):
        # 初始化依赖管理器（toolkit 层）
        self.dependency_manager = get_dependency_manager()
        self.compatibility_manager = get_dependency_compatibility_manager() if _HAS_COMPATIBILITY else None

        # 确保依赖满足要求
        self.dependency_manager.check_and_update_on_event('hardware_change')

        # 检查 TensorFlow 和 JAX 兼容性
        if self.compatibility_manager is not None:
            self.compatibility_manager.check_tensorflow_jax_compatibility()

        self.available_devices = self._detect_devices()
        self.current_device = resolve_device_default(None, "system.accelerator")

    def _detect_devices(self) -> List[str]:
        """检测可用硬件设备"""
        devices = ['cpu']

        # 检查GPU支持
        try:
            import torch
            if torch.cuda.is_available():
                devices.append('cuda')
        except ImportError as e:
            logger.debug("PyTorch not available: %s", e)
        except Exception as e:
            logger.warning("Failed to check CUDA availability: %s", e)

        # 检查 TensorFlow GPU 支持
        try:
            import tensorflow as tf
            if tf.config.list_physical_devices('GPU'):
                devices.append('tensorflow_gpu')
        except ImportError as e:
            logger.debug("TensorFlow not available: %s", e)
        except Exception as e:
            logger.warning(
                "Failed to check TensorFlow GPU availability: %s", e)

        # 检查 JAX GPU 支持
        try:
            import jax
            if jax.devices('gpu'):
                devices.append('jax_gpu')
        except ImportError as e:
            logger.debug("JAX not available: %s", e)
        except Exception as e:
            logger.warning("Failed to check JAX GPU availability: %s", e)

        return devices

    def accelerate(self, task: str, data: Any) -> Any:
        """加速任务执行"""
        # 简化的加速逻辑
        return data

    def get_hardware_status(self) -> Dict[str, Any]:
        """获取硬件状态"""
        # 检查 TensorFlow 和 JAX 状态
        tensorflow_available = False
        jax_available = False

        try:
            import tensorflow as tf
            tensorflow_available = True
        except ImportError as e:
            logger.debug("get_hardware_status 操作失败: %s", e)

        try:
            import jax
            jax_available = True
        except ImportError as e:
            logger.debug("get_hardware_status 操作失败: %s", e)

        return {
            'platform': platform.platform(),
            'available_devices': self.available_devices,
            'current_device': self.current_device,
            'cpu_count': os.cpu_count(),
            'tensorflow_available': tensorflow_available,
            'jax_available': jax_available
        }


def create_hardware_accelerator() -> HardwareAccelerator:
    """创建硬件加速器实例"""
    return HardwareAccelerator()
