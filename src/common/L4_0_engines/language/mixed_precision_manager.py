# -*- coding: utf-8 -*-
r"""
[P211→P213 统一化] 混合精度管理器 (原 XPUBFloat16Manager)

[P211 机制二] 灵感来源: intel-extension-for-pytorch
  - torch.xpu.amp.autocast 默认 dtype = torch.bfloat16
  - 直接在 Intel Arc GPU 上启用混合精度

[P213 统一化] 改造: 不再有 XPU/CUDA/CPU 三个分支
  - 顶层机制统一: 只说"启用混合精度", 不关心硬件
  - 硬件差异由底层 DeviceAdapter 隔离
  - 笔记本和服务器同一套机制, 自适应硬件

设计原则:
  - 顶层统一接口 (autocast_context / to_device)
  - 底层 DeviceAdapter 处理 XPU/CUDA/CPU 差异
  - 动态激活 (检测到 GPU 时自动启用)
  - 优雅降级 (无 GPU 时回退到 CPU fp32, 空上下文)
"""

from __future__ import annotations

import logging
import contextlib
from typing import Any, Optional

logger = logging.getLogger(__name__)


class MixedPrecisionManager:
    """[P213 统一化] 混合精度管理器 — 顶层机制, 不关心硬件

    原 XPUBFloat16Manager 已统一化:
      - 不再有 XPU/CUDA/CPU 三个分支
      - 通过 DeviceAdapter 统一接口
      - 笔记本 (Arc 130T) 和服务器 (NVIDIA) 同一套机制

    用法 (统一, 不关心硬件):
        mgr = MixedPrecisionManager()
        mgr.setup()  # 自动检测硬件并配置

        with mgr.autocast_context():  # 统一接口
            output = model(input)
            loss.backward()

    硬件差异由底层处理:
      - 笔记本 Arc 130T → DeviceAdapter 检测 XPU, 启用 bfloat16
      - 服务器 NVIDIA → DeviceAdapter 检测 CUDA, 启用 bfloat16
      - 无 GPU → DeviceAdapter 回退 CPU fp32, 空上下文
    """

    def __init__(self, enabled: bool = True, dtype: str = "bfloat16"):
        """
        Args:
            enabled: 是否启用混合精度
            dtype: 精度类型 ("bfloat16" 或 "float16")
        """
        self.enabled = enabled
        self.dtype_str = dtype
        self._setup_done: bool = False

        # [P213] 使用 DeviceAdapter (硬件抽象层), 不直接判断硬件
        from common.L2_0_tools.device.device_adapter import DeviceAdapter
        self._adapter = DeviceAdapter.get_instance()

        # 统计
        self._stats = {
            "autocast_calls": 0,
            "device_type": "unknown",  # cpu / xpu / cuda
            "dtype_used": "fp32 (default)",
        }

    def setup(self) -> bool:
        """[P213] 检测硬件并配置混合精度 — 统一接口, 不关心硬件

        Returns:
            bool: True 如果 GPU 可用并已启用混合精度
        """
        if not self.enabled:
            logger.info("[P213] 混合精度已禁用 (配置)")
            self._setup_done = True
            return False

        # [P213] 统一: 通过 DeviceAdapter 检测硬件, 不分支
        gpu_available = self._adapter.detect()

        self._stats["device_type"] = self._adapter.get_device_type()
        dtype = self._adapter.get_dtype()
        self._stats["dtype_used"] = str(dtype) if dtype else "fp32"

        if gpu_available:
            logger.info("[P213] 混合精度已启用 (device=%s, dtype=%s)",
                        self._adapter.get_device_name(),
                        self.dtype_str)
        else:
            logger.info("[P213] 无 GPU, CPU fp32 模式 (统一降级)")

        self._setup_done = True
        return gpu_available

    @contextlib.contextmanager
    def autocast_context(self):
        """[P213] 混合精度上下文 — 统一接口, 不关心硬件

        底层自动:
            - GPU (XPU/CUDA) → bfloat16 autocast
            - CPU → 空上下文 (无混合精度)
        """
        if not self._setup_done:
            self.setup()

        self._stats["autocast_calls"] += 1

        # [P213] 统一: 通过 DeviceAdapter.autocast, 不分支
        with self._adapter.autocast():
            yield

    def get_device(self) -> str:
        """获取当前设备名称 (统一接口)"""
        return self._adapter.get_device_name()

    def to_device(self, tensor_or_module: Any) -> Any:
        """[P213] 将张量或模块移动到设备 — 统一接口"""
        return self._adapter.to_device(tensor_or_module)

    def get_stats(self) -> dict:
        """获取统计"""
        return {
            **self._stats,
            **self._adapter.get_stats(),
            "setup_done": self._setup_done,
            "unified": True,  # [P213] 标记: 已统一化
        }

    def is_gpu_active(self) -> bool:
        """GPU 是否已激活 (统一接口, 不区分 XPU/CUDA)"""
        return self._adapter.is_gpu_available()


# [P211→P213] 向后兼容: 保留 XPUBFloat16Manager 名称
XPUBFloat16Manager = MixedPrecisionManager
