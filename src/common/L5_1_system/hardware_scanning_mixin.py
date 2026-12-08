# -*- coding: utf-8 -*-
"""
HardwareScanningMixin — 硬件扫描 Mixin
=====================================

负责硬件环境扫描（CPU/GPU/NPU）的方法。

包含的方法：
- scan_hardware(): 扫描硬件环境（CPU/GPU/NPU）
- _detect_npu(): 多后端NPU检测：wmi → PowerShell → torch推断

创建时间：2026-09-18
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class HardwareScanningMixin:
    """硬件扫描 Mixin"""

    def scan_hardware(self) -> Dict[str, Any]:
        """扫描硬件环境（CPU/GPU/NPU）

        Returns:
            hardware_info: 硬件信息字典
        """
        import platform

        info = {
            "cpu": platform.processor(),
            "os": platform.system(),
            "python": platform.python_version(),
        }

        # GPU检测（Intel Arc XPU）— [P502-v8] 驱动 API 抽象统一入口（禁直调 torch.xpu）
        from common.L4_0_engines.hardware.compute_abstraction import get_backend_api
        xpu = get_backend_api("xpu")
        if xpu.is_available():
            info["gpu"] = "Intel Arc (XPU)"
            info["gpu_count"] = xpu.device_count()
            info["gpu_memory_gb"] = round(
                (xpu.get_properties(0).get("total_memory") or 0) / 1024**3, 1
            )
            self.device = "xpu"
            logger.info("GPU: %s x%d, %.1fGB",
                       info["gpu"], info["gpu_count"], info["gpu_memory_gb"])
        else:
            info["gpu"] = "None"
            logger.warning("未检测到GPU，使用CPU")

        # NPU检测（多后端降级）
        info["npu"] = self._detect_npu()

        self.hardware_info = info
        return info

    def _detect_npu(self) -> str:
        """多后端NPU检测：wmi → PowerShell → torch推断"""
        # 后端1: wmi库
        try:
            import wmi
            c = wmi.WMI()
            for controller in c.Win32_VideoController():
                if "NPU" in controller.Name or "Neural" in controller.Name:
                    return f"detected: {controller.Name}"
            return "not_detected_wmi"
        except ImportError as e:
            logger.debug("_detect_npu 操作失败: %s", e)
        except Exception as e:
            logger.debug("wmi NPU检测失败: %s", e)

        # 后端2: PowerShell Get-CimInstance
        try:
            import subprocess
            result = subprocess.run(
                ["powershell", "-Command",
                 "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                capture_output=True, text=True, timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # [P879] 弹窗治理延续：NPU 探测 powershell 不弹窗
            )
            if "NPU" in result.stdout or "Neural" in result.stdout:
                return "detected_powershell"
            return "not_detected_powershell"
        except Exception as e:
            logger.debug("PowerShell NPU检测失败: %s", e)

        return "unknown"
