# -*- coding: utf-8 -*-
"""
统一注意力机制 - 硬件优化配置

从 unified_attention.py 拆分，处理硬件检测和优化参数
"""

import platform
from typing import Dict, Any


from common.L3_0_base import BaseModule
from common.L1_0_definitions.strict_init import handle_init_error
import logging
_logger = logging.getLogger(__name__)
class HardwareOptimizationConfig(BaseModule):
    """硬件优化配置"""

    def __init__(self):
        self.is_intel_gpu = False
        self.is_intel_npu = False
        self.is_intel_cpu = False
        self.gpu_memory_gb = 0
        self.cpu_cores = 4
        self._detect_hardware()

    def _detect_hardware(self):
        """检测硬件配置"""
        if platform.system() == 'Windows':
            try:
                # [R4 2026-12-02] 旧版起子进程调 `wmic cpu get Name`；当前系统 wmic 缺失
                # → FileNotFoundError WinError 2。改用 platform.processor() 取 CPU 标识，
                # 不再依赖外部 wmic 命令。
                self.is_intel_cpu = 'Intel' in platform.processor()
            except Exception as e:  # noqa: BLE001
                handle_init_error("attention_hw_cpu_probe", e, logger=_logger)
                _logger.debug("_detect_hardware 执行失败: %s", e)

        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                self.is_intel_gpu = 'Intel' in gpu_name or 'Arc' in gpu_name
                if self.is_intel_gpu:
                    self.gpu_memory_gb = torch.cuda.get_device_properties(
                        0).total_memory / (1024**3)
        except Exception as e:  # noqa: BLE001
            handle_init_error("attention_hw_gpu_probe", e, logger=_logger)
            _logger.debug("_detect_hardware 执行失败: %s", e)

        try:
            self.is_intel_npu = True
        except ImportError as e:
            _logger.debug("_detect_hardware 执行失败: %s", e)
            self.is_intel_npu = False

    def get_optimization_params(self, model_type: str = 'cnn') -> Dict[str, Any]:
        """获取优化参数"""
        params = {
            'use_block_attn': True,
            'block_size': 8,
            'use_amp': False,
            'precision': 'float32',
            'batch_size': 1
        }

        if self.is_intel_gpu:
            params['use_amp'] = True
            params['precision'] = 'mixed'
            params['batch_size'] = min(4, max(1, int(self.gpu_memory_gb // 2)))
            if model_type == 'transformer':
                params['block_size'] = 4
        elif self.is_intel_npu:
            params['precision'] = 'int8'
            params['block_size'] = 4
            params['batch_size'] = 2
        elif self.is_intel_cpu:
            params['block_size'] = 4
            params['batch_size'] = 1

        return params
