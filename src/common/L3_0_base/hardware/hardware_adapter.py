"""
[P155 硬件自适应配置]
根据硬件资源自动调整模型配置
支持GPU显存、CPU核心数、内存大小的探测和自适应调整
"""

import os
import logging

_logger = logging.getLogger(__name__)


class HardwareAdapter:
    """硬件适配器：探测硬件资源并自动调整模型配置"""
    
    # 硬件等级定义
    HARDWARE_LEVELS = ["small", "medium", "large", "xlarge"]
    
    def __init__(self, config=None):
        """
        初始化硬件适配器
        
        Args:
            config: 硬件自适应配置字典，来自configs/services/training/train_infer_loop.yaml的hardware_adaptive部分
        """
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        self.auto_detect = self.config.get('auto_detect', True)
        
        # 硬件阈值
        self.thresholds = self.config.get('thresholds', {
            'gpu_memory': {'small': 4.0, 'medium': 8.0, 'large': 16.0, 'xlarge': 32.0},
            'cpu_cores': {'small': 4, 'medium': 8, 'large': 16},
            'ram': {'small': 8.0, 'medium': 16.0, 'large': 32.0}
        })
        
        # 自适应策略
        self.strategy = self.config.get('strategy', {
            'd_model': {'small': 128, 'medium': 256, 'large': 512, 'xlarge': 768},
            'n_layers': {'small': 1, 'medium': 2, 'large': 4, 'xlarge': 8},
            'batch_size': {'small': 4, 'medium': 8, 'large': 16, 'xlarge': 32}
        })
        
        # 探测到的硬件信息
        self.hardware_info = {}
        self.hardware_level = "medium"  # 默认中等
    
    def detect_hardware(self):
        """
        探测硬件资源
        
        Returns:
            dict: 硬件信息字典，包含gpu_memory_gb, cpu_cores, ram_gb
        """
        if not self.enabled or not self.auto_detect:
            _logger.info("[硬件自适应] 硬件探测未启用，使用默认配置")
            return self.hardware_info
        
        _logger.info("[硬件自适应] 开始探测硬件资源...")
        
        # 1. 探测GPU显存
        gpu_memory_gb = self._detect_gpu_memory()
        
        # 2. 探测CPU核心数
        cpu_cores = self._detect_cpu_cores()
        
        # 3. 探测内存大小
        ram_gb = self._detect_ram()
        
        self.hardware_info = {
            'gpu_memory_gb': gpu_memory_gb,
            'cpu_cores': cpu_cores,
            'ram_gb': ram_gb
        }
        
        _logger.info("[硬件自适应] 硬件探测完成: GPU显存=%.1fGB, CPU核心=%d, 内存=%.1fGB",
                    gpu_memory_gb, cpu_cores, ram_gb)
        
        return self.hardware_info
    
    def _detect_gpu_memory(self):
        """探测GPU显存（GB）— 支持 CUDA（NVIDIA）与 XPU（Intel Arc，项目使用 torch+xpu 后端）"""
        try:
            import torch
            # 1. NVIDIA CUDA
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                if gpu_count > 0:
                    gpu_props = torch.cuda.get_device_properties(0)
                    total_memory_gb = gpu_props.total_memory / (1024 ** 3)
                    _logger.info("[硬件自适应] 检测到CUDA GPU: %s, 显存=%.1fGB",
                                gpu_props.name, total_memory_gb)
                    return total_memory_gb
            # 2. Intel XPU（Arc 系列，torch+xpu 版本通过 Level Zero 后端访问）
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                xpu_count = torch.xpu.device_count()
                if xpu_count > 0:
                    xpu_props = torch.xpu.get_device_properties(0)
                    total_memory_gb = xpu_props.total_memory / (1024 ** 3)
                    _logger.info("[硬件自适应] 检测到Intel XPU GPU: %s, 显存=%.1fGB",
                                xpu_props.name, total_memory_gb)
                    return total_memory_gb
            # 3. 无可用 GPU
            _logger.info("[硬件自适应] 未检测到CUDA/XPU GPU，使用CPU")
            return 0.0  # 0表示无独立GPU
        except Exception as e:
            _logger.warning("[硬件自适应] GPU显存探测失败: %s", e)
            return 0.0
    
    def _detect_cpu_cores(self):
        """探测CPU核心数"""
        try:
            cpu_cores = os.cpu_count() or 4
            _logger.info("[硬件自适应] CPU核心数: %d", cpu_cores)
            return cpu_cores
        except Exception as e:
            _logger.warning("[硬件自适应] CPU核心数探测失败: %s", e)
            return 4
    
    def _detect_ram(self):
        """探测内存大小（GB）"""
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                if not _st:
                    raise ImportError("ctypes 内存查询失败")
                ram_gb = _st[0] / (1024 ** 3)
            else:
                import psutil
                ram_gb = psutil.virtual_memory().total / (1024 ** 3)
            _logger.info("[硬件自适应] 内存大小: %.1fGB", ram_gb)
            return ram_gb
        except ImportError:
            # 如果没有psutil，使用默认值
            _logger.info("[硬件自适应] psutil未安装，使用默认内存大小16GB")
            return 16.0
        except Exception as e:
            _logger.warning("[硬件自适应] 内存大小探测失败: %s", e)
            return 16.0
    
    def determine_hardware_level(self):
        """
        根据硬件资源确定硬件等级
        
        优先级：GPU显存 > 内存 > CPU核心数
        
        Returns:
            str: 硬件等级 (small/medium/large/xlarge)
        """
        if not self.hardware_info:
            self.detect_hardware()
        
        gpu_memory = self.hardware_info.get('gpu_memory_gb', 0)
        cpu_cores = self.hardware_info.get('cpu_cores', 4)
        ram_gb = self.hardware_info.get('ram_gb', 16)
        
        # 根据GPU显存确定等级（优先级最高）
        gpu_thresholds = self.thresholds.get('gpu_memory', {})
        if gpu_memory > 0:
            if gpu_memory >= gpu_thresholds.get('xlarge', 32.0):
                level = "xlarge"
            elif gpu_memory >= gpu_thresholds.get('large', 16.0):
                level = "large"
            elif gpu_memory >= gpu_thresholds.get('medium', 8.0):
                level = "medium"
            else:
                level = "small"
        else:
            # 无独立GPU，根据内存和CPU确定等级
            ram_thresholds = self.thresholds.get('ram', {})
            cpu_thresholds = self.thresholds.get('cpu_cores', {})
            
            # 取内存和CPU的较低等级
            if ram_gb >= ram_thresholds.get('large', 32.0) and cpu_cores >= cpu_thresholds.get('large', 16):
                level = "large"
            elif ram_gb >= ram_thresholds.get('medium', 16.0) and cpu_cores >= cpu_thresholds.get('medium', 8):
                level = "medium"
            else:
                level = "small"
        
        self.hardware_level = level
        _logger.info("[硬件自适应] 硬件等级判定: %s (GPU=%.1fGB, CPU=%d核, RAM=%.1fGB)",
                    level, gpu_memory, cpu_cores, ram_gb)
        
        return level
    
    def get_adaptive_config(self):
        """
        根据硬件等级获取自适应配置
        
        Returns:
            dict: 自适应配置字典，包含d_model, n_layers, batch_size等
        """
        if not self.enabled:
            _logger.info("[硬件自适应] 未启用，使用默认配置")
            return {}
        
        if not self.hardware_info:
            self.detect_hardware()
        
        if self.hardware_level == "medium" and not self.hardware_info:
            self.determine_hardware_level()
        
        level = self.hardware_level
        
        # 根据硬件等级获取配置
        adaptive_config = {}
        for param, level_config in self.strategy.items():
            adaptive_config[param] = level_config.get(level, level_config.get('medium', 256))
        
        _logger.info("[硬件自适应] 自适应配置(等级=%s): %s", level, adaptive_config)
        
        return adaptive_config
    
    def apply_adaptive_config(self, base_config=None):
        """
        将自适应配置应用到基础配置
        
        Args:
            base_config: 基础配置字典
            
        Returns:
            dict: 合并后的配置字典
        """
        if not self.enabled:
            return base_config or {}
        
        adaptive_config = self.get_adaptive_config()
        
        if base_config is None:
            return adaptive_config
        
        # 合并配置（自适应配置覆盖基础配置）
        merged_config = base_config.copy()
        merged_config.update(adaptive_config)
        
        _logger.info("[硬件自适应] 配置合并完成，自适应参数已应用")
        
        return merged_config
    
    def get_hardware_summary(self):
        """
        获取硬件信息摘要
        
        Returns:
            str: 硬件信息摘要字符串
        """
        if not self.hardware_info:
            self.detect_hardware()
        
        summary = (
            f"硬件等级: {self.hardware_level}\n"
            f"GPU显存: {self.hardware_info.get('gpu_memory_gb', 0):.1f}GB\n"
            f"CPU核心: {self.hardware_info.get('cpu_cores', 0)}核\n"
            f"内存大小: {self.hardware_info.get('ram_gb', 0):.1f}GB"
        )
        
        return summary


# 便捷函数：快速获取自适应配置
def get_adaptive_model_config(config=None):
    """
    快速获取自适应模型配置
    
    Args:
        config: 硬件自适应配置字典
        
    Returns:
        dict: 自适应模型配置
    """
    adapter = HardwareAdapter(config)
    adapter.detect_hardware()
    adapter.determine_hardware_level()
    return adapter.get_adaptive_config()


# 便捷函数：打印硬件信息
def print_hardware_info(config=None):
    """打印硬件信息"""
    adapter = HardwareAdapter(config)
    adapter.detect_hardware()
    adapter.determine_hardware_level()
    print(adapter.get_hardware_summary())
    print(f"\n自适应配置: {adapter.get_adaptive_config()}")


if __name__ == "__main__":
    # 测试硬件自适应配置
    print_hardware_info()
