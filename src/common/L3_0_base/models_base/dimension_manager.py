# -*- coding: utf-8 -*-
"""
dimension_manager.py
动态维度自适应配置管理器

负责读取、验证、管理和应用维度配置，解决项目中所有模型的维度问题。
"""

import yaml
import os
import copy
import torch
from typing import Dict, Any, Optional, Union, List

from common.L3_0_base.base.module.module import BaseModule
from ._types import HardwareProfile, DimensionTaskType, DimensionConfig


import logging
_logger = logging.getLogger(__name__)

from common.L1_0_definitions.strict_init import handle_init_error
def _resolve_config_path() -> str:
    """解析维度配置路径：路由优先，失败回退字面量"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("dimension", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:  # noqa: BLE001
        handle_init_error("dimension_config_path", e, logger=_logger)
        _logger.debug("_resolve_config_path 操作失败: %s", e)
    return "configs/dimension_config.yaml"


class DimensionManager(BaseModule):
    """
    动态维度自适应配置管理器
    
    功能：
    1. 从配置文件加载维度参数
    2. 根据硬件配置自动调整维度
    3. 根据任务类型自动适配维度
    4. 验证维度配置的一致性
    5. 提供统一的维度访问接口
    """
    
    _config: Dict[str, Any] = {}
    _current_profile: HardwareProfile = HardwareProfile.MEDIUM
    _current_task: DimensionTaskType = DimensionTaskType.CLASSIFICATION
    
    def __init__(self):
        super().__init__(name="dimension_manager", config=None)
    
    def initialize(self, config_path: str = None):
        """初始化维度管理器"""
        if config_path is None:
            config_path = _resolve_config_path()
        self._load_config(config_path)
        self._detect_hardware()
        print("🚀 维度管理器初始化完成")
        print(f"   - 硬件配置: {self._current_profile.value}")
        print(f"   - 默认任务类型: {self._current_task.value}")
    
    def _load_config(self, config_path: str):
        """加载维度配置文件"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"维度配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
    
    def _detect_hardware(self):
        """自动检测硬件配置"""
        try:
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                if gpu_memory > 10 * 1024**3:  # >10GB
                    self._current_profile = HardwareProfile.HIGH
                elif gpu_memory > 4 * 1024**3:  # >4GB
                    self._current_profile = HardwareProfile.MEDIUM
                else:
                    self._current_profile = HardwareProfile.LOW
            else:
                if os.name == "nt":
                    # [P515 修复] Windows ctypes 直读（去 psutil）
                    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                    _st = _w32.mem_status()
                    _mem_total = (_st[0] if _st else 0)
                else:
                    import psutil
                    _mem_total = psutil.virtual_memory().total
                if _mem_total > 32 * 1024**3:  # >32GB
                    self._current_profile = HardwareProfile.HIGH
                elif _mem_total > 16 * 1024**3:  # >16GB
                    self._current_profile = HardwareProfile.MEDIUM
                else:
                    self._current_profile = HardwareProfile.LOW
        except Exception as e:  # noqa: BLE001
            handle_init_error("dimension_hw_probe", e, logger=_logger)
            self._current_profile = HardwareProfile.MEDIUM
    
    def set_hardware_profile(self, profile: Union[HardwareProfile, str]):
        """设置硬件配置"""
        if isinstance(profile, str):
            profile = HardwareProfile(profile.lower())
        self._current_profile = profile
    
    def set_task_type(self, task: Union[DimensionTaskType, str]):
        """设置任务类型"""
        if isinstance(task, str):
            task = DimensionTaskType(task.lower())
        self._current_task = task
    
    def get_config(self, section: str, sub_section: Optional[str] = None) -> Dict[str, Any]:
        """获取指定部分的配置"""
        config = self._config.get(section, {})
        if sub_section:
            config = config.get(sub_section, {})
        return config
    
    def get_transformer_config(self, variant: str = "standard") -> Dict[str, Any]:
        """获取Transformer配置"""
        base_config = self.get_config("transformer", variant)
        return self._apply_adaptations(base_config)
    
    def get_neural_config(self, model_type: str) -> Dict[str, Any]:
        """获取神经网络配置"""
        base_config = self.get_config("neural", model_type)
        return self._apply_adaptations(base_config)
    
    def get_spiking_config(self, model_type: str) -> Dict[str, Any]:
        """获取脉冲神经网络配置"""
        base_config = self.get_config("spiking", model_type)
        return self._apply_adaptations(base_config)
    
    def get_cognitive_config(self, model_type: str) -> Dict[str, Any]:
        """获取认知模型配置"""
        base_config = self.get_config("cognitive", model_type)
        return self._apply_adaptations(base_config)
    
    def get_multimodal_config(self) -> Dict[str, Any]:
        """获取多模态配置"""
        return self.get_config("multimodal")
    
    def get_universal_subspace_config(self) -> Dict[str, Any]:
        """获取通用子空间配置"""
        return self.get_config("universal_subspace")
    
    def get_global_dim(self, key: str) -> Any:
        """获取全局维度参数"""
        return self._config.get("global", {}).get(key)
    
    def _apply_adaptations(self, base_config: Dict[str, Any]) -> Dict[str, Any]:
        """应用硬件和任务适配"""
        config = copy.deepcopy(base_config)
        
        # 应用硬件适配 - 直接使用硬件配置中的维度值（如果存在）
        hardware_config = self.get_config("hardware_profiles", self._current_profile.value)
        
        # 优先使用硬件配置中的显式维度值
        for key in ['d_model', 'num_heads', 'num_layers', 'batch_size']:
            if key in hardware_config and key in config:
                config[key] = hardware_config[key]
        
        # 使用乘数缩放其他维度参数
        multiplier = hardware_config.get("multiplier", 1.0)
        dim_keys = ['d_k', 'd_v', 'd_ff', 'hidden_dim', 'state_dim', 'fusion_dim']
        for key in dim_keys:
            if key in config:
                if isinstance(config[key], int):
                    config[key] = int(config[key] * multiplier)
                elif isinstance(config[key], list):
                    config[key] = [int(d * multiplier) for d in config[key]]
        
        # 应用任务适配（任务特定参数）
        task_config = self.get_config("task_adaptation", self._current_task.value)
        task_specific_keys = ['dropout']  # 任务适配只覆盖这些特定参数
        for key in task_specific_keys:
            if key in task_config and key in config:
                config[key] = task_config[key]
        
        # 应用维度推导规则
        config = self._apply_derivation_rules(config)
        
        # 应用约束
        config = self._apply_constraints(config)
        
        return config
    
    def _apply_derivation_rules(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """应用维度推导规则"""
        rules = self.get_config("derivation_rules")
        
        if 'd_model' in config:
            d_model = config['d_model']
            
            # 推导 d_ff
            if 'd_ff' not in config and 'd_ff' in rules:
                d_ff = d_model * 4
                d_ff = max(rules['d_ff'].get('min', 1024), d_ff)
                d_ff = min(rules['d_ff'].get('max', 8192), d_ff)
                config['d_ff'] = d_ff
            
            # 推导 num_heads
            if 'num_heads' not in config and 'num_heads' in rules:
                num_heads = d_model // 64
                config['num_heads'] = max(4, min(16, num_heads))
            
            # 推导 d_k
            if 'd_k' not in config and 'num_heads' in config:
                config['d_k'] = d_model // config['num_heads']
        
        return config
    
    def _apply_constraints(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """应用维度约束"""
        self.get_config("derivation_rules")
        
        # 确保 num_heads 能整除 d_model
        if 'd_model' in config and 'num_heads' in config:
            d_model = config['d_model']
            num_heads = config['num_heads']
            
            while d_model % num_heads != 0:
                num_heads -= 1
                if num_heads < 1:
                    num_heads = 1
                    break
            
            config['num_heads'] = num_heads
            config['d_k'] = d_model // num_heads
        
        return config
    
    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        """验证配置的一致性"""
        errors = []
        
        # 检查 d_model 和 num_heads 的关系
        if 'd_model' in config and 'num_heads' in config:
            if config['d_model'] % config['num_heads'] != 0:
                errors.append(f"d_model({config['d_model']}) 不能被 num_heads({config['num_heads']}) 整除")
        
        # 检查 d_k 是否合理
        if 'd_k' in config:
            if config['d_k'] < 16:
                errors.append(f"d_k({config['d_k']}) 过小，最小应为 16")
            if config['d_k'] > 128:
                errors.append(f"d_k({config['d_k']}) 过大，最大应为 128")
        
        # 检查 num_heads 范围
        if 'num_heads' in config:
            if config['num_heads'] < 1:
                errors.append(f"num_heads({config['num_heads']}) 必须大于 0")
            if config['num_heads'] > 32:
                errors.append(f"num_heads({config['num_heads']}) 过大，最大应为 32")
        
        # 检查 d_ff 是 d_model 的合理倍数
        if 'd_model' in config and 'd_ff' in config:
            ratio = config['d_ff'] / config['d_model']
            if ratio < 2 or ratio > 8:
                errors.append(f"d_ff({config['d_ff']}) 应该是 d_model({config['d_model']}) 的 2-8 倍")
        
        return errors
    
    def validate_all(self) -> Dict[str, List[str]]:
        """验证所有配置"""
        results = {}
        
        # 验证所有Transformer配置
        for variant in ['standard', 'four_head', 'large', 'small']:
            config = self.get_config("transformer", variant)
            errors = self.validate_config(config)
            if errors:
                results[f'transformer.{variant}'] = errors
        
        # 验证神经网络配置
        for model_type in ['mlp', 'cnn', 'rnn', 'gpt']:
            config = self.get_config("neural", model_type)
            errors = self.validate_config(config)
            if errors:
                results[f'neural.{model_type}'] = errors
        
        return results
    
    def get_dimension_config(self) -> DimensionConfig:
        """获取维度配置数据类"""
        tf_config = self.get_transformer_config("standard")
        
        return DimensionConfig(
            d_model=tf_config.get('d_model', 512),
            d_k=tf_config.get('d_k', 64),
            d_v=tf_config.get('d_v', 64),
            num_heads=tf_config.get('num_heads', 8),
            num_layers=tf_config.get('num_layers', 6),
            d_ff=tf_config.get('d_ff', 2048),
            dropout=tf_config.get('dropout', 0.1),
            max_seq_len=tf_config.get('max_seq_len', 512),
            vocab_size=tf_config.get('vocab_size', 50000),
            batch_size=self.get_config("hardware_profiles", self._current_profile.value).get('batch_size', 16)
        )
    
    def build_model(self, model_class, **kwargs) -> Any:
        """使用当前配置构建模型"""
        dim_config = self.get_dimension_config()
        
        # 将维度配置转换为模型参数
        model_kwargs = {}
        for key in ['d_model', 'd_k', 'd_v', 'num_heads', 'num_layers', 'dropout']:
            if key in kwargs:
                model_kwargs[key] = kwargs[key]
            else:
                model_kwargs[key] = getattr(dim_config, key)
        
        model_kwargs.update(kwargs)
        return model_class(**model_kwargs)
    
    def __repr__(self):
        return f"DimensionManager(profile={self._current_profile.value}, task={self._current_task.value})"


# 模块级单例
_dim_instance = None


def get_dimension_manager() -> DimensionManager:
    """获取维度管理器实例"""
    global _dim_instance
    if _dim_instance is None:
        _dim_instance = DimensionManager()
    return _dim_instance


if __name__ == "__main__":
    print("="*70)
    print("🧠 动态维度自适应配置管理器")
    print("="*70)
    
    dm = get_dimension_manager()
    dm.initialize()
    
    print("\n📊 当前硬件配置:", dm._current_profile.value)
    
    print("\n🔧 Transformer标准配置:")
    tf_config = dm.get_transformer_config("standard")
    for k, v in tf_config.items():
        print(f"   {k}: {v}")
    
    print("\n🔧 四头注意力配置:")
    fh_config = dm.get_transformer_config("four_head")
    for k, v in fh_config.items():
        print(f"   {k}: {v}")
    
    print("\n🔧 硬件配置 (high):")
    hw_config = dm.get_config("hardware_profiles", "high")
    for k, v in hw_config.items():
        print(f"   {k}: {v}")
    
    print("\n✅ 配置验证结果:")
    errors = dm.validate_all()
    if errors:
        for section, errs in errors.items():
            print(f"   ❌ {section}:")
            for err in errs:
                print(f"      - {err}")
    else:
        print("   所有配置验证通过！")
    
    print("\n🎉 维度管理器测试完成！")