#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成流程配置管理器
负责加载和管理统一的模型对接流程配置
"""

import yaml
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

logger = logging.getLogger(__name__)

from common.L1_0_definitions.constants.path_constants import INTEGRATION_FLOW_FILE


def _resolve_default_config_path() -> str:
    """解析默认配置文件路径（路由优先 + L8 降级）

    P327: 配置路由优先（迁移后 configs/model/cognitive/integration_flow.yaml 已不在根目录），
    路由失败时回退 path_constants 常量，保证降级可用。
    """
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("integration_flow", required=False)
        if routed and Path(routed).exists():
            return routed
    except Exception as e:
        logger.debug("_resolve_default_config_path 执行失败: %s", e)
    return str(INTEGRATION_FLOW_FILE)


# 默认配置文件路径
DEFAULT_CONFIG_PATH = _resolve_default_config_path()


from common.L3_0_base import BaseModule
class IntegrationFlowConfig(BaseModule):
    """
    集成流程配置管理器
    
    负责加载、解析和管理统一的模型对接流程配置文件
    """
    
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = Path(config_path)
        self.config = {}
        self._loaded = False
        
    def load_config(self) -> bool:
        """
        加载配置文件
        
        Returns:
            是否加载成功
        """
        try:
            if not self.config_path.exists():
                logger.warning(f"配置文件不存在: {self.config_path}")
                return False
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            
            self._loaded = True
            logger.info(f"集成流程配置加载成功: {self.config_path}")
            return True
            
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return False
    
    def get_config(self) -> Dict[str, Any]:
        """
        获取完整配置
        
        Returns:
            配置字典
        """
        if not self._loaded:
            self.load_config()
        return self.config
    
    def get_version(self) -> str:
        """
        获取配置版本
        
        Returns:
            版本字符串
        """
        return self.config.get('version', '1.0.0')
    
    # ==================== 全局设置 ====================
    
    def is_enabled(self) -> bool:
        """是否启用集成流程"""
        return self.config.get('global', {}).get('enabled', True)
    
    def get_execution_mode(self) -> str:
        """获取执行模式"""
        return self.config.get('global', {}).get('execution_mode', 'hybrid')
    
    def get_max_concurrent_tasks(self) -> int:
        """获取最大并发任务数"""
        return self.config.get('global', {}).get('max_concurrent_tasks', 10)
    
    def get_task_timeout(self) -> int:
        """获取任务超时时间(秒)"""
        return self.config.get('global', {}).get('task_timeout', 30)
    
    def is_branch_prediction_enabled(self) -> bool:
        """是否启用分支预测"""
        return self.config.get('global', {}).get('enable_branch_prediction', True)
    
    def is_feedback_learning_enabled(self) -> bool:
        """是否启用反馈学习"""
        return self.config.get('global', {}).get('enable_feedback_learning', True)
    
    def get_confidence_threshold(self) -> float:
        """获取默认置信度阈值"""
        return self.config.get('global', {}).get('confidence_threshold', 0.6)
    
    # ==================== 任务类型 ====================
    
    def get_task_types(self) -> Dict[str, Dict[str, Any]]:
        """获取所有任务类型定义"""
        return self.config.get('task_types', {})
    
    def get_task_type_config(self, task_type: str) -> Optional[Dict[str, Any]]:
        """
        获取指定任务类型的配置
        
        Args:
            task_type: 任务类型
            
        Returns:
            任务类型配置
        """
        return self.config.get('task_types', {}).get(task_type)
    
    def get_supported_models_for_task(self, task_type: str) -> List[str]:
        """
        获取指定任务类型支持的模型列表
        
        Args:
            task_type: 任务类型
            
        Returns:
            模型ID列表
        """
        task_config = self.get_task_type_config(task_type)
        return task_config.get('supported_models', []) if task_config else []
    
    # ==================== 路由规则 ====================
    
    def get_routing_rules(self) -> Dict[str, Any]:
        """获取路由规则"""
        return self.config.get('routing_rules', {})
    
    def get_default_routing_strategy(self) -> str:
        """获取默认路由策略"""
        return self.config.get('routing_rules', {}).get('default', {}).get('strategy', 'priority')
    
    def get_task_routing_config(self, task_type: str) -> Optional[Dict[str, Any]]:
        """
        获取指定任务类型的路由配置
        
        Args:
            task_type: 任务类型
            
        Returns:
            路由配置
        """
        return self.config.get('routing_rules', {}).get('task_routing', {}).get(task_type)
    
    def get_models_for_task(self, task_type: str) -> List[str]:
        """
        获取指定任务类型的模型列表
        
        Args:
            task_type: 任务类型
            
        Returns:
            模型ID列表
        """
        routing_config = self.get_task_routing_config(task_type)
        return routing_config.get('models', []) if routing_config else []
    
    def get_model_weights_for_task(self, task_type: str) -> List[float]:
        """
        获取指定任务类型的模型权重
        
        Args:
            task_type: 任务类型
            
        Returns:
            权重列表
        """
        routing_config = self.get_task_routing_config(task_type)
        return routing_config.get('weights', []) if routing_config else []
    
    def get_fallback_rules(self) -> Dict[str, Any]:
        """获取回退规则"""
        return self.config.get('routing_rules', {}).get('fallback_rules', {})
    
    # ==================== 执行流程 ====================
    
    def get_execution_flows(self) -> Dict[str, Dict[str, Any]]:
        """获取所有执行流程定义"""
        return self.config.get('execution_flows', {})
    
    def get_execution_flow(self, flow_name: str) -> Optional[Dict[str, Any]]:
        """
        获取指定执行流程的定义
        
        Args:
            flow_name: 流程名称
            
        Returns:
            流程定义
        """
        return self.config.get('execution_flows', {}).get(flow_name)
    
    def get_flow_phases(self, flow_name: str) -> List[str]:
        """
        获取指定流程的阶段列表
        
        Args:
            flow_name: 流程名称
            
        Returns:
            阶段名称列表
        """
        flow = self.get_execution_flow(flow_name)
        return list(flow.get('phases', {}).keys()) if flow else []
    
    def get_phase_steps(self, flow_name: str, phase_name: str) -> List[str]:
        """
        获取指定阶段的步骤列表
        
        Args:
            flow_name: 流程名称
            phase_name: 阶段名称
            
        Returns:
            步骤列表
        """
        flow = self.get_execution_flow(flow_name)
        if not flow:
            return []
        phase = flow.get('phases', {}).get(phase_name)
        return phase.get('steps', []) if phase else []
    
    # ==================== 分支预测配置 ====================
    
    def get_branch_prediction_config(self) -> Dict[str, Any]:
        """获取分支预测配置"""
        return self.config.get('branch_prediction', {})
    
    def get_bhb_config(self) -> Dict[str, Any]:
        """获取分支历史缓冲区配置"""
        return self.config.get('branch_prediction', {}).get('branch_history_buffer', {})
    
    def get_btb_config(self) -> Dict[str, Any]:
        """获取分支目标缓冲区配置"""
        return self.config.get('branch_prediction', {}).get('branch_target_buffer', {})
    
    def get_fusion_weights(self) -> Dict[str, float]:
        """获取预测融合权重"""
        return self.config.get('branch_prediction', {}).get('fusion_weights', {})
    
    def get_confidence_thresholds(self) -> Dict[str, float]:
        """获取置信度阈值配置"""
        return self.config.get('branch_prediction', {}).get('confidence_thresholds', {})
    
    def get_predefined_branch_points(self) -> Dict[str, Dict[str, Any]]:
        """获取预定义分支点"""
        return self.config.get('branch_prediction', {}).get('predefined_branch_points', {})
    
    # ==================== 集成策略 ====================
    
    def get_integration_strategy(self) -> Dict[str, Any]:
        """获取集成策略配置"""
        return self.config.get('integration_strategy', {})
    
    def get_universal_subspace_config(self) -> Dict[str, Any]:
        """获取通用子空间配置"""
        return self.config.get('integration_strategy', {}).get('universal_subspace', {})
    
    def get_knowledge_transfer_config(self) -> Dict[str, Any]:
        """获取知识迁移配置"""
        return self.config.get('integration_strategy', {}).get('knowledge_transfer', {})
    
    def get_resource_allocation(self) -> Dict[str, Any]:
        """获取资源分配配置"""
        return self.config.get('integration_strategy', {}).get('resource_allocation', {})
    
    # ==================== 监控配置 ====================
    
    def get_monitoring_config(self) -> Dict[str, Any]:
        """获取监控配置"""
        return self.config.get('monitoring', {})
    
    def get_performance_metrics(self) -> List[str]:
        """获取性能指标列表"""
        return self.config.get('monitoring', {}).get('performance', {}).get('metrics', [])
    
    def get_logging_config(self) -> Dict[str, Any]:
        """获取日志配置"""
        return self.config.get('monitoring', {}).get('logging', {})
    
    # ==================== 错误处理配置 ====================
    
    def get_error_handling_config(self) -> Dict[str, Any]:
        """获取错误处理配置"""
        return self.config.get('error_handling', {})
    
    def get_circuit_breaker_config(self) -> Dict[str, Any]:
        """获取熔断机制配置"""
        return self.config.get('error_handling', {}).get('circuit_breaker', {})
    
    # ==================== 开发配置 ====================
    
    def is_debug_mode(self) -> bool:
        """是否启用调试模式"""
        return self.config.get('development', {}).get('debug_mode', False)
    
    def is_test_mode(self) -> bool:
        """是否启用测试模式"""
        return self.config.get('development', {}).get('test_mode', {}).get('enabled', False)


# 全局配置实例
_global_config = None


def get_integration_flow_config(config_path: str = DEFAULT_CONFIG_PATH) -> IntegrationFlowConfig:
    """
    获取集成流程配置实例（单例）
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置管理器实例
    """
    global _global_config
    
    if _global_config is None:
        _global_config = IntegrationFlowConfig(config_path)
        _global_config.load_config()
    
    return _global_config


def reload_config() -> bool:
    """
    重新加载配置
    
    Returns:
        是否加载成功
    """
    global _global_config
    
    if _global_config is not None:
        return _global_config.load_config()
    
    return False


__all__ = [
    'IntegrationFlowConfig',
    'get_integration_flow_config',
    'reload_config'
]

