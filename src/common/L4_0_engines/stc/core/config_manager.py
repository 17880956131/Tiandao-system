"""
STC配置管理器
管理STC框架的配置信息
"""

import logging
import json
import yaml
import os
from typing import Dict, Any, List
from common.L3_0_base import BaseModule
_logger = logging.getLogger(__name__)


class STCConfigManager(BaseModule):
    """STC配置管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config: Dict[str, Any] = {}
        self.config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'stc_config.json')
        
        # 默认配置
        self.default_config = {
            'stc': {
                'version': '1.0.0',
                'name': 'STC Standard Template Construction Framework',
                'description': '标准化建造模板框架'
            },
            'execution': {
                'max_workers': 4,
                'timeout': 300,
                'retry_count': 3
            },
            'tasks': {
                'max_pending_tasks': 100,
                'cleanup_interval': 3600,
                'scheduling_primitives_enabled': False,
                'queue_full_policy': 'reject'
            },
            'templates': {
                'template_directory': 'templates',
                'cache_enabled': True
            },
            'logging': {
                'level': 'INFO',
                'file': 'stc.log'
            }
        }
    
    async def load_config(self) -> bool:
        """加载配置"""
        try:
            # 确保配置目录存在
            config_dir = os.path.dirname(self.config_path)
            if not os.path.exists(config_dir):
                os.makedirs(config_dir)
            
            # 加载配置文件
            if os.path.exists(self.config_path):
                self.config = self._load_config_file(self.config_path)
                self.logger.info(f"配置文件加载成功: {self.config_path}")
            else:
                # 使用默认配置
                self.config = self.default_config.copy()
                await self.save_config()
                self.logger.info(f"使用默认配置并保存到: {self.config_path}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"加载配置失败: {str(e)}")
            # 使用默认配置
            self.config = self.default_config.copy()
            return False
    
    def _load_config_file(self, file_path: str) -> Dict[str, Any]:
        """加载单个配置文件,支持JSON和YAML格式"""
        _, ext = os.path.splitext(file_path.lower())
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                if ext in ['.json']:
                    return json.load(f)
                elif ext in ['.yaml', '.yml']:
                    return yaml.safe_load(f) or {}
                else:
                    raise ValueError(f"不支持的配置文件格式: {ext}")
        except Exception as e:
            self.logger.error(f"加载配置文件失败 {file_path}: {e}")
            raise
    
    async def load_configs_iteratively(self, config_files: List[str], 
                                     merge_strategy: str = 'overlay') -> bool:
        """
        迭代加载多个配置文件,支持叠加合并
        
        Args:
            config_files: 配置文件路径列表
            merge_strategy: 合并策略 ('overlay', 'deep_merge')
            
        Returns:
            是否加载成功
        """
        try:
            self.logger.info(f"开始迭代加载配置文件,共 {len(config_files)} 个文件")
            
            # 初始化配置
            self.config = self.default_config.copy()
            
            for config_file in config_files:
                if os.path.exists(config_file):
                    file_config = self._load_config_file(config_file)
                    self._merge_config(file_config, merge_strategy)
                    self.logger.info(f"配置文件加载并合并成功: {config_file}")
                else:
                    self.logger.warning(f"配置文件不存在: {config_file}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"迭代加载配置失败: {str(e)}")
            # 使用默认配置
            self.config = self.default_config.copy()
            return False
    
    def _merge_config(self, new_config: Dict[str, Any], strategy: str = 'overlay'):
        """合并配置"""
        if strategy == 'overlay':
            # 简单覆盖合并
            self.config.update(new_config)
        elif strategy == 'deep_merge':
            # 深度合并
            self._deep_merge(self.config, new_config)
        else:
            raise ValueError(f"不支持的合并策略: {strategy}")
    
    def _deep_merge(self, dest: Dict[str, Any], src: Dict[str, Any]):
        """深度合并配置"""
        for key, value in src.items():
            if key in dest and isinstance(dest[key], dict) and isinstance(value, dict):
                self._deep_merge(dest[key], value)
            else:
                dest[key] = value
    
    async def save_config(self) -> bool:
        """保存配置"""
        try:
            config_dir = os.path.dirname(self.config_path)
            if not os.path.exists(config_dir):
                os.makedirs(config_dir)
            
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"配置保存成功: {self.config_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"保存配置失败: {str(e)}")
            return False
    
    def get_config(self, key: str = None, default: Any = None) -> Any:
        """获取配置"""
        if key is None:
            return self.config
        
        # 支持嵌套键访问,如 'execution.max_workers'
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError) as e:
            _logger.warning("get_config 执行失败: %s", e)
            return default
    
    def set_config(self, key: str, value: Any) -> bool:
        """设置配置"""
        try:
            # 支持嵌套键设置,如 'execution.max_workers'
            keys = key.split('.')
            config = self.config
            
            for k in keys[:-1]:
                if k not in config:
                    config[k] = {}
                config = config[k]
            
            config[keys[-1]] = value
            return True
            
        except Exception as e:
            self.logger.error(f"设置配置失败: {str(e)}")
            return False
    
    def get_execution_config(self) -> Dict[str, Any]:
        """获取执行配置"""
        return self.get_config('execution', {})
    
    def get_tasks_config(self) -> Dict[str, Any]:
        """获取任务配置"""
        return self.get_config('tasks', {})
    
    def get_templates_config(self) -> Dict[str, Any]:
        """获取模板配置"""
        return self.get_config('templates', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """获取日志配置"""
        return self.get_config('logging', {})
    
    def validate_config(self) -> Dict[str, Any]:
        """验证配置的有效性"""
        validation = {
            'valid': True,
            'issues': [],
            'warnings': []
        }
        
        try:
            # 验证必要的配置项
            required_sections = ['stc', 'execution', 'tasks', 'templates', 'logging']
            for section in required_sections:
                if section not in self.config:
                    validation['issues'].append(f"缺少必要的配置节: {section}")
                    validation['valid'] = False
            
            # 验证执行配置
            execution_config = self.get_execution_config()
            if execution_config.get('max_workers', 0) < 1:
                validation['warnings'].append("max_workers 应该大于等于 1")
            
            if execution_config.get('timeout', 0) < 0:
                validation['issues'].append("timeout 不能为负数")
                validation['valid'] = False
            
            # 验证日志配置
            logging_config = self.get_logging_config()
            valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
            log_level = logging_config.get('level', 'INFO').upper()
            if log_level not in valid_log_levels:
                validation['warnings'].append(f"日志级别 {log_level} 不是有效的级别")
            
        except Exception as e:
            validation['issues'].append(f"配置验证异常: {str(e)}")
            validation['valid'] = False
        
        return validation
    
    def get_config_diff(self, other_config: Dict[str, Any]) -> Dict[str, Any]:
        """比较配置差异"""
        diff = {
            'added': {},
            'removed': {},
            'modified': {}
        }
        
        # 检查当前配置中有但其他配置中没有的项
        for key, value in self.config.items():
            if key not in other_config:
                diff['added'][key] = value
            elif isinstance(value, dict) and isinstance(other_config.get(key), dict):
                # 递归比较字典
                sub_diff = self._compare_dicts(value, other_config[key])
                if sub_diff['added'] or sub_diff['removed'] or sub_diff['modified']:
                    diff['modified'][key] = sub_diff
        
        # 检查其他配置中有但当前配置中没有的项
        for key, value in other_config.items():
            if key not in self.config:
                diff['removed'][key] = value
        
        return diff
    
    def _compare_dicts(self, dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
        """比较两个字典的差异"""
        diff = {
            'added': {},
            'removed': {},
            'modified': {}
        }
        
        for key, value1 in dict1.items():
            if key not in dict2:
                diff['added'][key] = value1
            elif isinstance(value1, dict) and isinstance(dict2.get(key), dict):
                sub_diff = self._compare_dicts(value1, dict2[key])
                if sub_diff['added'] or sub_diff['removed'] or sub_diff['modified']:
                    diff['modified'][key] = sub_diff
            elif value1 != dict2.get(key):
                diff['modified'][key] = {
                    'old': dict2.get(key),
                    'new': value1
                }
        
        for key, value2 in dict2.items():
            if key not in dict1:
                diff['removed'][key] = value2
        
        return diff


# 全局配置管理器实例
config_manager = STCConfigManager()


def get_config_manager() -> STCConfigManager:
    """获取配置管理器实例"""
    return config_manager
