#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级参数管理系统
支持参数提取,存储,更新,查询和版本控制
与权重管理系统兼容
"""

import os
import json
import pickle
import gzip
import logging
import hashlib
from datetime import datetime
from typing import Dict, Any, List, Optional

from common.L3_0_base import BaseModule


class AdvancedParameterManager(BaseModule):
    """
    高级参数管理系统
    支持参数提取,存储,更新,查询和版本控制
    """

    def __init__(self, param_dir: str = "parameters"):
        """
        初始化参数管理器

        Args:
          param_dir: 参数文件存储目录
        """
        super().__init__(name='AdvancedParameterManager')
        self.param_dir = param_dir
        os.makedirs(self.param_dir, exist_ok=True)

        self.logger.setLevel(logging.INFO)

        # 当前参数
        self._parameters = {}
        # 版本历史
        self._version_history = {}
        # 当前版本
        self._current_version = ""
        # 已加载的文件
        self._loaded_files = []

        self.logger.info("高级参数管理器初始化完成")

    def extract_parameters(self, model_or_file: Any, output_prefix: str) -> Dict[str, str]:
        """
        从模型或参数文件中提取参数

        Args:
          model_or_file: 模型对象或参数文件路径
          output_prefix: 输出参数文件前缀

        Returns:
          提取的参数文件路径映射
        """
        self.logger.info("提取参数,输出前缀: %s", output_prefix)

        # 提取参数
        parameters = {}

        if isinstance(model_or_file, str) and os.path.exists(model_or_file):
            # 从文件中提取
            parameters = self._load_from_file(model_or_file)
        elif hasattr(model_or_file, 'state_dict'):
            # 从模型中提取
            parameters = self._extract_from_model(model_or_file)
        else:
            raise ValueError("无法从输入中提取参数")

        # 按组件分割参数
        component_params = self._split_parameters_by_component(parameters)

        # 保存每个组件的参数
        param_files = {}
        for component, params in component_params.items():
            output_path = os.path.join(
                self.param_dir, f"{output_prefix}_{component}.json.gz")
            self._save_parameters(params, output_path)
            param_files[component] = output_path
            self.logger.info("保存 %s 参数到 %s", component, output_path)

        # 创建版本
        version_id = self._create_version(component_params)
        self.logger.info("参数提取完成,版本: %s", version_id)

        return param_files

    def _load_from_file(self, file_path: str) -> Dict[str, Any]:
        """
        从文件中加载参数
        """
        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif ext == '.pth':
            import torch
            return torch.load(file_path, map_location='cpu')
        elif ext in ['.json.gz', '.pkl.gz']:
            with gzip.open(file_path, 'rb') as f:
                if ext == '.json.gz':
                    content = f.read()
                    return json.loads(content.decode('utf-8'))
                else:
                    return pickle.load(f)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

    def _extract_from_model(self, model: Any) -> Dict[str, Any]:
        """
        从模型中提取参数
        """
        parameters = {}

        # 提取模型状态字典
        if hasattr(model, 'state_dict'):
            state_dict = model.state_dict()
            # 转换为普通字典
            for name, param in state_dict.items():
                if hasattr(param, 'tolist'):
                    parameters[name] = param.tolist()
                else:
                    parameters[name] = param

        # 提取模型配置
        if hasattr(model, '__dict__'):
            config = {k: v for k, v in model.__dict__.items()
                      if not k.startswith('_') and not callable(v)}
            parameters['config'] = config

        return parameters

    def _split_parameters_by_component(self, parameters: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        按组件分割参数
        """
        component_params = {}

        for name, value in parameters.items():
            # 按第一层模块名分割
            components = name.split('.')
            if components:
                component = components[0]
                if component not in component_params:
                    component_params[component] = {}
                component_params[component][name] = value

        # 处理配置参数
        if 'config' in parameters:
            component_params['config'] = parameters['config']

        return component_params

    def _save_parameters(self, parameters: Dict[str, Any], output_path: str):
        """
        保存参数到文件
        """
        with gzip.open(output_path, 'wb') as f:
            json_str = json.dumps(parameters, indent=2, ensure_ascii=False)
            f.write(json_str.encode('utf-8'))

    def _create_version(self, parameters: Dict[str, Any]) -> str:
        """
        创建参数版本
        """
        # 生成版本ID
        version_id = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(str(parameters).encode()).hexdigest()[:8]}"

        # 保存版本
        version_file = os.path.join(
            self.param_dir, f"version_{version_id}.json")
        version_data = {
            'version_id': version_id,
            'timestamp': datetime.now().isoformat(),
            'parameters': parameters,
            'files': {}
        }

        # 记录文件路径
        for component in parameters:
            version_data['files'][component] = os.path.join(
                self.param_dir, f"params_{version_id}_{component}.json.gz")

        # 保存版本信息
        with open(version_file, 'w', encoding='utf-8') as f:
            json.dump(version_data, f, indent=2, ensure_ascii=False)

        # 更新版本历史
        self._version_history[version_id] = version_data
        self._current_version = version_id

        return version_id

    def load_parameters(self, param_files: Dict[str, str]) -> Dict[str, Any]:
        """
        加载参数

        Args:
          param_files: 组件参数文件映射

        Returns:
          加载的参数
        """
        self.logger.info("加载参数文件: %s", list(param_files.values()))

        parameters = {}

        for component, file_path in param_files.items():
            if os.path.exists(file_path):
                with gzip.open(file_path, 'rb') as f:
                    component_params = json.loads(f.read().decode('utf-8'))
                    parameters.update(component_params)
                self._loaded_files.append(file_path)
                self.logger.info("成功加载 %s 参数", component)
            else:
                self.logger.warning("参数文件不存在: %s", file_path)

        self._parameters = parameters
        return parameters

    def load_version(self, version_id: str) -> Dict[str, Any]:
        """
        加载特定版本的参数

        Args:
          version_id: 版本ID

        Returns:
          加载的参数
        """
        version_file = os.path.join(
            self.param_dir, f"version_{version_id}.json")

        if not os.path.exists(version_file):
            raise ValueError(f"版本不存在: {version_id}")

        with open(version_file, 'r', encoding='utf-8') as f:
            version_data = json.load(f)

        # 加载参数文件
        parameters = {}
        for component, file_path in version_data['files'].items():
            if os.path.exists(file_path):
                with gzip.open(file_path, 'rb') as f:
                    component_params = json.loads(f.read().decode('utf-8'))
                    parameters.update(component_params)

        self._parameters = parameters
        self._current_version = version_id
        self._version_history[version_id] = version_data

        self.logger.info("成功加载版本 %s 的参数", version_id)
        return parameters

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取参数值

        Args:
          key: 参数键名,支持点号分隔的嵌套键
          default: 默认值

        Returns:
          参数值或默认值
        """
        if not self._parameters:
            self.logger.warning("参数未加载")
            return default

        # 支持嵌套键访问
        keys = key.split('.')
        value = self._parameters

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            self.logger.debug("参数键不存在: %s", key)
            return default

    def get_all(self) -> Dict[str, Any]:
        """
        获取所有参数
        """
        return self._parameters.copy()

    def update(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """
        更新参数

        Args:
          updates: 要更新的参数字典

        Returns:
          更新后的参数字典
        """
        # 递归更新
        def _update_dict(base, update):
            for key, value in update.items():
                if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                    _update_dict(base[key], value)
                else:
                    base[key] = value

        _update_dict(self._parameters, updates)
        self.logger.info("参数更新完成,更新了 %s 个参数", len(updates))
        return self._parameters

    def save(self, file_path: str, format: str = 'json') -> bool:
        """
        保存参数到文件

        Args:
          file_path: 保存文件路径
          format: 文件格式 ('json' 或 'json.gz')

        Returns:
          是否保存成功
        """
        try:
            if format.lower() == 'json':
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(self._parameters, f,
                              indent=2, ensure_ascii=False)
            elif format.lower() == 'json.gz':
                with gzip.open(file_path, 'wb') as f:
                    json.dump(self._parameters, f,
                              indent=2, ensure_ascii=False)
            else:
                self.logger.error("不支持的保存格式: %s", format)
                return False

            self.logger.info("参数已保存到: %s", file_path)
            return True

        except Exception as e:
            self.logger.error("保存参数失败: %s", e)
            return False

    def get_versions(self) -> List[str]:
        """
        获取所有版本
        """
        versions = []
        for file in os.listdir(self.param_dir):
            if file.startswith('version_') and file.endswith('.json'):
                version_id = file.replace('version_', '').replace('.json', '')
                versions.append(version_id)
        return sorted(versions, reverse=True)

    def get_current_version(self) -> str:
        """
        获取当前版本
        """
        return self._current_version

    def get_version_info(self, version_id: str) -> Optional[Dict[str, Any]]:
        """
        获取版本信息

        Args:
          version_id: 版本ID

        Returns:
          版本信息
        """
        if version_id in self._version_history:
            return self._version_history[version_id]

        version_file = os.path.join(
            self.param_dir, f"version_{version_id}.json")
        if os.path.exists(version_file):
            with open(version_file, 'r', encoding='utf-8') as f:
                version_data = json.load(f)
            self._version_history[version_id] = version_data
            return version_data

        return None

    def rollback(self, version_id: str) -> bool:
        """
        回滚到指定版本

        Args:
          version_id: 版本ID

        Returns:
          是否回滚成功
        """
        try:
            self.load_version(version_id)
            self.logger.info("成功回滚到版本 %s", version_id)
            return True
        except Exception as e:
            self.logger.error("回滚失败: %s", e)
            return False

    def clear(self):
        """
        清空参数
        """
        self._parameters.clear()
        self._loaded_files.clear()
        self.logger.info("参数已清空")

    def integrate_with_weight_manager(self, weight_manager: Any) -> bool:
        """
        与权重管理器集成

        Args:
          weight_manager: 权重管理器实例

        Returns:
          是否集成成功
        """
        try:
            # 检查权重管理器是否有必要的方法
            if hasattr(weight_manager, 'load_weights') and hasattr(weight_manager, 'get_weight_info'):
                self.weight_manager = weight_manager
                self.logger.info("成功与权重管理器集成")
                return True
            else:
                self.logger.error("权重管理器缺少必要的方法")
                return False
        except Exception as e:
            self.logger.error("集成失败: %s", e)
            return False

    def get_integrated_info(self) -> Dict[str, Any]:
        """
        获取集成信息
        """
        info = {
            'current_version': self._current_version,
            'parameter_count': len(self._parameters),
            'loaded_files': self._loaded_files,
            'versions': self.get_versions()
        }

        if hasattr(self, 'weight_manager'):
            info['weight_manager_integrated'] = True

        return info
