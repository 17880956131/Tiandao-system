# -*- coding: utf-8 -*-
import os
import json
import pickle
import numpy as np
import torch


from common.L2_0_tools.tools_core.tool_base import ToolBase

# 设备智能分配：按硬件设施自动选择，不再固定 CPU/GPU
try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception:  # pragma: no cover — L8
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default


class ResourceLoader(ToolBase):
    """资源加载器:支持动态加载参数和权重文件""",

    def __init__(self, resources_dir='resources'):
        self.resources_dir = resources_dir
        self.configs_dir = os.path.join(resources_dir, 'configs')
        self.weights_dir = os.path.join(resources_dir, 'weights')
        self.parameters_dir = os.path.join(resources_dir, 'parameters')
        self.data_dir = os.path.join(resources_dir, 'data')

        for dir_path in [self.configs_dir, self.weights_dir, self.parameters_dir, self.data_dir]:
            os.makedirs(dir_path, exist_ok=True)

    def load_config(self, config_name):
        """加载配置文件"""
        config_path = os.path.join(self.configs_dir, f"{config_name}.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def save_config(self, config_name, config_data):
        """保存配置文件"""
        config_path = os.path.join(self.configs_dir, f"{config_name}.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)

    def load_weights(self, weights_name, device=None):
        """加载模型权重"""
        weights_path = os.path.join(self.weights_dir, f"{weights_name}.pth")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"权重文件不存在: {weights_path}")
        return torch.load(weights_path, map_location=resolve_device_default(device, "system.weight_loader"))

    def save_weights(self, weights_name, model_state):
        """保存模型权重"""
        weights_path = os.path.join(self.weights_dir, f"{weights_name}.pth")
        torch.save(model_state, weights_path)

    def load_parameters(self, params_name):
        """加载参数文件"""
        params_path = os.path.join(self.parameters_dir, f"{params_name}.pkl")
        if not os.path.exists(params_path):
            raise FileNotFoundError(f"参数文件不存在: {params_path}")
        with open(params_path, 'rb') as f:
            return pickle.load(f)

    def save_parameters(self, params_name, params_data):
        """保存参数文件"""
        params_path = os.path.join(self.parameters_dir, f"{params_name}.pkl")
        with open(params_path, 'wb') as f:
            pickle.dump(params_data, f)

    def load_data(self, data_name, format='npy'):
        """加载数据文件"""
        if format == 'npy':
            data_path = os.path.join(self.data_dir, f"{data_name}.npy")
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"数据文件不存在: {data_path}")
            return np.load(data_path)
        elif format == 'pkl':
            data_path = os.path.join(self.data_dir, f"{data_name}.pkl")
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"数据文件不存在: {data_path}")
            with open(data_path, 'rb') as f:
                return pickle.load(f)
        else:
            raise ValueError(f"不支持的数据格式: {format}")

    def save_data(self, data_name, data, format='npy'):
        """保存数据文件"""
        if format == 'npy':
            data_path = os.path.join(self.data_dir, f"{data_name}.npy")
            np.save(data_path, data)
        elif format == 'pkl':
            data_path = os.path.join(self.data_dir, f"{data_name}.pkl")
            with open(data_path, 'wb') as f:
                pickle.dump(data, f)
        else:
            raise ValueError(f"不支持的数据格式: {format}")

    def get_resource_path(self, resource_type, resource_name):
        """获取资源文件路径"""
        type_dirs = {
            'config': self.configs_dir,
            'weights': self.weights_dir,
            'parameters': self.parameters_dir,
            'data': self.data_dir,
        }
        if resource_type not in type_dirs:
            raise ValueError(f"不支持的资源类型: {resource_type}")
        return os.path.join(type_dirs[resource_type], resource_name)

    def list_resources(self, resource_type):
        """列出指定类型的所有资源"""
        type_dirs = {
            'config': self.configs_dir,
            'weights': self.weights_dir,
            'parameters': self.parameters_dir,
            'data': self.data_dir,
        }
        if resource_type not in type_dirs:
            raise ValueError(f"不支持的资源类型: {resource_type}")
        try:
            return os.listdir(type_dirs[resource_type])
        except FileNotFoundError:
            return []


resource_loader = ResourceLoader()
