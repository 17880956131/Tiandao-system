# -*- coding: utf-8 -*-
"""
四分离管理中心 — 统一管理权重/参数/数据/记忆的分离加载

四分离原则实现：
  1. 状态（动态数据）: CognitiveMatrixCore.state 4D张量 + 波动力学
  2. 权重（静态参数）: 各组件的 torch.nn.Module 权重
  3. 配置（参数）: yaml文件 + 动态配置
  4. 记忆（长期存储）: 情景记忆/语义记忆/工作记忆

目录结构：
  data/
    weights/
      separated/
        <component_name>/
          weights.pt          ← 组件权重
          metadata.json       ← 训练元数据
    configs/
      cognitive_matrix_assembly.yaml  ← 组件配置
    memory/
      episodic/              ← 情景记忆
      semantic/              ← 语义记忆
      working/               ← 工作记忆
    state/
      matrix/                ← 矩阵状态快照
"""
from __future__ import annotations

import os
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np

from common.L3_0_base import BaseModule, BaseSingleton

_logger = logging.getLogger("FourSeparationManager")


@dataclass
class SeparationManifest:
    """四分离清单 — 记录各分离部分的状态"""
    weights: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    data: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    memory: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    state: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    version: str = "1.0"


class FourSeparationManager(BaseModule, BaseSingleton):
    """
    四分离管理中心 — 统一协调权重/参数/数据/记忆的分离加载
    
    核心职责：
    1. 管理权重分离存储（按组件）
    2. 管理参数配置（YAML + 动态配置）
    3. 管理数据加载（训练数据 + 知识库）
    4. 管理记忆系统（情景/语义/工作记忆）
    5. 统一的加载/保存接口
    """

    _instance = None

    def __init__(self):
        if getattr(self, '_initialized', False):
            return
        super().__init__(name='FourSeparationManager')
        self._initialized = True

        self._base_dir = os.path.join('data')
        self._weights_dir = os.path.join(self._base_dir, 'weights', 'separated')
        self._params_dir = os.path.join(self._base_dir, 'params')
        self._data_dir = os.path.join(self._base_dir, 'datasets')
        self._memory_dir = os.path.join(self._base_dir, 'memory')
        self._state_dir = os.path.join(self._base_dir, 'state', 'matrix')

        for d in [self._weights_dir, self._params_dir, self._data_dir, 
                  self._memory_dir, self._state_dir]:
            os.makedirs(d, exist_ok=True)

        self._manifest: SeparationManifest = SeparationManifest()
        self._lock = threading.RLock()

        self._component_weights: Dict[str, Any] = {}
        self._component_params: Dict[str, Dict[str, Any]] = {}
        self._memory_providers: Dict[str, Any] = {}
        self._data_providers: Dict[str, Any] = {}

        _logger.info("四分离管理中心初始化完成")

    def set_component_weights(self, name: str, weights: Dict[str, Any],
                              metadata: Dict[str, Any] = None) -> bool:
        """设置组件权重"""
        with self._lock:
            self._component_weights[name] = weights
            self._manifest.weights[name] = {
                'timestamp': time.time(),
                'params_count': sum(v.numel() if hasattr(v, 'numel') 
                                   else np.prod(v.shape) for v in weights.values()),
                'metadata': metadata or {}
            }
            return True

    def get_component_weights(self, name: str) -> Optional[Dict[str, Any]]:
        """获取组件权重"""
        return self._component_weights.get(name)

    def load_component_weights(self, name: str, component: Any = None) -> bool:
        """从分离存储加载组件权重"""
        import torch
        sep_dir = os.path.join(self._weights_dir, name)
        weight_path = os.path.join(sep_dir, 'weights.pt')
        
        if not os.path.exists(weight_path):
            _logger.debug("权重文件不存在: %s", weight_path)
            return False

        try:
            sd = torch.load(weight_path, map_location='cpu', weights_only=False)
            
            if component is not None:
                component.load_state_dict(sd, strict=False)
                self._component_weights[name] = sd
                _logger.info("组件权重已加载: %s", name)
            else:
                self._component_weights[name] = sd
            
            meta_path = os.path.join(sep_dir, 'metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                # [修复 2026-09-10] manifest.weights[name] 可能尚未初始化（直接
                # 从磁盘加载未先 set_component_weights）→ setdefault 避免 KeyError。
                self._manifest.weights.setdefault(name, {})['metadata'] = meta
            
            return True
        except Exception as e:
            _logger.error("组件权重加载失败 [%s]: %s", name, e)
            return False

    def save_component_weights(self, name: str, component: Any,
                               metadata: Dict[str, Any] = None) -> bool:
        """保存组件权重到分离存储"""
        import torch
        sep_dir = os.path.join(self._weights_dir, name)
        os.makedirs(sep_dir, exist_ok=True)

        try:
            sd = component.state_dict()
            weight_path = os.path.join(sep_dir, 'weights.pt')
            torch.save(sd, weight_path)

            if metadata:
                meta_path = os.path.join(sep_dir, 'metadata.json')
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)

            self._component_weights[name] = sd
            self._manifest.weights[name] = {
                'timestamp': time.time(),
                'path': weight_path,
                'size_mb': os.path.getsize(weight_path) / 1024 / 1024,
                'metadata': metadata or {}
            }
            
            _logger.info("组件权重已保存: %s -> %s", name, weight_path)
            return True
        except Exception as e:
            _logger.error("组件权重保存失败 [%s]: %s", name, e)
            return False

    def save_all_weights(self) -> int:
        """保存所有注册组件的权重"""
        saved_count = 0
        for name, comp in self._component_weights.items():
            if isinstance(comp, dict) and len(comp) > 0:
                import torch
                sep_dir = os.path.join(self._weights_dir, name)
                os.makedirs(sep_dir, exist_ok=True)
                torch.save(comp, os.path.join(sep_dir, 'weights.pt'))
                saved_count += 1
        _logger.info("已保存 %d 个组件权重", saved_count)
        return saved_count

    def set_component_params(self, name: str, params: Dict[str, Any]) -> bool:
        """设置组件参数配置"""
        with self._lock:
            self._component_params[name] = params
            self._manifest.params[name] = {
                'timestamp': time.time(),
                'param_count': len(params)
            }
            return True

    def get_component_params(self, name: str) -> Optional[Dict[str, Any]]:
        """获取组件参数配置"""
        return self._component_params.get(name)

    def save_component_params(self, name: str, params: Dict[str, Any]) -> bool:
        """保存组件参数配置到文件"""
        params_path = os.path.join(self._params_dir, f'{name}.json')
        try:
            with open(params_path, 'w', encoding='utf-8') as f:
                json.dump(params, f, ensure_ascii=False, indent=2)
            self._component_params[name] = params
            self._manifest.params[name] = {
                'timestamp': time.time(),
                'path': params_path
            }
            _logger.info("组件参数已保存: %s", name)
            return True
        except Exception as e:
            _logger.error("组件参数保存失败 [%s]: %s", name, e)
            return False

    def load_component_params(self, name: str) -> Optional[Dict[str, Any]]:
        """从文件加载组件参数配置"""
        params_path = os.path.join(self._params_dir, f'{name}.json')
        if not os.path.exists(params_path):
            return None
        
        try:
            with open(params_path, 'r', encoding='utf-8') as f:
                params = json.load(f)
            self._component_params[name] = params
            self._manifest.params[name] = {
                'timestamp': time.time(),
                'path': params_path
            }
            _logger.info("组件参数已加载: %s", name)
            return params
        except Exception as e:
            _logger.error("组件参数加载失败 [%s]: %s", name, e)
            return None

    def register_memory_provider(self, name: str, provider: Any) -> None:
        """注册记忆提供者"""
        self._memory_providers[name] = provider
        self._manifest.memory[name] = {
            'timestamp': time.time(),
            'type': type(provider).__name__
        }
        _logger.info("记忆提供者已注册: %s", name)

    def get_memory_provider(self, name: str) -> Optional[Any]:
        """获取记忆提供者"""
        return self._memory_providers.get(name)

    def load_memory(self, name: str, **kwargs) -> Optional[Any]:
        """加载记忆数据"""
        provider = self._memory_providers.get(name)
        if provider is None:
            _logger.warning("记忆提供者不存在: %s", name)
            return None
        
        try:
            if hasattr(provider, 'load'):
                return provider.load(**kwargs)
            elif hasattr(provider, 'restore'):
                return provider.restore(**kwargs)
            else:
                return provider
        except Exception as e:
            _logger.error("记忆加载失败 [%s]: %s", name, e)
            return None

    def save_memory(self, name: str, **kwargs) -> bool:
        """保存记忆数据"""
        provider = self._memory_providers.get(name)
        if provider is None:
            _logger.warning("记忆提供者不存在: %s", name)
            return False
        
        try:
            if hasattr(provider, 'save'):
                provider.save(**kwargs)
            elif hasattr(provider, 'persist'):
                provider.persist(**kwargs)
            self._manifest.memory[name]['timestamp'] = time.time()
            _logger.info("记忆已保存: %s", name)
            return True
        except Exception as e:
            _logger.error("记忆保存失败 [%s]: %s", name, e)
            return False

    def register_data_provider(self, name: str, provider: Any) -> None:
        """注册数据提供者"""
        self._data_providers[name] = provider
        self._manifest.data[name] = {
            'timestamp': time.time(),
            'type': type(provider).__name__
        }
        _logger.info("数据提供者已注册: %s", name)

    def get_data_provider(self, name: str) -> Optional[Any]:
        """获取数据提供者"""
        return self._data_providers.get(name)

    def load_data(self, name: str, **kwargs) -> Optional[Any]:
        """加载数据"""
        provider = self._data_providers.get(name)
        if provider is None:
            _logger.warning("数据提供者不存在: %s", name)
            return None
        
        try:
            if hasattr(provider, 'load'):
                return provider.load(**kwargs)
            elif hasattr(provider, 'get_data'):
                return provider.get_data(**kwargs)
            else:
                return provider
        except Exception as e:
            _logger.error("数据加载失败 [%s]: %s", name, e)
            return None

    def load_matrix_state(self, core: Any) -> bool:
        """加载认知矩阵状态"""
        state_path = os.path.join(self._state_dir, 'matrix_state.npz')
        if not os.path.exists(state_path):
            _logger.debug("矩阵状态文件不存在: %s", state_path)
            return False
        
        try:
            data = np.load(state_path, allow_pickle=True)
            state_dict = {}
            for key in data.keys():
                val = data[key]
                if hasattr(val, 'shape') and val.shape == ():
                    val = val.item()
                elif isinstance(val, np.ndarray) and val.dtype == object:
                    val = val.tolist()
                state_dict[key] = val
            
            if hasattr(core, 'import_state'):
                core.import_state(state_dict)
                _logger.info("矩阵状态已加载")
                return True
        except Exception as e:
            _logger.error("矩阵状态加载失败: %s", e)
        return False

    def save_matrix_state(self, core: Any) -> bool:
        """保存认知矩阵状态"""
        try:
            if hasattr(core, 'export_state'):
                state_dict = core.export_state()
                
                state_path = os.path.join(self._state_dir, 'matrix_state.npz')
                np.savez_compressed(state_path, **state_dict)
                
                self._manifest.state['matrix'] = {
                    'timestamp': time.time(),
                    'path': state_path,
                    'shape': str(state_dict.get('tensor_shape', 'unknown'))
                }
                _logger.info("矩阵状态已保存")
                return True
        except Exception as e:
            _logger.error("矩阵状态保存失败: %s", e)
        return False

    def load_from_registry(self, registry=None):
        """从全脑组件注册表加载所有分离项"""
        if registry is None:
            try:
                from whole_brain.assembler.registry import get_component_registry
                registry = get_component_registry()
            except Exception as e:
                _logger.warning("组件注册表不可用: %s", e)
                return

        all_comps = registry.list_all()
        for name, info in all_comps.items():
            if not info.enabled:
                continue

            self.set_component_params(name, info.default_config)
            
            if info.default_config.get('weight_path'):
                self.load_component_weights(name)

        _logger.info("从注册表加载完成: %d 组件参数", len(all_comps))

    def get_manifest(self) -> SeparationManifest:
        """获取四分离清单"""
        self._manifest.timestamp = time.time()
        return self._manifest

    def get_status(self) -> Dict[str, Any]:
        """获取四分离状态概览"""
        return {
            'weights': {
                'count': len(self._component_weights),
                'components': list(self._component_weights.keys())
            },
            'params': {
                'count': len(self._component_params),
                'components': list(self._component_params.keys())
            },
            'data': {
                'count': len(self._data_providers),
                'providers': list(self._data_providers.keys())
            },
            'memory': {
                'count': len(self._memory_providers),
                'providers': list(self._memory_providers.keys())
            },
            'state': {
                'has_matrix': os.path.exists(os.path.join(self._state_dir, 'matrix_state.npz'))
            }
        }

    def verify_separation(self) -> Dict[str, bool]:
        """验证四分离机制完整性"""
        results = {
            'weights_separated': len(self._component_weights) > 0,
            'params_separated': len(self._component_params) > 0,
            'data_separated': len(self._data_providers) > 0,
            'memory_separated': len(self._memory_providers) > 0,
            'state_separated': os.path.exists(os.path.join(self._state_dir, 'matrix_state.npz'))
        }
        
        _logger.info("四分离验证结果: %s", results)
        return results

    # ── numpy ↔ state_dict 双向转换 ──────────────────────────

    @staticmethod
    def state_dict_to_numpy(state_dict: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """将 PyTorch state_dict 转换为 numpy 字典

        用于兼容老的 numpy 权重存储格式。
        """
        import torch
        result = {}
        for key, value in state_dict.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().cpu().numpy()
            else:
                result[key] = np.array(value)
        return result

    @staticmethod
    def numpy_to_state_dict(numpy_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """将 numpy 字典转换为 PyTorch state_dict

        用于从老的 numpy 权重格式迁移到 nn.Module 格式。
        """
        import torch
        result = {}
        for key, value in numpy_dict.items():
            if isinstance(value, np.ndarray):
                result[key] = torch.from_numpy(value)
            else:
                result[key] = torch.tensor(value)
        return result

    def save_component_weights_numpy(self, name: str, component: Any,
                                     metadata: Dict[str, Any] = None) -> bool:
        """以 numpy 格式保存组件权重（兼容老格式）"""
        import torch
        if hasattr(component, 'state_dict'):
            sd = component.state_dict()
            np_weights = self.state_dict_to_numpy(sd)
        elif isinstance(component, dict):
            np_weights = self.state_dict_to_numpy(component)
        else:
            _logger.error("不支持的权重格式: %s", type(component))
            return False

        sep_dir = os.path.join(self._weights_dir, name)
        os.makedirs(sep_dir, exist_ok=True)
        weight_path = os.path.join(sep_dir, 'weights.npz')

        try:
            np.savez_compressed(weight_path, **np_weights)
            self._component_weights[name] = np_weights
            self._manifest.weights[name] = {
                'timestamp': time.time(),
                'path': weight_path,
                'format': 'numpy',
                'size_mb': os.path.getsize(weight_path) / 1024 / 1024,
                'metadata': metadata or {}
            }
            if metadata:
                meta_path = os.path.join(sep_dir, 'metadata.json')
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)
            _logger.info("组件权重已保存 (numpy): %s", name)
            return True
        except Exception as e:
            _logger.error("numpy 权重保存失败 [%s]: %s", name, e)
            return False

    def load_component_weights_numpy(self, name: str, component: Any = None) -> Optional[Dict[str, np.ndarray]]:
        """从 numpy 格式加载组件权重（兼容老格式）"""
        sep_dir = os.path.join(self._weights_dir, name)
        weight_path = os.path.join(sep_dir, 'weights.npz')

        if not os.path.exists(weight_path):
            _logger.debug("numpy 权重文件不存在: %s", weight_path)
            return None

        try:
            data = np.load(weight_path, allow_pickle=True)
            np_weights = {key: data[key] for key in data.keys()}
            self._component_weights[name] = np_weights

            if component is not None and hasattr(component, 'load_state_dict'):
                sd = self.numpy_to_state_dict(np_weights)
                component.load_state_dict(sd, strict=False)

            meta_path = os.path.join(sep_dir, 'metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                self._manifest.weights[name] = {
                    'timestamp': time.time(),
                    'path': weight_path,
                    'format': 'numpy',
                    'metadata': meta
                }

            _logger.info("组件权重已加载 (numpy): %s", name)
            return np_weights
        except Exception as e:
            _logger.error("numpy 权重加载失败 [%s]: %s", name, e)
            return None

    def migrate_numpy_to_state_dict(self, name: str) -> bool:
        """将 numpy 格式的权重迁移为 state_dict 格式"""
        import torch
        np_weights = self.load_component_weights_numpy(name)
        if np_weights is None:
            return False

        sd = self.numpy_to_state_dict(np_weights)
        sep_dir = os.path.join(self._weights_dir, name)
        weight_path = os.path.join(sep_dir, 'weights.pt')

        try:
            torch.save(sd, weight_path)
            self._component_weights[name] = sd
            _logger.info("权重格式迁移完成: %s (numpy → state_dict)", name)
            return True
        except Exception as e:
            _logger.error("权重格式迁移失败 [%s]: %s", name, e)
            return False


def get_four_separation_manager() -> FourSeparationManager:
    """获取四分离管理中心单例"""
    return FourSeparationManager()