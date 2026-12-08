#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# NOTE: CognitiveMatrixUnified 是聚合器/服务定位器，不是矩阵实现本身。
# 已审视：与 CognitiveMatrixCore 功能不重叠（Core 是矩阵本体，Unified 是模块发现器）。
# 保留此变体，但命名建议未来改为 CognitiveMatrixRegistry 以避免混淆。
# 整治计划：见 configs/model/wiring/concepts/optimization_cognitive_matrix.yaml
"""
认知矩阵统一入口 - 聚合所有认知矩阵相关功能
方便组合使用各种实现
"""

from pathlib import Path
import importlib
import inspect
from typing import Dict, Any, List, Callable


from common.L3_0_base import BaseModule
class CognitiveMatrixUnified(BaseModule):
    """认知矩阵统一接口 - 聚合所有功能"""
    
    def __init__(self):
        self._modules = {}
        self._functions = {}
        self._classes = {}
        self._discover_modules()
    
    def _discover_modules(self):
        """自动发现并导入所有认知矩阵相关模块"""
        current_dir = Path(__file__).parent
        package_name = __name__.rsplit(".", 1)[0]
        
        # 发现所有认知矩阵相关模块
        module_patterns = [
            "cognitive_matrix_*.py",
            "recursive_cognition*.py",
            "target_matrix*.py"
        ]
        
        for pattern in module_patterns:
            for file_path in current_dir.glob(pattern):
                if file_path.name == Path(__file__).name:
                    continue  # 跳过自己
                    
                module_name = file_path.stem
                try:
                    # 动态导入模块
                    module = importlib.import_module(f".{module_name}", package=package_name)
                    self._modules[module_name] = module
                    
                    # 收集模块中的类和函数
                    self._collect_from_module(module, module_name)
                    
                except Exception as e:
                    print(f"[警告] 无法加载模块 {module_name}: {e}")
    
    def _collect_from_module(self, module, module_name: str):
        """从模块中收集类和函数"""
        for name, obj in inspect.getmembers(module):
            # 收集类
            if inspect.isclass(obj) and obj.__module__ == module.__name__:
                self._classes[f"{module_name}.{name}"] = obj
            
            # 收集函数
            elif inspect.isfunction(obj) and obj.__module__ == module.__name__:
                self._functions[f"{module_name}.{name}"] = obj
    
    def list_available(self) -> Dict[str, List[str]]:
        """列出所有可用的功能"""
        return {
            "modules": list(self._modules.keys()),
            "classes": list(self._classes.keys()),
            "functions": list(self._functions.keys())
        }
    
    def get_module(self, module_name: str):
        """获取指定模块"""
        return self._modules.get(module_name)
    
    def get_class(self, class_path: str):
        """获取指定类"""
        return self._classes.get(class_path)
    
    def get_function(self, func_path: str):
        """获取指定函数"""
        return self._functions.get(func_path)
    
    def create_pipeline(self, steps: List[Dict[str, Any]]) -> Callable:
        """创建处理管道"""
        def pipeline(data):
            result = data
            for step in steps:
                func_name = step.get("function")
                class_name = step.get("class")
                args = step.get("args", [])
                kwargs = step.get("kwargs", {})
                
                if func_name and func_name in self._functions:
                    func = self._functions[func_name]
                    result = func(result, *args, **kwargs)
                
                elif class_name and class_name in self._classes:
                    cls = self._classes[class_name]
                    instance = cls(*args, **kwargs)
                    if hasattr(instance, "process"):
                        result = instance.process(result)
                    elif hasattr(instance, "__call__"):
                        result = instance(result)
            
            return result
        
        return pipeline
    
    def quick_use(self, feature: str, data: Any = None, **kwargs):
        """快速使用某个功能"""
        # 简化的快捷方法
        feature_map = {
            "feature_extraction": "cognitive_matrix_feature_extraction",
            "frequency": "cognitive_matrix_frequency_features",
            "wave": "cognitive_matrix_wave_processing",
            "spatio_temporal": "cognitive_matrix_spatio_temporal_processing",
            "fusion": "cognitive_matrix_representation_fusion",
            "orchestrator": "cognitive_matrix_orchestrator",
            "hallucination": "cognitive_matrix_hallucination_detection",
            "knowledge": "cognitive_matrix_knowledge_queries",
            "recursive": "recursive_cognition",
            "target_tracking": "target_matrix_tracker_target_matrix_tracker"
        }
        
        if feature in feature_map:
            module_name = feature_map[feature]
            if module_name in self._modules:
                return self._modules[module_name]
        
        return None


# 便捷访问
_unified_instance = None


def get_cognitive_matrix() -> CognitiveMatrixUnified:
    """获取统一的认知矩阵实例"""
    global _unified_instance
    if _unified_instance is None:
        _unified_instance = CognitiveMatrixUnified()
    return _unified_instance


def list_features():
    """快速列出所有可用功能"""
    cm = get_cognitive_matrix()
    available = cm.list_available()
    
    print("=" * 80)
    print("🧠 认知矩阵可用功能")
    print("=" * 80)
    
    print(f"\n📦 模块 ({len(available['modules'])}):")
    for i, module in enumerate(sorted(available['modules']), 1):
        print(f"  {i}. {module}")
    
    print(f"\n🏗️  类 ({len(available['classes'])}):")
    for cls in sorted(available['classes']):
        print(f"  • {cls}")
    
    print(f"\n🔧 函数 ({len(available['functions'])}):")
    for func in sorted(available['functions']):
        print(f"  • {func}")
    
    print("\n" + "=" * 80)
    
    return available


# 快捷函数
def use_feature(feature_name: str, data: Any = None, **kwargs):
    """使用某个功能"""
    cm = get_cognitive_matrix()
    return cm.quick_use(feature_name, data, **kwargs)


__all__ = [
    "CognitiveMatrixUnified",
    "get_cognitive_matrix",
    "list_features",
    "use_feature"
]
