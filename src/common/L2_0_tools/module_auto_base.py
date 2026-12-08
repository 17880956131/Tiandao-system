# -*- coding: utf-8 -*-
"""
模块自动基类继承与金字塔层次分配系统

核心理念: 新建模块只需添加 _tiandao_meta 类属性，
系统自动完成:
  1. 继承 BaseModule（通过元类）
  2. 根据 brain_region 自动分配金字塔层次
  3. 自动生成基础方法实现（initialize/shutdown/reset）
  4. 自动分配到正确的文件路径

使用方式:

    class MyNewModule(metaclass=AutoBaseModuleMeta):
        _tiandao_meta = {
            "name": "my_new_module",
            "brain_region": "prefrontal_cortex",
            "brain_function": "我的新模块",
            "capabilities": ["reasoning"],
            "call_site": "cognitive_post",
            "call_method": "process",
        }
        
        def process(self, state):
            return result

系统自动:
  - 继承 BaseModule（获得 initialize/shutdown/reset 等方法）
  - 根据 brain_region 确定层次: prefrontal_cortex → L4_1_models/cognitive
  - 自动生成基础方法的默认实现
  - 自动生成 wiring_rules / call_specs / assembly 配置
"""

from __future__ import annotations

import os
import sys
import yaml
import types
import importlib
from typing import Dict, List, Any, Optional, Tuple, Type
from dataclasses import dataclass, field

from common.L3_0_base import BaseModule


# ── 金字塔层次映射 ──
# 注意：更具体的 key 必须在前面，避免被宽泛的 key 先匹配
BRAIN_REGION_TO_LAYER = {
    "prefrontal_cortex": "L4_1_models/cognitive",
    "temporal_lobe": "L4_1_models/cognitive",
    "parietal_lobe": "L4_1_models/perception",
    "occipital_lobe": "L4_1_models/vision",
    "hippocampus": "L4_1_models/memory",
    "motor_cortex": "L4_1_models/neural/special",  # 必须在 motor 之前
    "thalamus": "L4_1_models/neural",
    "basal_ganglia": "L4_1_models/neural",
    "cerebellum": "L4_1_models/neural",
    "ventral_tegmentum": "L4_1_models/neural",
    "amygdala": "L4_1_models/neural",
    "hilbert_space": "L4_1_models/hilbert",
    "world_model": "L4_1_models/world_model",
    "reflection": "L4_0_engines/research",
    "godel": "L4_0_engines/research/godel",
    "hardware": "L0_0_adapters/hardware",
    "sensor": "L0_0_adapters/sensors",
    "motor": "L0_0_adapters/motor",  # 宽泛的 key 放后面
    "system": "L5_1_system",
    "service": "L5_2_services",
    "security": "L5_0_core/security",
    "tool": "L2_0_tools",
    "default": "L4_1_models/cognitive",
}


import logging
_logger = logging.getLogger(__name__)
def get_layer_for_brain_region(brain_region: str) -> str:
    """根据脑区名称获取金字塔层次路径（精确匹配优先）"""
    if not brain_region:
        return BRAIN_REGION_TO_LAYER["default"]
    br_lower = brain_region.lower()
    # 先尝试精确匹配
    if br_lower in BRAIN_REGION_TO_LAYER:
        return BRAIN_REGION_TO_LAYER[br_lower]
    # 再尝试包含匹配（按定义顺序）
    for key, layer in BRAIN_REGION_TO_LAYER.items():
        if key in br_lower:
            return layer
    return BRAIN_REGION_TO_LAYER["default"]


@dataclass
class AutoBaseConfig:
    """自动基类配置"""
    auto_inherit_base_module: bool = True
    auto_generate_lifecycle: bool = True
    auto_register: bool = True
    auto_wiring: bool = True


class AutoBaseModuleMeta(type):
    """自动基类继承元类
    
    当类定义包含 _tiandao_meta 属性时:
    1. 自动将 BaseModule 添加到父类列表
    2. 自动生成基础方法实现
    3. 记录模块元数据供自动发现系统使用
    """
    
    def __new__(cls, name: str, bases: tuple, namespace: dict, **kwargs):
        meta = namespace.get("_tiandao_meta", {})
        if not isinstance(meta, dict) or not meta.get("name"):
            return super().__new__(cls, name, bases, namespace)
        
        auto_config = kwargs.get("auto_config", AutoBaseConfig())
        
        new_bases = list(bases)
        if auto_config.auto_inherit_base_module:
            has_base_module = any(
                isinstance(base, type) and issubclass(base, BaseModule)
                for base in bases
            )
            if not has_base_module:
                new_bases.append(BaseModule)
        
        new_namespace = dict(namespace)
        
        if auto_config.auto_generate_lifecycle:
            if "initialize" not in new_namespace:
                new_namespace["initialize"] = cls._make_initialize(name, meta)
            if "shutdown" not in new_namespace:
                new_namespace["shutdown"] = cls._make_shutdown(name)
            if "reset" not in new_namespace:
                new_namespace["reset"] = cls._make_reset(name)
        
        return super().__new__(cls, name, tuple(new_bases), new_namespace)
    
    @staticmethod
    def _make_initialize(class_name: str, meta: Dict[str, Any]) -> classmethod:
        """生成 initialize 方法"""
        def initialize(self) -> bool:
            result = super(self.__class__, self).initialize()
            if result:
                brain_region = meta.get("brain_region", "unknown")
                brain_function = meta.get("brain_function", "")
                capabilities = meta.get("capabilities", [])
                self.logger.info(
                    f"[自动初始化] {class_name} | 脑区: {brain_region} | "
                    f"功能: {brain_function} | 能力: {', '.join(capabilities)}"
                )
            return result
        return initialize
    
    @staticmethod
    def _make_shutdown(class_name: str) -> classmethod:
        """生成 shutdown 方法"""
        def shutdown(self) -> bool:
            self.logger.info(f"[自动关闭] {class_name}")
            return super(self.__class__, self).shutdown()
        return shutdown
    
    @staticmethod
    def _make_reset(class_name: str) -> classmethod:
        """生成 reset 方法"""
        def reset(self):
            self.logger.info(f"[自动重置] {class_name}")
            super(self.__class__, self).reset()
        return reset


def auto_base(cls: Type) -> Type:
    """装饰器版本：为类添加自动基类继承能力"""
    meta = getattr(cls, "_tiandao_meta", {})
    if not isinstance(meta, dict) or not meta.get("name"):
        return cls
    
    has_base_module = any(issubclass(base, BaseModule) for base in cls.__bases__)
    if has_base_module:
        new_bases = cls.__bases__
    else:
        new_bases = (BaseModule,)
    
    namespace = dict(cls.__dict__)
    namespace.pop('__dict__', None)
    namespace.pop('__weakref__', None)
    
    if "initialize" not in namespace:
        namespace["initialize"] = AutoBaseModuleMeta._make_initialize(cls.__name__, meta)
    
    if "shutdown" not in namespace:
        namespace["shutdown"] = AutoBaseModuleMeta._make_shutdown(cls.__name__)
    
    if "reset" not in namespace:
        namespace["reset"] = AutoBaseModuleMeta._make_reset(cls.__name__)
    
    new_cls = types.new_class(cls.__name__, new_bases, exec_body=lambda ns: ns.update(namespace))
    new_cls.__module__ = cls.__module__
    return new_cls


class ModuleAutoPlacer:
    """模块自动放置器 — 根据脑区自动分配文件路径"""
    
    def __init__(self, project_root: str = None):
        self.project_root = project_root or self._find_project_root()
        self.src_root = os.path.join(self.project_root, "src", "common")
    
    def _find_project_root(self) -> str:
        current = os.path.abspath(__file__)
        for _ in range(6):
            current = os.path.dirname(current)
            if os.path.exists(os.path.join(current, "configs")):
                return current
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    def get_target_path(self, meta: Dict[str, Any]) -> str:
        """根据元数据获取目标文件路径"""
        layer = get_layer_for_brain_region(meta.get("brain_region", "default"))
        module_name = meta.get("name", "unnamed_module")
        file_name = f"{module_name}.py"
        
        full_path = os.path.join(self.src_root, layer, file_name)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        return full_path
    
    def create_module_template(self, meta: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        """创建模块模板文件"""
        target_path = self.get_target_path(meta)
        module_name = meta.get("name", "unnamed_module")
        class_name = ''.join(word.capitalize() for word in module_name.split('_'))
        brain_region = meta.get("brain_region", "prefrontal_cortex")
        brain_function = meta.get("brain_function", f"{module_name} — 自动生成模块")
        capabilities = meta.get("capabilities", [])
        call_method = meta.get("call_method", "__call__")
        
        template = f'''# -*- coding: utf-8 -*-
"""
{class_name} — {brain_function}

脑区: {brain_region}
能力: {', '.join(capabilities) if capabilities else '未定义'}
"""

from __future__ import annotations

from typing import Dict, Any

from common.L2_0_tools.module_auto_base import auto_base


@auto_base
class {class_name}:
    _tiandao_meta = {meta!r}
    
    def __init__(self, **kwargs):
        """初始化 {class_name}"""
        super().__init__(name="{module_name}")
        # TODO: 添加初始化逻辑
    
    def {call_method}(self, *args, **kwargs) -> Any:
        """{call_method} 方法 — 主要调用入口"""
        # TODO: 添加 {call_method} 逻辑
        return None
'''
        
        if dry_run:
            return {"path": target_path, "content": template, "dry_run": True}
        
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(template)
        
        return {"path": target_path, "content": template, "dry_run": False}


class AutoHierarchyManager:
    """自动层次管理器 — 管理模块的金字塔层次关系"""
    
    def __init__(self, project_root: str = None):
        self.project_root = project_root or self._find_project_root()
    
    def _find_project_root(self) -> str:
        current = os.path.abspath(__file__)
        for _ in range(6):
            current = os.path.dirname(current)
            if os.path.exists(os.path.join(current, "configs")):
                return current
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    def get_module_hierarchy(self, module_name: str) -> Dict[str, Any]:
        """获取模块的完整层次信息"""
        # 从 call_specs.yaml 读取
        call_specs = self._load_yaml(self._resolve_config_path(
            "model_wiring_call_specs", "configs/model/wiring/call_specs.yaml"
        ))
        if call_specs and module_name in call_specs:
            spec = call_specs[module_name]
            if isinstance(spec, list):
                spec = spec[0]
            call_site = spec.get("call_site", "")
        else:
            call_site = "aux_post"
        
        # 从 cognitive_matrix_assembly.yaml 读取
        assembly = self._load_yaml(self._resolve_assembly_path())
        brain_region = "unknown"
        target_system = "metacognition_system"
        for system_name, system_config in assembly.items():
            if isinstance(system_config, dict) and "components" in system_config:
                for comp in system_config["components"]:
                    if isinstance(comp, dict) and comp.get("name") == module_name:
                        brain_region = comp.get("brain_region", "unknown")
                        target_system = system_name
                        break
        
        layer = get_layer_for_brain_region(brain_region)
        priority = self._estimate_priority(call_site, brain_region)
        
        return {
            "module_name": module_name,
            "brain_region": brain_region,
            "layer": layer,
            "call_site": call_site,
            "target_system": target_system,
            "priority": priority,
            "hierarchy_level": self._get_hierarchy_level(layer),
        }
    
    def _estimate_priority(self, call_site: str, brain_region: str) -> int:
        """根据调用点和脑区估算优先级"""
        base_priority = {
            "sensor_acquire": 5,
            "encode_pre": 20,
            "forward_core": 50,
            "cognitive_post": 70,
            "loss_compute": 80,
            "aux_post": 90,
        }.get(call_site, 50)
        
        brain_bonus = {
            "thalamus": -15,
            "motor_cortex": -5,
            "prefrontal_cortex": 10,
            "hippocampus": 5,
            "cerebellum": 5,
        }.get(brain_region.lower(), 0)
        
        return base_priority + brain_bonus
    
    def _get_hierarchy_level(self, layer: str) -> int:
        """获取层次级别（0-5）"""
        for level, prefix in enumerate(["L0", "L1", "L2", "L3", "L4", "L5"]):
            if layer.startswith(prefix):
                return level
        return 4
    
    def _load_yaml(self, rel_path: str) -> Optional[Dict[str, Any]]:
        full_path = os.path.join(self.project_root, rel_path)
        if not os.path.exists(full_path):
            return None
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return None

    def _resolve_config_path(self, config_name: str, fallback_rel: str) -> str:
        """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(config_name, required=False)
            if routed and os.path.exists(routed):
                return routed
        except Exception as e:
            _logger.debug("_resolve_config_path 操作失败: %s", e)
        return fallback_rel

    def _resolve_assembly_path(self) -> str:
        """P327 路由优先：装配配置优先经配置路由解析，失败回退 L8 旧路径"""
        return self._resolve_config_path(
            "cognitive_matrix_assembly", "configs/model/cognitive/cognitive_matrix_assembly.yaml"
        )


if __name__ == "__main__":
    # 示例：使用元类创建自动继承的模块
    class ExampleModule(metaclass=AutoBaseModuleMeta):
        _tiandao_meta = {
            "name": "example_module",
            "brain_region": "prefrontal_cortex",
            "brain_function": "示例模块",
            "capabilities": ["reasoning", "planning"],
            "call_site": "cognitive_post",
            "call_method": "process",
        }
        
        def process(self, state):
            return {"result": "processed"}
    
    print(f"基类: {ExampleModule.__bases__}")
    print(f"继承 BaseModule: {issubclass(ExampleModule, BaseModule)}")
    
    # 示例：使用装饰器
    @auto_base
    class DecoratedModule:
        _tiandao_meta = {
            "name": "decorated_module",
            "brain_region": "hippocampus",
            "brain_function": "装饰器示例",
        }
    
    print(f"装饰器基类: {DecoratedModule.__bases__}")
    print(f"装饰器继承 BaseModule: {issubclass(DecoratedModule, BaseModule)}")
    
    # 示例：自动放置
    placer = ModuleAutoPlacer()
    meta = {
        "name": "my_memory_module",
        "brain_region": "hippocampus",
        "brain_function": "记忆模块",
    }
    result = placer.create_module_template(meta, dry_run=True)
    print(f"目标路径: {result['path']}")