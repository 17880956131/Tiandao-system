"""
组件管理器
管理STC框架中的所有组件
"""

import logging
from typing import Dict, List, Optional

from common.L1_0_definitions.types.stc_component import STCComponent
from common.L3_0_base import BaseModule


class ComponentManager(BaseModule):
    """组件管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.components: Dict[str, STCComponent] = {}
        self._initialized = False
    
    async def initialize(self) -> bool:
        """初始化组件管理器"""
        try:
            self.components.clear()
            self._initialized = True
            self.logger.info("组件管理器初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"组件管理器初始化失败: {str(e)}")
            return False
    
    def register_component(self, component: STCComponent):
        """注册组件"""
        if component.name in self.components:
            self.logger.warning(f"组件 {component.name} 已存在,将被覆盖")
        
        self.components[component.name] = component
        self.logger.info(f"组件 {component.name} 注册成功")
    
    def unregister_component(self, component_name: str) -> bool:
        """注销组件"""
        if component_name in self.components:
            del self.components[component_name]
            self.logger.info(f"组件 {component_name} 注销成功")
            return True
        else:
            self.logger.warning(f"组件 {component_name} 不存在")
            return False
    
    def get_component(self, component_name: str) -> Optional[STCComponent]:
        """获取组件"""
        return self.components.get(component_name)
    
    async def get_all_components(self) -> List[STCComponent]:
        """获取所有组件"""
        return list(self.components.values())
    
    def update_component_status(self, component_name: str, status: str, metadata: Dict = None):
        """更新组件状态"""
        if component_name in self.components:
            component = self.components[component_name]
            component.status = status
            if metadata:
                component.metadata.update(metadata)
            self.logger.info(f"组件 {component_name} 状态更新为: {status}")
        else:
            self.logger.warning(f"组件 {component_name} 不存在")
    
    def get_components_by_type(self, component_type: str) -> List[STCComponent]:
        """根据类型获取组件"""
        return [component for component in self.components.values() 
                if component.type == component_type]
    
    def get_components_by_status(self, status: str) -> List[STCComponent]:
        """根据状态获取组件"""
        return [component for component in self.components.values() 
                if component.status == status]
    
    def is_initialized(self) -> bool:
        """检查组件管理器是否已初始化"""
        return self._initialized


# 全局组件管理器实例
component_manager = ComponentManager()


def get_component_manager() -> ComponentManager:
    """获取组件管理器实例"""
    return component_manager
