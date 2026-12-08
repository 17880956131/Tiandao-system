"""
基础接口类
"""
from common.L3_0_base import BaseModule

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseInterface(ABC, BaseModule):
    """接口基类"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    @abstractmethod
    async def initialize(self) -> bool:
        """初始化接口"""
        pass
    
    @abstractmethod
    async def shutdown(self):
        """关闭接口"""
        pass
    
    @abstractmethod
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理请求"""
        pass
    
    @abstractmethod
    async def start(self):
        """启动接口服务"""
        pass
    
    @abstractmethod
    async def stop(self):
        """停止接口服务"""
        pass
    
    def validate_request(self, request: Dict[str, Any]) -> tuple[bool, str]:
        """验证请求"""
        if not isinstance(request, dict):
            return False, "请求必须是字典类型"
        
        if 'action' not in request:
            return False, "缺少action字段"
        
        return True, "请求验证通过"
