"""
协议规范
定义STC框架的通信协议规范
"""

import json
from typing import Dict, Any, List
from dataclasses import dataclass, field


@dataclass
class ProtocolMessage:
    """协议消息"""
    action: str
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'action': self.action,
            'data': self.data,
            'metadata': self.metadata
        }
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'ProtocolMessage':
        """从JSON字符串创建"""
        data = json.loads(json_str)
        return cls(
            action=data['action'],
            data=data.get('data', {}),
            metadata=data.get('metadata', {})
        )


@dataclass
class ProtocolSpecification:
    """协议规范"""
    name: str
    version: str
    description: str
    message_types: List[str] = field(default_factory=list)
    error_codes: Dict[str, str] = field(default_factory=dict)
    
    def register_message_type(self, message_type: str):
        """注册消息类型"""
        if message_type not in self.message_types:
            self.message_types.append(message_type)
    
    def register_error_code(self, code: str, description: str):
        """注册错误代码"""
        self.error_codes[code] = description
    
    def validate_message(self, message: ProtocolMessage) -> tuple[bool, str]:
        """验证消息"""
        if message.action not in self.message_types:
            return False, f"不支持的消息类型: {message.action}"
        return True, "消息验证通过"
    
    def get_error_description(self, error_code: str) -> str:
        """获取错误描述"""
        return self.error_codes.get(error_code, "未知错误")


# STC标准协议规范实例
STC_PROTOCOL = ProtocolSpecification(
    name="STC Standard Protocol",
    version="1.0.0",
    description="STC框架标准通信协议",
    message_types=[
        'system_status',
        'system_initialize',
        'system_shutdown',
        'template_list',
        'template_get',
        'template_execute',
        'task_list',
        'task_get',
        'task_create',
        'task_cancel',
        'automation_execute',
        'execution_execute'
    ],
    error_codes={
        'INVALID_REQUEST': '无效的请求',
        'MISSING_PARAMETER': '缺少必需参数',
        'INVALID_PARAMETER': '参数无效',
        'NOT_FOUND': '资源不存在',
        'INTERNAL_ERROR': '内部错误',
        'PERMISSION_DENIED': '权限不足',
        'TIMEOUT': '请求超时',
        'CONFLICT': '资源冲突'
    }
)
