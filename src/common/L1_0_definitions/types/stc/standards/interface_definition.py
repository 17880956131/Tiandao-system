"""
接口定义
定义STC框架的标准化接口
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class ParameterDefinition:
    """参数定义"""
    name: str
    type: str
    required: bool = False
    default: Any = None
    description: str = ""
    validation_rules: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MethodDefinition:
    """方法定义"""
    name: str
    description: str
    parameters: List[ParameterDefinition] = field(default_factory=list)
    return_type: str = "object"
    is_async: bool = True


@dataclass
class InterfaceDefinition:
    """接口定义"""
    name: str
    description: str
    version: str
    methods: List[MethodDefinition] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    
    def add_method(self, method: MethodDefinition):
        """添加方法"""
        self.methods.append(method)
    
    def get_method(self, method_name: str) -> Optional[MethodDefinition]:
        """获取方法"""
        for method in self.methods:
            if method.name == method_name:
                return method
        return None
    
    def validate_parameters(self, method_name: str, parameters: Dict[str, Any]) -> tuple[bool, str]:
        """验证参数"""
        method = self.get_method(method_name)
        if not method:
            return False, f"方法不存在: {method_name}"
        
        # 验证必需参数
        for param in method.parameters:
            if param.required and param.name not in parameters:
                return False, f"缺少必需参数: {param.name}"
        
        # 验证参数类型
        for param_name, param_value in parameters.items():
            param_def = next((p for p in method.parameters if p.name == param_name), None)
            if param_def:
                if not self._validate_type(param_value, param_def.type):
                    return False, f"参数 {param_name} 类型错误,期望 {param_def.type}"
        
        return True, "参数验证通过"
    
    def _validate_type(self, value: Any, expected_type: str) -> bool:
        """验证类型"""
        if expected_type == "string":
            return isinstance(value, str)
        elif expected_type == "number":
            return isinstance(value, (int, float))
        elif expected_type == "boolean":
            return isinstance(value, bool)
        elif expected_type == "array":
            return isinstance(value, list)
        elif expected_type == "object":
            return isinstance(value, dict)
        elif expected_type == "any":
            return True
        return False
