"""
验证工具
"""

import json
from typing import Dict, Any, Optional


def validate_json(data: str) -> tuple[bool, Optional[Dict[str, Any]], str]:
    """验证JSON字符串"""
    try:
        parsed = json.loads(data)
        if isinstance(parsed, dict):
            return True, parsed, "JSON验证通过"
        else:
            return False, None, "JSON必须是对象类型"
    except json.JSONDecodeError as e:
        return False, None, f"JSON解析错误: {str(e)}"
    except Exception as e:
        return False, None, f"验证失败: {str(e)}"


def validate_parameters(parameters: Dict[str, Any], schema: Dict[str, Any]) -> tuple[bool, str]:
    """验证参数"""
    try:
        # 验证必需参数
        required_params = schema.get('required', [])
        for param_name in required_params:
            if param_name not in parameters:
                return False, f"缺少必需参数: {param_name}"
        
        # 验证参数类型
        properties = schema.get('properties', {})
        for param_name, param_value in parameters.items():
            if param_name in properties:
                property_schema = properties[param_name]
                expected_type = property_schema.get('type')
                
                if expected_type:
                    if expected_type == 'string' and not isinstance(param_value, str):
                        return False, f"参数 {param_name} 必须是字符串类型"
                    elif expected_type == 'number' and not isinstance(param_value, (int, float)):
                        return False, f"参数 {param_name} 必须是数字类型"
                    elif expected_type == 'boolean' and not isinstance(param_value, bool):
                        return False, f"参数 {param_name} 必须是布尔类型"
                    elif expected_type == 'array' and not isinstance(param_value, list):
                        return False, f"参数 {param_name} 必须是数组类型"
                    elif expected_type == 'object' and not isinstance(param_value, dict):
                        return False, f"参数 {param_name} 必须是对象类型"
        
        return True, "参数验证通过"
        
    except Exception as e:
        return False, f"参数验证失败: {str(e)}"


def validate_template_definition(definition: Dict[str, Any]) -> tuple[bool, str]:
    """验证模板定义"""
    try:
        # 验证必需字段
        required_fields = ['tasks', 'parameters']
        for field in required_fields:
            if field not in definition:
                return False, f"模板定义缺少必需字段: {field}"
        
        # 验证任务列表
        if not isinstance(definition.get('tasks'), list):
            return False, "tasks必须是列表类型"
        
        # 验证参数定义
        if not isinstance(definition.get('parameters'), dict):
            return False, "parameters必须是字典类型"
        
        return True, "模板定义验证通过"
        
    except Exception as e:
        return False, f"模板定义验证失败: {str(e)}"
