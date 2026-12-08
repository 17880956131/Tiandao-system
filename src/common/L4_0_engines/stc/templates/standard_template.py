"""
标准化模板
定义STC框架的标准模板结构
"""


import json
import os
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class StandardTemplate:
    """标准化模板"""
    name: str
    definition: Dict[str, Any]
    description: str = ""
    version: str = "1.0.0"
    author: str = "STC Framework"
    tags: List[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    
    @classmethod
    def load_template(cls, template_name: str) -> Optional['StandardTemplate']:
        """加载模板"""
        try:
            template_path = os.path.join(
                os.path.dirname(__file__),
                'definitions',
                f'{template_name}.json'
            )
            
            if not os.path.exists(template_path):
                logging.warning(f"模板文件不存在: {template_path}")
                return None
            
            with open(template_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return cls(
                name=data.get('name', template_name),
                definition=data.get('definition', {}),
                description=data.get('description', ''),
                version=data.get('version', '1.0.0'),
                author=data.get('author', 'STC Framework'),
                tags=data.get('tags', []),
                created_at=data.get('created_at', ''),
                updated_at=data.get('updated_at', '')
            )
            
        except Exception as e:
            logging.error(f"加载模板失败: {str(e)}")
            return None
    
    async def save(self) -> bool:
        """保存模板"""
        try:
            template_dir = os.path.join(
                os.path.dirname(__file__),
                'definitions'
            )
            
            if not os.path.exists(template_dir):
                os.makedirs(template_dir)
            
            template_path = os.path.join(template_dir, f'{self.name}.json')
            
            data = {
                'name': self.name,
                'definition': self.definition,
                'description': self.description,
                'version': self.version,
                'author': self.author,
                'tags': self.tags,
                'created_at': self.created_at,
                'updated_at': self.updated_at
            }
            
            with open(template_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logging.info(f"模板保存成功: {template_path}")
            return True
            
        except Exception as e:
            logging.error(f"保存模板失败: {str(e)}")
            return False
    
    def validate(self) -> tuple[bool, str]:
        """验证模板"""
        try:
            # 验证必需字段
            if not self.name:
                return False, "模板名称不能为空"
            
            if not isinstance(self.definition, dict):
                return False, "模板定义必须是字典类型"
            
            # 验证模板结构
            required_keys = ['tasks', 'parameters']
            for key in required_keys:
                if key not in self.definition:
                    return False, f"模板定义缺少必需字段: {key}"
            
            # 验证任务列表
            if not isinstance(self.definition.get('tasks'), list):
                return False, "tasks必须是列表类型"
            
            # 验证参数定义
            if not isinstance(self.definition.get('parameters'), dict):
                return False, "parameters必须是字典类型"
            
            return True, "模板验证通过"
            
        except Exception as e:
            return False, f"验证失败: {str(e)}"
    
    def get_task_sequence(self) -> List[Dict[str, Any]]:
        """获取任务序列"""
        return self.definition.get('tasks', [])
    
    def get_parameters(self) -> Dict[str, Any]:
        """获取参数定义"""
        return self.definition.get('parameters', {})
    
    def get_required_parameters(self) -> List[str]:
        """获取必需参数列表"""
        parameters = self.get_parameters()
        return [name for name, param in parameters.items() 
                if param.get('required', False)]
    
    def validate_parameters(self, parameters: Dict[str, Any]) -> tuple[bool, str]:
        """验证参数"""
        try:
            required_params = self.get_required_parameters()
            
            # 检查必需参数
            for param_name in required_params:
                if param_name not in parameters:
                    return False, f"缺少必需参数: {param_name}"
            
            # 验证参数类型
            param_definitions = self.get_parameters()
            for param_name, param_value in parameters.items():
                if param_name in param_definitions:
                    expected_type = param_definitions[param_name].get('type')
                    if expected_type:
                        if expected_type == 'string' and not isinstance(param_value, str):
                            return False, f"参数 {param_name} 必须是字符串类型"
                        elif expected_type == 'number' and not isinstance(param_value, (int, float)):
                            return False, f"参数 {param_name} 必须是数字类型"
                        elif expected_type == 'boolean' and not isinstance(param_value, bool):
                            return False, f"参数 {param_name} 必须是布尔类型"
                        elif expected_type == 'array' and not isinstance(param_value, list):
                            return False, f"参数 {param_name} 必须是数组类型"
            
            return True, "参数验证通过"
            
        except Exception as e:
            return False, f"参数验证失败: {str(e)}"
