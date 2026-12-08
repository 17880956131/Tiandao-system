"""
硬件模板定义
"""

from common.L3_0_base import BaseModule
from typing import Dict, Any, List
import json
import logging

logger = logging.getLogger(__name__)

class HardwareTemplate(BaseModule):
    """硬件设计模板"""
    
    def __init__(self, template_data: Dict[str, Any]):
        self.name = template_data.get("name", "unnamed_template")
        self.description = template_data.get("description", "")
        self.components = template_data.get("components", [])
        self.software = template_data.get("software", {})
        self.constraints = template_data.get("constraints", {})
        self.design_rules = template_data.get("design_rules", {})
        
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "description": self.description,
            "components": self.components,
            "software": self.software,
            "constraints": self.constraints,
            "design_rules": self.design_rules
        }
        
    def validate(self) -> bool:
        """验证模板完整性"""
        required_fields = ["name", "components"]
        for field in required_fields:
            if not getattr(self, field):
                logger.error(f"模板缺少必要字段: {field}")
                return False
        return True
        
    def get_component_count(self) -> int:
        """获取组件数量"""
        return len(self.components)
        
    def get_total_cost_estimate(self) -> float:
        """估算总成本"""
        total_cost = 0
        for component in self.components:
            total_cost += component.get("quantity", 1) * component.get("unit_price", 0)
        return total_cost
        
    def add_component(self, component: Dict[str, Any]):
        """添加组件"""
        self.components.append(component)
        
    def remove_component(self, component_name: str):
        """移除组件"""
        self.components = [c for c in self.components if c.get("name") != component_name]
        
    def update_component(self, component_name: str, updates: Dict[str, Any]):
        """更新组件信息"""
        for component in self.components:
            if component.get("name") == component_name:
                component.update(updates)
                break
                
    def get_components_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按类别获取组件"""
        return [c for c in self.components if c.get("category") == category]
        
    def has_component(self, component_name: str) -> bool:
        """检查是否包含指定组件"""
        return any(c.get("name") == component_name for c in self.components)
        
    def get_software_requirements(self) -> List[str]:
        """获取软件需求"""
        requirements = []
        if "firmware" in self.software:
            requirements.append(f"固件: {self.software['firmware']}")
        if "libraries" in self.software:
            requirements.extend([f"库: {lib}" for lib in self.software["libraries"]])
        if "services" in self.software:
            requirements.extend([f"服务: {svc}" for svc in self.software["services"]])
        return requirements
        
    def check_constraints(self, design_params: Dict[str, Any]) -> List[str]:
        """检查设计参数是否满足约束"""
        issues = []
        
        # 检查成本约束
        if "max_cost" in self.constraints:
            estimated_cost = self.get_total_cost_estimate()
            if estimated_cost > self.constraints["max_cost"]:
                issues.append(f"设计成本({estimated_cost})超过最大限制({self.constraints['max_cost']})")
                
        # 检查尺寸约束
        if "max_size" in self.constraints:
            # 这里应该检查实际尺寸
            pass
            
        # 检查功耗约束
        if "max_power" in self.constraints:
            # 这里应该检查实际功耗
            pass
            
        return issues
        
    def generate_bom(self) -> List[Dict[str, Any]]:
        """生成BOM清单"""
        bom = []
        for component in self.components:
            bom_item = {
                "name": component["name"],
                "quantity": component.get("quantity", 1),
                "category": component.get("category", "unknown"),
                "part_number": component.get("part_number", ""),
                "supplier": component.get("supplier", "建议供应商"),
                "unit_price": component.get("unit_price", 0),
                "total_price": component.get("quantity", 1) * component.get("unit_price", 0)
            }
            bom.append(bom_item)
        return bom
        
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        
    @classmethod
    def from_json(cls, json_str: str) -> 'HardwareTemplate':
        """从JSON字符串创建模板"""
        data = json.loads(json_str)
        return cls(data)
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HardwareTemplate':
        """从字典创建模板"""
        return cls(data)
        
    def __str__(self) -> str:
        return f"HardwareTemplate(name='{self.name}', components={len(self.components)})"
        
    def __repr__(self) -> str:
        return self.__str__()
