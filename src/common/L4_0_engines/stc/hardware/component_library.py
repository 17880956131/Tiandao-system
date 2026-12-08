"""
硬件组件库管理
"""

from common.L3_0_base import BaseModule
from typing import Dict, Any, List, Optional
import json
import logging

logger = logging.getLogger(__name__)

class ComponentLibrary(BaseModule):
    """硬件组件库"""
    
    def __init__(self):
        self.components = {}
        self.categories = {}
        self.initialized = False
        
    async def initialize(self) -> bool:
        """初始化组件库"""
        try:
            logger.info("开始初始化组件库")
            
            # 加载内置组件数据
            await self._load_builtin_components()
            
            # 加载自定义组件(如果有)
            # await self._load_custom_components()
            
            logger.info(f"组件库初始化完成,共加载 {len(self.components)} 个组件")
            self.initialized = True
            return True
            
        except Exception as e:
            logger.error(f"组件库初始化失败: {e}")
            return False
            
    async def shutdown(self) -> bool:
        """关闭组件库"""
        try:
            logger.info("开始关闭组件库")
            self.components.clear()
            self.categories.clear()
            logger.info("组件库关闭完成")
            return True
            
        except Exception as e:
            logger.error(f"组件库关闭失败: {e}")
            return False
            
    async def _load_builtin_components(self):
        """加载内置组件数据"""
        # 微控制器
        microcontrollers = [
            {
                "name": "ESP32",
                "category": "microcontroller",
                "description": "高性能WiFi+蓝牙微控制器",
                "specs": {
                    "cpu": "Tensilica Xtensa LX6",
                    "cores": 2,
                    "clock_speed": "240MHz",
                    "ram": "520KB",
                    "flash": "4MB",
                    "interfaces": ["WiFi", "Bluetooth", "I2C", "SPI", "UART"]
                },
                "price": 25.0,
                "suppliers": ["淘宝", "京东", "Digikey"],
                "power_consumption": "低功耗"
            },
            {
                "name": "Arduino Nano",
                "category": "microcontroller",
                "description": "基于ATmega328P的微控制器板",
                "specs": {
                    "cpu": "ATmega328P",
                    "cores": 1,
                    "clock_speed": "16MHz",
                    "ram": "2KB",
                    "flash": "32KB",
                    "interfaces": ["I2C", "SPI", "UART"]
                },
                "price": 30.0,
                "suppliers": ["淘宝", "京东", "Arduino官网"],
                "power_consumption": "低功耗"
            },
            {
                "name": "Raspberry Pi Pico",
                "category": "microcontroller",
                "description": "基于RP2040的微控制器板",
                "specs": {
                    "cpu": "RP2040",
                    "cores": 2,
                    "clock_speed": "133MHz",
                    "ram": "264KB",
                    "flash": "2MB",
                    "interfaces": ["I2C", "SPI", "UART", "GPIO"]
                },
                "price": 15.0,
                "suppliers": ["淘宝", "京东", "Raspberry Pi官网"],
                "power_consumption": "低功耗"
            }
        ]
        
        # 传感器
        sensors = [
            {
                "name": "DHT22",
                "category": "sensor",
                "description": "温湿度传感器",
                "specs": {
                    "type": "温湿度",
                    "temperature_range": "-40°C to 80°C",
                    "humidity_range": "0-100%",
                    "accuracy": "±0.5°C, ±2-5% RH",
                    "interface": "单总线"
                },
                "price": 5.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "极低功耗"
            },
            {
                "name": "BME280",
                "category": "sensor",
                "description": "温湿度气压传感器",
                "specs": {
                    "type": "温湿度气压",
                    "temperature_range": "-40°C to 85°C",
                    "humidity_range": "0-100%",
                    "pressure_range": "300-1100 hPa",
                    "interface": "I2C/SPI"
                },
                "price": 8.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "低功耗"
            },
            {
                "name": "HC-SR04",
                "category": "sensor",
                "description": "超声波测距模块",
                "specs": {
                    "type": "距离",
                    "range": "2cm-400cm",
                    "accuracy": "±3mm",
                    "interface": "GPIO"
                },
                "price": 10.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "中功耗"
            },
            {
                "name": "MQ-2",
                "category": "sensor",
                "description": "烟雾传感器",
                "specs": {
                    "type": "气体",
                    "detection_range": "300-10000 ppm",
                    "interface": "ADC"
                },
                "price": 6.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "中功耗"
            }
        ]
        
        # 显示屏
        displays = [
            {
                "name": "OLED Display",
                "category": "display",
                "description": "0.96寸OLED显示屏",
                "specs": {
                    "type": "OLED",
                    "resolution": "128x64",
                    "interface": "I2C",
                    "color": "单色"
                },
                "price": 15.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "低功耗"
            },
            {
                "name": "LCD 1602",
                "category": "display",
                "description": "16x2字符LCD显示屏",
                "specs": {
                    "type": "LCD",
                    "characters": "16x2",
                    "interface": "并行/I2C",
                    "color": "蓝底白字"
                },
                "price": 12.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "中功耗"
            },
            {
                "name": "TFT Display",
                "category": "display",
                "description": "2.8寸TFT触摸屏",
                "specs": {
                    "type": "TFT",
                    "resolution": "320x240",
                    "interface": "SPI",
                    "color": "彩色",
                    "touch": True
                },
                "price": 40.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "高功耗"
            }
        ]
        
        # 电源模块
        power_modules = [
            {
                "name": "LiPo Battery",
                "category": "power",
                "description": "3.7V锂电池",
                "specs": {
                    "voltage": "3.7V",
                    "capacity": "1000mAh",
                    "type": "锂电池"
                },
                "price": 20.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "N/A"
            },
            {
                "name": "Power Bank Module",
                "category": "power",
                "description": "移动电源模块",
                "specs": {
                    "input": "5V",
                    "output": "5V/2A",
                    "protection": "过充过放保护"
                },
                "price": 30.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "N/A"
            },
            {
                "name": "UPS HAT",
                "category": "power",
                "description": "树莓派UPS电源模块",
                "specs": {
                    "input": "5V",
                    "output": "5V/3A",
                    "battery": "18650 x 2",
                    "compatibility": "Raspberry Pi"
                },
                "price": 40.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "N/A"
            }
        ]
        
        # 计算机/开发板
        computers = [
            {
                "name": "Raspberry Pi 4",
                "category": "computer",
                "description": "树莓派4代开发板",
                "specs": {
                    "cpu": "Broadcom BCM2711",
                    "cores": 4,
                    "clock_speed": "1.5GHz",
                    "ram": "4GB/8GB",
                    "storage": "MicroSD",
                    "interfaces": ["USB 3.0", "GPIO", "HDMI", "Ethernet"]
                },
                "price": 80.0,
                "suppliers": ["淘宝", "京东", "Raspberry Pi官网"],
                "power_consumption": "中高功耗"
            },
            {
                "name": "RK3588",
                "category": "soc",
                "description": "高性能AIoT处理器",
                "specs": {
                    "cpu": "ARM Cortex-A76 + A55",
                    "cores": "4+4",
                    "clock_speed": "2.4GHz",
                    "npu": "6TOPS",
                    "interfaces": ["PCIe", "USB 3.0", "GPIO", "MIPI"]
                },
                "price": 150.0,
                "suppliers": ["淘宝", "京东"],
                "power_consumption": "高功耗"
            }
        ]
        
        # 存储所有组件
        all_components = microcontrollers + sensors + displays + power_modules + computers
        
        for component in all_components:
            self.add_component(component)
            
    async def _load_custom_components(self):
        """加载自定义组件(从文件或数据库)"""
        # 这里可以扩展为从文件或数据库加载自定义组件
        pass
        
    def add_component(self, component: Dict[str, Any]):
        """添加组件到库中"""
        component_name = component.get("name")
        if not component_name:
            logger.error("组件缺少名称")
            return
            
        self.components[component_name] = component
        
        # 更新类别索引
        category = component.get("category", "unknown")
        if category not in self.categories:
            self.categories[category] = []
        self.categories[category].append(component_name)
        
    def remove_component(self, component_name: str):
        """从库中移除组件"""
        if component_name in self.components:
            component = self.components.pop(component_name)
            category = component.get("category", "unknown")
            if category in self.categories:
                self.categories[category].remove(component_name)
                
    def get_component(self, component_name: str) -> Optional[Dict[str, Any]]:
        """获取组件信息"""
        return self.components.get(component_name)
        
    def get_components_by_category(self, category: str) -> List[Dict[str, Any]]:
        """按类别获取组件"""
        component_names = self.categories.get(category, [])
        return [self.components[name] for name in component_names]
        
    def search_components(self, keyword: str) -> List[Dict[str, Any]]:
        """搜索组件"""
        results = []
        keyword_lower = keyword.lower()
        
        for component in self.components.values():
            if (keyword_lower in component.get("name", "").lower() or
                keyword_lower in component.get("description", "").lower() or
                keyword_lower in component.get("category", "").lower()):
                results.append(component)
                
        return results
        
    def get_categories(self) -> List[str]:
        """获取所有组件类别"""
        return list(self.categories.keys())
        
    def get_component_count(self) -> int:
        """获取组件总数"""
        return len(self.components)
        
    def get_category_counts(self) -> Dict[str, int]:
        """获取各类别组件数量"""
        return {category: len(components) for category, components in self.categories.items()}
        
    def filter_components(self, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """根据条件筛选组件"""
        filtered = []
        
        for component in self.components.values():
            match = True
            
            # 按类别筛选
            if "category" in filters and component.get("category") != filters["category"]:
                match = False
                
            # 按价格筛选
            if "max_price" in filters and component.get("price", float('inf')) > filters["max_price"]:
                match = False
                
            # 按功耗筛选
            if "power_consumption" in filters:
                power_levels = {"极低功耗": 1, "低功耗": 2, "中功耗": 3, "中高功耗": 4, "高功耗": 5}
                component_power = power_levels.get(component.get("power_consumption", "中功耗"), 3)
                max_power = power_levels.get(filters["power_consumption"], 5)
                if component_power > max_power:
                    match = False
                    
            if match:
                filtered.append(component)
                
        return filtered
        
    def get_recommended_components(self, requirement: str) -> List[Dict[str, Any]]:
        """根据需求推荐组件"""
        recommendations = []
        
        # 简单的关键词匹配
        if "传感器" in requirement or "sensor" in requirement.lower():
            recommendations.extend(self.get_components_by_category("sensor"))
            
        if "显示屏" in requirement or "display" in requirement.lower():
            recommendations.extend(self.get_components_by_category("display"))
            
        if "控制" in requirement or "control" in requirement.lower():
            recommendations.extend(self.get_components_by_category("microcontroller"))
            
        if "树莓派" in requirement or "raspberry" in requirement.lower():
            recommendations.extend([c for c in self.components.values() if "Raspberry Pi" in c.get("name", "")])
            
        if "ESP32" in requirement or "esp32" in requirement.lower():
            recommendations.extend([c for c in self.components.values() if "ESP32" in c.get("name", "")])
            
        return recommendations[:5]  # 返回最多5个推荐
        
    def export_library(self, format_type: str = "json") -> str:
        """导出组件库"""
        if format_type == "json":
            return json.dumps(self.components, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"不支持的导出格式: {format_type}")
            
    def get_status(self) -> Dict[str, Any]:
        """获取组件库状态"""
        return {
            "initialized": self.initialized,
            "component_count": self.get_component_count(),
            "category_count": len(self.categories),
            "categories": self.get_categories()
        }
        
    def __str__(self) -> str:
        return f"ComponentLibrary(components={self.get_component_count()}, categories={len(self.categories)})"
        
    def __repr__(self) -> str:
        return self.__str__()
