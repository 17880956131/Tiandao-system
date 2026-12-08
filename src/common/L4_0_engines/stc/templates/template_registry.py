"""模板注册表 — A类接线型（配置驱动注册）

接线元数据来源: JSON模板文件 (definitions/*.json)
执行逻辑: common.L4_0_engines.stc.templates.template_registry.TemplateRegistry

A类降解记录：
  - 2026-07-15: 标记为配置驱动注册，接线逻辑已配置化
"""

from common.L3_0_base import BaseModule
import logging
from typing import Dict, Any, List, Optional

from .standard_template import StandardTemplate
from .template_manager import get_template_manager


class TemplateRegistry(BaseModule):
    """模板注册表"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.template_manager = get_template_manager()
        
        # 模板分类
        self.categories = {
            'system': '系统管理模板',
            'automation': '自动化任务模板',
            'monitoring': '监控模板',
            'data': '数据处理模板',
            'modeling': '建模模板',
            'tools': '工具执行模板'
        }
        
        # 模板索引
        self.template_index: Dict[str, Dict[str, Any]] = {}
    
    async def initialize(self) -> bool:
        """初始化模板注册表"""
        try:
            self.logger.info("开始初始化模板注册表")
            
            # 构建模板索引
            await self._build_template_index()
            
            self.logger.info("模板注册表初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"模板注册表初始化失败: {str(e)}")
            return False
    
    async def _build_template_index(self):
        """构建模板索引"""
        templates = await self.template_manager.get_all_templates()
        
        for template in templates:
            # 确定模板分类
            category = self._determine_category(template)
            
            # 添加到索引
            self.template_index[template.name] = {
                'name': template.name,
                'description': template.description,
                'version': template.version,
                'category': category,
                'tags': template.tags,
                'author': template.author
            }
    
    def _determine_category(self, template: StandardTemplate) -> str:
        """确定模板分类"""
        # 根据模板名称或标签判断分类
        template_name_lower = template.name.lower()
        
        if any(tag in template.tags for tag in ['system', 'maintenance']):
            return 'system'
        elif any(tag in template.tags for tag in ['automation', 'update']):
            return 'automation'
        elif any(tag in template.tags for tag in ['monitor', 'scan']):
            return 'monitoring'
        elif any(tag in template.tags for tag in ['data', 'process']):
            return 'data'
        elif any(tag in template.tags for tag in ['model', 'train']):
            return 'modeling'
        elif any(tag in template.tags for tag in ['tool', 'execute']):
            return 'tools'
        
        # 根据名称判断
        if 'system' in template_name_lower or 'maintain' in template_name_lower:
            return 'system'
        elif 'auto' in template_name_lower or 'update' in template_name_lower:
            return 'automation'
        elif 'monitor' in template_name_lower or 'scan' in template_name_lower:
            return 'monitoring'
        elif 'data' in template_name_lower or 'process' in template_name_lower:
            return 'data'
        elif 'model' in template_name_lower or 'train' in template_name_lower:
            return 'modeling'
        elif 'tool' in template_name_lower or 'execute' in template_name_lower:
            return 'tools'
        
        # 默认分类
        return 'system'
    
    async def register_template(self, template: StandardTemplate) -> bool:
        """注册模板"""
        try:
            # 注册到模板管理器
            if await self.template_manager.register_template(template):
                # 更新索引
                category = self._determine_category(template)
                self.template_index[template.name] = {
                    'name': template.name,
                    'description': template.description,
                    'version': template.version,
                    'category': category,
                    'tags': template.tags,
                    'author': template.author
                }
                
                self.logger.info(f"模板注册到注册表: {template.name}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"注册模板失败: {str(e)}")
            return False
    
    async def unregister_template(self, template_name: str) -> bool:
        """注销模板"""
        try:
            # 从模板管理器注销
            if await self.template_manager.unregister_template(template_name):
                # 从索引中移除
                if template_name in self.template_index:
                    del self.template_index[template_name]
                
                self.logger.info(f"模板从注册表注销: {template_name}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"注销模板失败: {str(e)}")
            return False
    
    async def get_templates_by_category(self, category: str) -> List[Dict[str, Any]]:
        """根据分类获取模板"""
        return [info for info in self.template_index.values() 
                if info['category'] == category]
    
    async def get_all_categories(self) -> Dict[str, str]:
        """获取所有分类"""
        return self.categories.copy()
    
    async def search_templates(self, keyword: str) -> List[Dict[str, Any]]:
        """搜索模板"""
        results = []
        keyword_lower = keyword.lower()
        
        for info in self.template_index.values():
            if (keyword_lower in info['name'].lower() or
                keyword_lower in info['description'].lower() or
                any(keyword_lower in tag.lower() for tag in info['tags'])):
                results.append(info)
        
        return results
    
    async def get_template_info(self, template_name: str) -> Optional[Dict[str, Any]]:
        """获取模板信息"""
        return self.template_index.get(template_name)


# 全局模板注册表实例
template_registry = TemplateRegistry()


def get_template_registry() -> TemplateRegistry:
    """获取模板注册表实例"""
    return template_registry
