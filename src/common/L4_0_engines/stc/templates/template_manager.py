"""模板管理器 — A类接线型（配置驱动注册）

接线元数据来源: JSON模板文件 (definitions/*.json)
执行逻辑: common.L4_0_engines.stc.templates.template_manager.TemplateManager

A类降解记录：
  - 2026-07-15: 标记为配置驱动注册，接线逻辑已配置化
"""

from common.L3_0_base import BaseModule
import os
import logging
from typing import Dict, Any, List, Optional

from .standard_template import StandardTemplate
from common.L4_0_engines.stc.core.config_manager import get_config_manager


class TemplateManager(BaseModule):
    """模板管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config_manager = get_config_manager()
        
        # 模板存储
        self.templates: Dict[str, StandardTemplate] = {}
        
        # 模板目录
        self.template_directory = os.path.join(
            os.path.dirname(__file__),
            'definitions'
        )
    
    async def initialize(self) -> bool:
        """初始化模板管理器"""
        try:
            self.logger.info("开始初始化模板管理器")
            
            # 确保模板目录存在
            if not os.path.exists(self.template_directory):
                os.makedirs(self.template_directory)
            
            # 加载所有模板
            await self.load_all_templates()
            
            self.logger.info(f"模板管理器初始化完成,加载了 {len(self.templates)} 个模板")
            return True
            
        except Exception as e:
            self.logger.error(f"模板管理器初始化失败: {str(e)}")
            return False
    
    async def load_all_templates(self):
        """加载所有模板"""
        try:
            if not os.path.exists(self.template_directory):
                return
            
            # 获取所有模板文件
            template_files = [f for f in os.listdir(self.template_directory) 
                            if f.endswith('.json')]
            
            # 加载每个模板
            for template_file in template_files:
                template_name = os.path.splitext(template_file)[0]
                template = StandardTemplate.load_template(template_name)
                
                if template:
                    self.templates[template_name] = template
                    self.logger.info(f"模板加载成功: {template_name}")
                    
        except Exception as e:
            self.logger.error(f"加载模板失败: {str(e)}")
    
    async def get_template(self, template_name: str) -> Optional[StandardTemplate]:
        """获取模板"""
        if template_name in self.templates:
            return self.templates[template_name]
        
        # 尝试从文件加载
        template = StandardTemplate.load_template(template_name)
        if template:
            self.templates[template_name] = template
            return template
        
        return None
    
    async def register_template(self, template: StandardTemplate) -> bool:
        """注册模板"""
        try:
            # 验证模板
            is_valid, message = template.validate()
            if not is_valid:
                self.logger.error(f"模板验证失败: {message}")
                return False
            
            # 保存模板
            if await template.save():
                self.templates[template.name] = template
                self.logger.info(f"模板注册成功: {template.name}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"注册模板失败: {str(e)}")
            return False
    
    async def unregister_template(self, template_name: str) -> bool:
        """注销模板"""
        try:
            if template_name in self.templates:
                # 删除文件
                template_path = os.path.join(
                    self.template_directory,
                    f'{template_name}.json'
                )
                
                if os.path.exists(template_path):
                    os.remove(template_path)
                
                # 从内存中移除
                del self.templates[template_name]
                self.logger.info(f"模板注销成功: {template_name}")
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"注销模板失败: {str(e)}")
            return False
    
    async def get_all_templates(self) -> List[StandardTemplate]:
        """获取所有模板"""
        return list(self.templates.values())
    
    async def get_templates_by_tag(self, tag: str) -> List[StandardTemplate]:
        """根据标签获取模板"""
        return [template for template in self.templates.values() 
                if tag in template.tags]
    
    async def search_templates(self, keyword: str) -> List[StandardTemplate]:
        """搜索模板"""
        results = []
        keyword_lower = keyword.lower()
        
        for template in self.templates.values():
            if (keyword_lower in template.name.lower() or
                keyword_lower in template.description.lower() or
                any(keyword_lower in tag.lower() for tag in template.tags)):
                results.append(template)
        
        return results
    
    async def update_template(self, template_name: str, updates: Dict[str, Any]) -> bool:
        """更新模板"""
        try:
            template = await self.get_template(template_name)
            if not template:
                self.logger.error(f"模板不存在: {template_name}")
                return False
            
            # 更新模板属性
            if 'description' in updates:
                template.description = updates['description']
            if 'version' in updates:
                template.version = updates['version']
            if 'author' in updates:
                template.author = updates['author']
            if 'tags' in updates:
                template.tags = updates['tags']
            if 'definition' in updates:
                template.definition = updates['definition']
            
            # 保存更新
            return await template.save()
            
        except Exception as e:
            self.logger.error(f"更新模板失败: {str(e)}")
            return False
    
    async def validate_template(self, template_name: str) -> tuple[bool, str]:
        """验证模板"""
        template = await self.get_template(template_name)
        if not template:
            return False, f"模板不存在: {template_name}"
        
        return template.validate()


# 全局模板管理器实例
template_manager = TemplateManager()


def get_template_manager() -> TemplateManager:
    """获取模板管理器实例"""
    return template_manager
