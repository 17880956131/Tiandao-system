"""
任务分类器
实现任务的标准化分类
"""

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.task.classification_types import (
    TaskCategory, TaskPriorityLevel, TaskClassification,
)
from typing import Dict, Any, List


class TaskClassifier(BaseModule):
    """任务分类器"""
    
    def __init__(self):
        # 任务类型到分类的映射
        self.task_type_mapping = {
            # 系统任务
            'initialize': (TaskCategory.SYSTEM, TaskPriorityLevel.HIGH),
            'shutdown': (TaskCategory.SYSTEM, TaskPriorityLevel.HIGH),
            'system_maintenance': (TaskCategory.SYSTEM, TaskPriorityLevel.MEDIUM),
            
            # 自动化任务
            'update_check': (TaskCategory.AUTOMATION, TaskPriorityLevel.LOW),
            'update_download': (TaskCategory.AUTOMATION, TaskPriorityLevel.MEDIUM),
            'update_install': (TaskCategory.AUTOMATION, TaskPriorityLevel.HIGH),
            'version_rollback': (TaskCategory.AUTOMATION, TaskPriorityLevel.CRITICAL),
            
            # 执行任务
            'process_interaction': (TaskCategory.EXECUTION, TaskPriorityLevel.MEDIUM),
            'simulate_physics': (TaskCategory.EXECUTION, TaskPriorityLevel.HIGH),
            'update_parameters': (TaskCategory.EXECUTION, TaskPriorityLevel.MEDIUM),
            'train_model': (TaskCategory.EXECUTION, TaskPriorityLevel.HIGH),
            'save_state': (TaskCategory.EXECUTION, TaskPriorityLevel.MEDIUM),
            'load_state': (TaskCategory.EXECUTION, TaskPriorityLevel.HIGH),
            
            # 数据处理任务
            'data_collection': (TaskCategory.DATA, TaskPriorityLevel.MEDIUM),
            'data_processing': (TaskCategory.DATA, TaskPriorityLevel.MEDIUM),
            'model_training': (TaskCategory.MODELING, TaskPriorityLevel.HIGH),
            'model_evaluation': (TaskCategory.MODELING, TaskPriorityLevel.MEDIUM),
            
            # 监控任务
            'system_scan': (TaskCategory.MONITORING, TaskPriorityLevel.LOW),
            'dependency_check': (TaskCategory.MONITORING, TaskPriorityLevel.LOW),
            'performance_monitoring': (TaskCategory.MONITORING, TaskPriorityLevel.LOW),
            
            # 工具执行任务
            'execute_tool': (TaskCategory.TOOLS, TaskPriorityLevel.MEDIUM),
            'tools_parallel_execution': (TaskCategory.TOOLS, TaskPriorityLevel.HIGH),
            'tool_registration': (TaskCategory.TOOLS, TaskPriorityLevel.LOW),
            
            # 规划任务
            'action_planning': (TaskCategory.PLANNING, TaskPriorityLevel.MEDIUM),
            'command_parsing': (TaskCategory.PLANNING, TaskPriorityLevel.MEDIUM),
            'execution_monitoring': (TaskCategory.PLANNING, TaskPriorityLevel.LOW),
            'coordinate_task': (TaskCategory.PLANNING, TaskPriorityLevel.HIGH),
            'plan_task': (TaskCategory.PLANNING, TaskPriorityLevel.MEDIUM),
            'execute_tool_new': (TaskCategory.TOOLS, TaskPriorityLevel.MEDIUM)
        }
        
        # 子分类定义
        self.subcategories = {
            TaskCategory.SYSTEM: ['initialization', 'maintenance', 'configuration'],
            TaskCategory.AUTOMATION: ['updates', 'version_control', 'deployment'],
            TaskCategory.EXECUTION: ['interaction', 'simulation', 'training', 'state_management'],
            TaskCategory.DATA: ['collection', 'processing', 'analysis'],
            TaskCategory.MODELING: ['training', 'evaluation', 'optimization'],
            TaskCategory.MONITORING: ['system_health', 'performance', 'security'],
            TaskCategory.TOOLS: ['execution', 'registration', 'management'],
            TaskCategory.PLANNING: ['action', 'command', 'monitoring', 'coordination']
        }
    
    def classify_task(self, task_id: str, task_type: str, data: Dict[str, Any], priority: int = 0) -> TaskClassification:
        """分类任务"""
        # 获取基本分类
        category, priority_level = self.task_type_mapping.get(
            task_type, 
            (TaskCategory.EXECUTION, TaskPriorityLevel.MEDIUM)
        )
        
        # 根据优先级调整优先级级别
        if priority >= 3:
            priority_level = TaskPriorityLevel.CRITICAL
        elif priority >= 2:
            priority_level = TaskPriorityLevel.HIGH
        elif priority == 1:
            priority_level = TaskPriorityLevel.MEDIUM
        else:
            priority_level = TaskPriorityLevel.LOW
        
        # 确定子分类
        subcategory = self._determine_subcategory(category, task_type)
        
        # 生成标签
        tags = self._generate_tags(category, subcategory, task_type)
        
        # 计算置信度
        confidence = self._calculate_confidence(task_type)
        
        return TaskClassification(
            task_id=task_id,
            category=category,
            priority_level=priority_level,
            subcategory=subcategory,
            tags=tags,
            confidence=confidence
        )
    
    def _determine_subcategory(self, category: TaskCategory, task_type: str) -> str:
        """确定子分类"""
        # 根据任务类型确定子分类
        if category == TaskCategory.SYSTEM:
            if task_type == 'initialize':
                return 'initialization'
            elif task_type == 'system_maintenance':
                return 'maintenance'
            else:
                return 'configuration'
                
        elif category == TaskCategory.AUTOMATION:
            if 'update' in task_type:
                return 'updates'
            elif 'version' in task_type:
                return 'version_control'
            else:
                return 'deployment'
                
        elif category == TaskCategory.EXECUTION:
            if 'interaction' in task_type:
                return 'interaction'
            elif 'simulate' in task_type:
                return 'simulation'
            elif 'train' in task_type:
                return 'training'
            elif 'state' in task_type:
                return 'state_management'
            else:
                return 'general'
                
        elif category == TaskCategory.DATA:
            if 'collection' in task_type:
                return 'collection'
            elif 'processing' in task_type:
                return 'processing'
            else:
                return 'analysis'
                
        elif category == TaskCategory.MODELING:
            if 'training' in task_type:
                return 'training'
            elif 'evaluation' in task_type:
                return 'evaluation'
            else:
                return 'optimization'
                
        elif category == TaskCategory.MONITORING:
            if 'scan' in task_type or 'check' in task_type:
                return 'system_health'
            elif 'performance' in task_type:
                return 'performance'
            else:
                return 'security'
                
        elif category == TaskCategory.TOOLS:
            if 'execute' in task_type:
                return 'execution'
            elif 'register' in task_type:
                return 'registration'
            else:
                return 'management'
                
        elif category == TaskCategory.PLANNING:
            if 'action' in task_type:
                return 'action'
            elif 'command' in task_type:
                return 'command'
            elif 'monitoring' in task_type:
                return 'monitoring'
            elif 'coordinate' in task_type:
                return 'coordination'
            else:
                return 'general'
                
        return 'general'
    
    def _generate_tags(self, category: TaskCategory, subcategory: str, task_type: str) -> List[str]:
        """生成标签"""
        tags = [category.value, subcategory]
        
        # 根据任务类型添加额外标签
        if 'update' in task_type:
            tags.append('update')
        elif 'scan' in task_type:
            tags.append('scan')
        elif 'train' in task_type:
            tags.append('training')
        elif 'execute' in task_type:
            tags.append('execution')
        elif 'monitor' in task_type:
            tags.append('monitoring')
        
        return tags
    
    def _calculate_confidence(self, task_type: str) -> float:
        """计算分类置信度"""
        if task_type in self.task_type_mapping:
            return 0.95  # 精确匹配,高置信度
        else:
            return 0.70  # 默认分类,中等置信度
    
    def get_category_statistics(self, classifications: List[TaskClassification]) -> Dict[str, int]:
        """获取分类统计"""
        stats = {category.value: 0 for category in TaskCategory}
        
        for classification in classifications:
            stats[classification.category.value] += 1
        
        return stats
