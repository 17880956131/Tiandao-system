"""
分类管理器
管理任务分类的注册、查询和统计
"""

from common.L3_0_base import BaseModule
import logging
from typing import Dict, Any, List, Optional

from .task_classifier import TaskClassifier, TaskClassification, TaskCategory, TaskPriorityLevel
_logger = logging.getLogger(__name__)


class ClassificationManager(BaseModule):
    """分类管理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.classifier = TaskClassifier()
        
        # 分类存储
        self.classifications: Dict[str, TaskClassification] = {}
        
        # 分类索引
        self.classifications_by_category: Dict[TaskCategory, List[str]] = {
            category: [] for category in TaskCategory
        }
        
        self.classifications_by_priority: Dict[TaskPriorityLevel, List[str]] = {
            priority: [] for priority in TaskPriorityLevel
        }
    
    async def initialize(self) -> bool:
        """初始化分类管理器"""
        try:
            self.logger.info("初始化分类管理器")
            return True
        except Exception as e:
            self.logger.error(f"分类管理器初始化失败: {str(e)}")
            return False
    
    async def classify_task(self, task_id: str, task_type: str, data: Dict[str, Any], priority: int = 0) -> TaskClassification:
        """分类任务"""
        try:
            classification = self.classifier.classify_task(task_id, task_type, data, priority)
            
            # 存储分类结果
            self.classifications[task_id] = classification
            
            # 更新分类索引
            self.classifications_by_category[classification.category].append(task_id)
            self.classifications_by_priority[classification.priority_level].append(task_id)
            
            self.logger.info(f"任务分类完成: {task_id} -> {classification.category.value}")
            return classification
            
        except Exception as e:
            self.logger.error(f"任务分类失败: {str(e)}")
            raise
    
    async def get_classification(self, task_id: str) -> Optional[TaskClassification]:
        """获取任务分类"""
        return self.classifications.get(task_id)
    
    async def get_classifications_by_category(self, category: TaskCategory) -> List[TaskClassification]:
        """根据分类获取任务分类"""
        task_ids = self.classifications_by_category.get(category, [])
        return [self.classifications[task_id] for task_id in task_ids]
    
    async def get_classifications_by_priority(self, priority: TaskPriorityLevel) -> List[TaskClassification]:
        """根据优先级获取任务分类"""
        task_ids = self.classifications_by_priority.get(priority, [])
        return [self.classifications[task_id] for task_id in task_ids]
    
    async def get_all_classifications(self) -> List[TaskClassification]:
        """获取所有任务分类"""
        return list(self.classifications.values())
    
    async def get_statistics(self) -> Dict[str, Any]:
        """获取分类统计"""
        try:
            # 分类统计
            category_stats = {}
            for category in TaskCategory:
                count = len(self.classifications_by_category.get(category, []))
                category_stats[category.value] = count
            
            # 优先级统计
            priority_stats = {}
            for priority in TaskPriorityLevel:
                count = len(self.classifications_by_priority.get(priority, []))
                priority_stats[priority.value] = count
            
            # 总统计
            total_classifications = len(self.classifications)
            
            return {
                'total_classifications': total_classifications,
                'category_statistics': category_stats,
                'priority_statistics': priority_stats,
                'average_confidence': self._calculate_average_confidence()
            }
            
        except Exception as e:
            self.logger.error(f"获取分类统计失败: {str(e)}")
            return {}
    
    def _calculate_average_confidence(self) -> float:
        """计算平均置信度"""
        if not self.classifications:
            return 0.0
        
        total_confidence = sum(classification.confidence for classification in self.classifications.values())
        return total_confidence / len(self.classifications)
    
    async def update_classification(self, task_id: str, classification: TaskClassification):
        """更新任务分类"""
        try:
            if task_id not in self.classifications:
                self.logger.warning(f"任务分类不存在: {task_id}")
                return
            
            old_classification = self.classifications[task_id]
            
            # 从旧索引中移除
            try:
                self.classifications_by_category[old_classification.category].remove(task_id)
            except ValueError as e:
                _logger.warning("update_classification 执行失败: %s", e)
            
            try:
                self.classifications_by_priority[old_classification.priority_level].remove(task_id)
            except ValueError as e:
                _logger.warning("update_classification 执行失败: %s", e)
            
            # 更新分类
            self.classifications[task_id] = classification
            
            # 添加到新索引
            self.classifications_by_category[classification.category].append(task_id)
            self.classifications_by_priority[classification.priority_level].append(task_id)
            
            self.logger.info(f"任务分类更新完成: {task_id}")
            
        except Exception as e:
            self.logger.error(f"更新任务分类失败: {str(e)}")
    
    async def delete_classification(self, task_id: str):
        """删除任务分类"""
        try:
            if task_id not in self.classifications:
                return
            
            classification = self.classifications[task_id]
            
            # 从索引中移除
            try:
                self.classifications_by_category[classification.category].remove(task_id)
            except ValueError as e:
                _logger.warning("delete_classification 执行失败: %s", e)
            
            try:
                self.classifications_by_priority[classification.priority_level].remove(task_id)
            except ValueError as e:
                _logger.warning("delete_classification 执行失败: %s", e)
            
            # 从存储中移除
            del self.classifications[task_id]
            
            self.logger.info(f"任务分类删除完成: {task_id}")
            
        except Exception as e:
            self.logger.error(f"删除任务分类失败: {str(e)}")
    
    async def cleanup_old_classifications(self, max_age: int = 86400):
        """清理旧的分类记录"""
        try:
            # 这里可以实现根据时间清理旧分类的逻辑
            # 目前简单实现
            self.logger.info("清理旧分类记录")
            
        except Exception as e:
            self.logger.error(f"清理旧分类记录失败: {str(e)}")


# 全局分类管理器实例
classification_manager = ClassificationManager()


def get_classification_manager() -> ClassificationManager:
    """获取分类管理器实例"""
    return classification_manager
