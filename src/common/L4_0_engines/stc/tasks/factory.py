"""
任务工厂
负责创建不同类型的任务
"""

from common.L3_0_base import BaseModule
import logging
from typing import Dict, Any, Optional

from .task_types import StcTaskType, TaskPriority
from .manager import get_task_manager
from common.L1_0_definitions.types.stc.task_factory_types import TaskTemplate
_logger = logging.getLogger(__name__)


class TaskFactory(BaseModule):
    """任务工厂"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.task_manager = get_task_manager()
        
        # 任务模板定义
        self.task_templates = {
            StcTaskType.TEMPLATE_EXECUTION: TaskTemplate(
                task_type=StcTaskType.TEMPLATE_EXECUTION,
                default_priority=TaskPriority.NORMAL,
                required_params=['template_name', 'parameters'],
                optional_params=['timeout', 'retry_count'],
                description='执行标准化模板'
            ),
            StcTaskType.UPDATE_CHECK: TaskTemplate(
                task_type=StcTaskType.UPDATE_CHECK,
                default_priority=TaskPriority.LOW,
                required_params=[],
                optional_params=['force_check'],
                description='检查系统更新'
            ),
            StcTaskType.UPDATE_DOWNLOAD: TaskTemplate(
                task_type=StcTaskType.UPDATE_DOWNLOAD,
                default_priority=TaskPriority.NORMAL,
                required_params=['version'],
                optional_params=['force_download'],
                description='下载系统更新'
            ),
            StcTaskType.SYSTEM_SCAN: TaskTemplate(
                task_type=StcTaskType.SYSTEM_SCAN,
                default_priority=TaskPriority.LOW,
                required_params=[],
                optional_params=['scan_type'],
                description='扫描系统组件'
            ),
            StcTaskType.DEPENDENCY_CHECK: TaskTemplate(
                task_type=StcTaskType.DEPENDENCY_CHECK,
                default_priority=TaskPriority.LOW,
                required_params=[],
                optional_params=['check_all'],
                description='检查系统依赖'
            ),
            StcTaskType.TOOL_EXECUTION: TaskTemplate(
                task_type=StcTaskType.TOOL_EXECUTION,
                default_priority=TaskPriority.NORMAL,
                required_params=['tool_name', 'params'],
                optional_params=['timeout', 'requires_permission'],
                description='执行工具'
            ),
            StcTaskType.MODEL_TRAINING: TaskTemplate(
                task_type=StcTaskType.MODEL_TRAINING,
                default_priority=TaskPriority.HIGH,
                required_params=['model_name', 'dataset'],
                optional_params=['epochs', 'batch_size', 'learning_rate'],
                description='训练模型'
            ),
            StcTaskType.DATA_COLLECTION: TaskTemplate(
                task_type=StcTaskType.DATA_COLLECTION,
                default_priority=TaskPriority.NORMAL,
                required_params=['source', 'config'],
                optional_params=['filters', 'limit'],
                description='收集数据'
            )
        }
    
    async def create_task(self, task_type: str, data: Dict[str, Any], priority: Optional[TaskPriority] = None) -> str:
        """创建任务"""
        try:
            # 验证任务类型
            task_type_enum = StcTaskType(task_type)
            
            # 获取任务模板
            template = self.task_templates.get(task_type_enum)
            if not template:
                raise ValueError(f"未知的任务类型: {task_type}")
            
            # 验证必填参数
            for param in template.required_params:
                if param not in data:
                    raise ValueError(f"缺少必填参数: {param}")
            
            # 设置默认优先级
            if priority is None:
                priority = template.default_priority
            
            # 创建任务
            task_id = await self.task_manager.create_task(
                task_type=task_type,
                data=data,
                priority=priority
            )
            
            return task_id
            
        except ValueError as e:
            self.logger.error(f"创建任务失败: {str(e)}")
            raise
        except Exception as e:
            self.logger.error(f"创建任务失败: {str(e)}")
            raise
    
    def get_task_template(self, task_type: str) -> Optional[TaskTemplate]:
        """获取任务模板"""
        try:
            task_type_enum = StcTaskType(task_type)
            return self.task_templates.get(task_type_enum)
        except ValueError as e:
            _logger.warning("get_task_template 执行失败: %s", e)
            return None
    
    def get_available_task_types(self) -> list:
        """获取可用的任务类型"""
        return [task_type.value for task_type in self.task_templates.keys()]
    
    def validate_task_data(self, task_type: str, data: Dict[str, Any]) -> tuple[bool, str]:
        """验证任务数据"""
        try:
            # 验证任务类型
            task_type_enum = StcTaskType(task_type)
            
            # 获取任务模板
            template = self.task_templates.get(task_type_enum)
            if not template:
                return False, f"未知的任务类型: {task_type}"
            
            # 验证必填参数
            for param in template.required_params:
                if param not in data:
                    return False, f"缺少必填参数: {param}"
            
            return True, "验证通过"
            
        except ValueError as e:
            return False, str(e)
        except Exception as e:
            return False, f"验证失败: {str(e)}"


# 全局任务工厂实例
task_factory = TaskFactory()
