"""
序列化工具
"""

import json


def serialize_task(task) -> str:
    """序列化任务"""
    try:
        task_dict = task.to_dict()
        return json.dumps(task_dict, ensure_ascii=False, indent=2)
    except Exception as e:
        raise ValueError(f"序列化任务失败: {str(e)}")


def deserialize_task(data: str):
    """反序列化任务"""
    try:
        task_dict = json.loads(data)
        
        from common.L4_0_engines.stc.tasks.manager import Task
        from common.L1_0_definitions.types.task_types import StcTaskType, TaskPriority
        from common.L4_0_engines.stc.tasks.manager import TaskStatus
        
        # 创建任务对象
        task = Task(
            task_id=task_dict['task_id'],
            task_type=StcTaskType(task_dict['task_type']),
            data=task_dict['data'],
            priority=TaskPriority(task_dict['priority']),
            status=TaskStatus(task_dict['status']),
            created_at=task_dict['created_at'],
            started_at=task_dict['started_at'],
            completed_at=task_dict['completed_at'],
            result=task_dict['result'],
            error=task_dict['error'],
            progress=task_dict['progress']
        )
        
        return task
        
    except Exception as e:
        raise ValueError(f"反序列化任务失败: {str(e)}")


def serialize_template(template) -> str:
    """序列化模板"""
    try:
        template_dict = {
            'name': template.name,
            'definition': template.definition,
            'description': template.description,
            'version': template.version,
            'author': template.author,
            'tags': template.tags,
            'created_at': template.created_at,
            'updated_at': template.updated_at
        }
        return json.dumps(template_dict, ensure_ascii=False, indent=2)
    except Exception as e:
        raise ValueError(f"序列化模板失败: {str(e)}")


def deserialize_template(data: str):
    """反序列化模板"""
    try:
        template_dict = json.loads(data)
        
        from common.L4_0_engines.stc.templates.standard_template import StandardTemplate
        
        template = StandardTemplate(
            name=template_dict['name'],
            definition=template_dict['definition'],
            description=template_dict.get('description', ''),
            version=template_dict.get('version', '1.0.0'),
            author=template_dict.get('author', 'STC Framework'),
            tags=template_dict.get('tags', []),
            created_at=template_dict.get('created_at', ''),
            updated_at=template_dict.get('updated_at', '')
        )
        
        return template
        
    except Exception as e:
        raise ValueError(f"反序列化模板失败: {str(e)}")
