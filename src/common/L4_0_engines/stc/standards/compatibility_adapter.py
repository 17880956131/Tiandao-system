"""
兼容性适配器
确保STC框架与现有系统兼容
"""

from common.L3_0_base import BaseModule
import logging
from typing import Dict, Any


class CompatibilityAdapter(BaseModule):
    """兼容性适配器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def convert_legacy_task_to_stc(self, legacy_task: Dict[str, Any]) -> Dict[str, Any]:
        """将旧系统任务转换为STC任务格式"""
        try:
            # 映射任务类型
            task_type_mapping = {
                'INITIALIZE': 'initialize',
                'PROCESS_INTERACTION': 'process_interaction',
                'SIMULATE_PHYSICS': 'simulate_physics',
                'UPDATE_PARAMETERS': 'update_parameters',
                'TRAIN_MODEL': 'train_model',
                'SAVE_STATE': 'save_state',
                'LOAD_STATE': 'load_state',
                'EXECUTE_TOOL': 'execute_tool',
                'EXECUTE_TOOLS_PARALLEL': 'execute_tools_parallel',
                'ACTION_PLANNING': 'action_planning',
                'COMMAND_PARSING': 'command_parsing',
                'EXECUTION_MONITORING': 'execution_monitoring',
                'EXECUTE_TOOL_NEW': 'execute_tool_new',
                'COORDINATE_TASK': 'coordinate_task',
                'PLAN_TASK': 'plan_task',
                'REGISTER_TOOL': 'register_tool'
            }
            
            # 转换任务类型
            legacy_task_type = legacy_task.get('task_type', '')
            stc_task_type = task_type_mapping.get(legacy_task_type, legacy_task_type.lower())
            
            # 构建STC任务
            stc_task = {
                'task_type': stc_task_type,
                'data': legacy_task.get('data', {}),
                'priority': legacy_task.get('priority', 0)
            }
            
            return stc_task
            
        except Exception as e:
            self.logger.error(f"转换旧系统任务失败: {str(e)}")
            return {}
    
    def convert_stc_task_to_legacy(self, stc_task: Dict[str, Any]) -> Dict[str, Any]:
        """将STC任务转换为旧系统任务格式"""
        try:
            # 映射任务类型
            task_type_mapping = {
                'initialize': 'INITIALIZE',
                'process_interaction': 'PROCESS_INTERACTION',
                'simulate_physics': 'SIMULATE_PHYSICS',
                'update_parameters': 'UPDATE_PARAMETERS',
                'train_model': 'TRAIN_MODEL',
                'save_state': 'SAVE_STATE',
                'load_state': 'LOAD_STATE',
                'execute_tool': 'EXECUTE_TOOL',
                'execute_tools_parallel': 'EXECUTE_TOOLS_PARALLEL',
                'action_planning': 'ACTION_PLANNING',
                'command_parsing': 'COMMAND_PARSING',
                'execution_monitoring': 'EXECUTION_MONITORING',
                'execute_tool_new': 'EXECUTE_TOOL_NEW',
                'coordinate_task': 'COORDINATE_TASK',
                'plan_task': 'PLAN_TASK',
                'register_tool': 'REGISTER_TOOL'
            }
            
            # 转换任务类型
            stc_task_type = stc_task.get('task_type', '')
            legacy_task_type = task_type_mapping.get(stc_task_type, stc_task_type.upper())
            
            # 构建旧系统任务
            legacy_task = {
                'task_type': legacy_task_type,
                'data': stc_task.get('data', {}),
                'priority': stc_task.get('priority', 0)
            }
            
            return legacy_task
            
        except Exception as e:
            self.logger.error(f"转换STC任务失败: {str(e)}")
            return {}
    
    def convert_legacy_status_to_stc(self, legacy_status: Dict[str, Any]) -> Dict[str, Any]:
        """将旧系统状态转换为STC状态格式"""
        try:
            # 转换状态数据
            stc_status = {
                'status': legacy_status.get('status', 'unknown'),
                'timestamp': legacy_status.get('timestamp'),
                'components': legacy_status.get('components', []),
                'metrics': legacy_status.get('metrics', {})
            }
            
            return stc_status
            
        except Exception as e:
            self.logger.error(f"转换旧系统状态失败: {str(e)}")
            return {}
    
    def validate_legacy_request(self, legacy_request: Dict[str, Any]) -> tuple[bool, str]:
        """验证旧系统请求"""
        try:
            # 验证必需字段
            if 'action' not in legacy_request:
                return False, "缺少action字段"
            
            if 'data' not in legacy_request:
                return False, "缺少data字段"
            
            return True, "请求验证通过"
            
        except Exception as e:
            self.logger.error(f"验证旧系统请求失败: {str(e)}")
            return False, str(e)
    
    def adapt_legacy_request(self, legacy_request: Dict[str, Any]) -> Dict[str, Any]:
        """适配旧系统请求"""
        try:
            # 验证请求
            is_valid, message = self.validate_legacy_request(legacy_request)
            if not is_valid:
                return {
                    'status': 'error',
                    'message': message
                }
            
            # 映射action
            action_mapping = {
                'GET_STATUS': 'system_status',
                'INITIALIZE': 'system_initialize',
                'SHUTDOWN': 'system_shutdown',
                'LIST_TEMPLATES': 'template_list',
                'GET_TEMPLATE': 'template_get',
                'EXECUTE_TEMPLATE': 'template_execute',
                'LIST_TASKS': 'task_list',
                'GET_TASK': 'task_get',
                'CREATE_TASK': 'task_create',
                'CANCEL_TASK': 'task_cancel'
            }
            
            legacy_action = legacy_request.get('action', '')
            stc_action = action_mapping.get(legacy_action, legacy_action.lower())
            
            # 构建STC请求
            stc_request = {
                'action': stc_action,
                'data': legacy_request.get('data', {})
            }
            
            return stc_request
            
        except Exception as e:
            self.logger.error(f"适配旧系统请求失败: {str(e)}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    def adapt_stc_response(self, stc_response: Dict[str, Any]) -> Dict[str, Any]:
        """适配STC响应为旧系统格式"""
        try:
            # 映射状态
            status_mapping = {
                'success': 'SUCCESS',
                'error': 'ERROR',
                'filtered': 'FILTERED',
                'non_compliant': 'NON_COMPLIANT'
            }
            
            stc_status = stc_response.get('status', 'unknown')
            legacy_status = status_mapping.get(stc_status, stc_status.upper())
            
            # 构建旧系统响应
            legacy_response = {
                'status': legacy_status,
                'data': stc_response.get('data', {}),
                'message': stc_response.get('message', '')
            }
            
            return legacy_response
            
        except Exception as e:
            self.logger.error(f"适配STC响应失败: {str(e)}")
            return {
                'status': 'ERROR',
                'message': str(e)
            }
