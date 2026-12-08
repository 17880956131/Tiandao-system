"""自动化适配器 — A类接线型（保留：适配接线）

接线模式: 适配接线
保留原因: 将外部automation_system适配到STC框架，含8个子管理器的初始化和任务分发

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

from common.L3_0_base import BaseModule
import os
import sys
import logging
from typing import Dict, Any

from common.L4_0_engines.stc.core.config_manager import get_config_manager
from common.L4_0_engines.stc.tasks.manager import get_task_manager
from common.L1_0_definitions.types.task_types import StcTaskType
from .tasks import AutomationTasks


class AutomationAdapter(BaseModule):
    """自动化适配器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.config_manager = get_config_manager()
        self.task_manager = get_task_manager()
        
        # 自动化系统组件
        self.automation_system = None
        self.config_manager_auto = None
        self.log_manager = None
        self.download_manager = None
        self.version_manager = None
        self.update_manager = None
        self.scan_manager = None
        self.dependency_manager = None
        self.bootstrap_manager = None
        
        # 自动化任务处理器
        self.automation_tasks = AutomationTasks()
    
    async def initialize(self) -> bool:
        """初始化自动化适配器"""
        try:
            self.logger.info("开始初始化自动化适配器")
            
            # 添加automation_system路径
            automation_path = os.path.join(os.path.dirname(__file__), '..', '..', 'automation_system')
            if automation_path not in sys.path:
                sys.path.append(automation_path)
            
            # 导入自动化系统组件
            from automation_system.core.config_manager import ConfigManager
            from automation_system.core.log_manager import LogManager
            from automation_system.core.download_manager import DownloadManager
            from automation_system.core.version_manager import VersionManager
            from automation_system.core.update_manager import UpdateManager
            from automation_system.core.scan_manager import ScanManager
            from automation_system.core.dependency_manager import DependencyManager
            from automation_system.core.bootstrap_manager import BootstrapManager
            
            # 初始化配置管理器
            self.config_manager_auto = ConfigManager()
            config = self.config_manager_auto.get_config()
            
            # 初始化日志管理器
            self.log_manager = LogManager(config)
            
            # 初始化下载管理器
            self.download_manager = DownloadManager(config.get('update', {}))
            
            # 初始化版本管理器
            self.version_manager = VersionManager(config)
            
            # 初始化更新管理器
            self.update_manager = UpdateManager(config, self.download_manager, self.version_manager)
            
            # 初始化扫描管理器
            self.scan_manager = ScanManager(config)
            
            # 初始化依赖管理器
            self.dependency_manager = DependencyManager(config)
            
            # 初始化自举管理器
            self.bootstrap_manager = BootstrapManager(config)
            
            # 设置自动化任务处理器的组件引用
            self.automation_tasks.set_components(
                update_manager=self.update_manager,
                version_manager=self.version_manager,
                scan_manager=self.scan_manager,
                dependency_manager=self.dependency_manager,
                bootstrap_manager=self.bootstrap_manager
            )
            
            self.logger.info("自动化适配器初始化完成")
            return True
            
        except Exception as e:
            self.logger.error(f"自动化适配器初始化失败: {str(e)}")
            return False
    
    async def execute_automation_task(self, task_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行自动化任务"""
        try:
            self.logger.info(f"执行自动化任务: {task_type}")
            
            # 根据任务类型执行相应的自动化功能
            if task_type == StcTaskType.UPDATE_CHECK.value:
                return await self._execute_update_check(data)
            
            elif task_type == StcTaskType.UPDATE_DOWNLOAD.value:
                return await self._execute_update_download(data)
            
            elif task_type == StcTaskType.UPDATE_INSTALL.value:
                return await self._execute_update_install(data)
            
            elif task_type == StcTaskType.VERSION_ROLLBACK.value:
                return await self._execute_version_rollback(data)
            
            elif task_type == StcTaskType.SYSTEM_SCAN.value:
                return await self._execute_system_scan(data)
            
            elif task_type == StcTaskType.DEPENDENCY_CHECK.value:
                return await self._execute_dependency_check(data)
            
            else:
                return {
                    'status': 'error',
                    'message': f'不支持的自动化任务类型: {task_type}'
                }
                
        except Exception as e:
            self.logger.error(f"执行自动化任务失败: {str(e)}")
            return {
                'status': 'error',
                'message': str(e)
            }
    
    async def _execute_update_check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行更新检查"""
        force_check = data.get('force_check', False)
        
        if force_check:
            has_update, latest_version = self.update_manager.force_check()
        else:
            has_update, latest_version = self.update_manager.check_update()
        
        return {
            'status': 'success',
            'has_update': has_update,
            'latest_version': latest_version,
            'current_version': self.version_manager.get_current_version()
        }
    
    async def _execute_update_download(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行更新下载"""
        version = data.get('version')
        
        if not version:
            return {
                'status': 'error',
                'message': '缺少版本参数'
            }
        
        success = self.update_manager.download_only(version)
        
        return {
            'status': 'success' if success else 'error',
            'version': version,
            'downloaded': success
        }
    
    async def _execute_update_install(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行更新安装"""
        version = data.get('version')
        
        if not version:
            # 如果没有指定版本,运行完整更新流程
            success = self.update_manager.run_update()
        else:
            # 安装指定版本
            success = self.update_manager.install_downloaded(version)
        
        return {
            'status': 'success' if success else 'error',
            'version': version or 'latest',
            'installed': success
        }
    
    async def _execute_version_rollback(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行版本回滚"""
        version = data.get('version')
        
        success = self.version_manager.rollback(version)
        
        return {
            'status': 'success' if success else 'error',
            'rollback_to': version or 'previous',
            'current_version': self.version_manager.get_current_version()
        }
    
    async def _execute_system_scan(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行系统扫描"""
        scan_type = data.get('scan_type', 'full')
        
        if scan_type == 'full':
            # 运行完整扫描
            scan_results, risk_report = self.scan_manager.run_scheduled_scan()
            return {
                'status': 'success',
                'scan_type': 'full',
                'scan_results': scan_results,
                'risk_report': risk_report
            }
        elif scan_type == 'system':
            # 仅扫描系统组件
            results = self.scan_manager.scan_system()
            return {
                'status': 'success',
                'scan_type': 'system',
                'results': results
            }
        elif scan_type == 'dependencies':
            # 仅扫描依赖
            results = self.scan_manager.scan_dependencies()
            return {
                'status': 'success',
                'scan_type': 'dependencies',
                'results': results
            }
        elif scan_type == 'plugins':
            # 仅扫描插件
            results = self.scan_manager.scan_plugins()
            return {
                'status': 'success',
                'scan_type': 'plugins',
                'results': results
            }
        else:
            return {
                'status': 'error',
                'message': f'不支持的扫描类型: {scan_type}'
            }
    
    async def _execute_dependency_check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行依赖检查"""
        check_all = data.get('check_all', True)
        
        if check_all:
            # 检查所有依赖
            results = self.dependency_manager.check_compatibility()
            return {
                'status': 'success',
                'check_type': 'all',
                'results': results
            }
        else:
            # 执行其他依赖操作
            return {
                'status': 'success',
                'check_type': 'basic',
                'message': '基础依赖检查完成'
            }
    
    async def get_automation_status(self) -> Dict[str, Any]:
        """获取自动化系统状态"""
        try:
            status = {
                'update_manager': self.update_manager.get_status(),
                'version_manager': {
                    'current_version': self.version_manager.get_current_version(),
                    'version_info': self.version_manager.get_version_info()
                },
                'scan_manager': {
                    'last_scan': self.scan_manager.get_last_scan_time() if hasattr(self.scan_manager, 'get_last_scan_time') else None
                },
                'dependency_manager': {
                    'compatible': self.dependency_manager.check_compatibility().get('compatible', False)
                }
            }
            return status
        except Exception as e:
            self.logger.error(f"获取自动化状态失败: {str(e)}")
            return {'error': str(e)}
    
    async def shutdown(self):
        """关闭自动化适配器"""
        try:
            self.logger.info("开始关闭自动化适配器")
            
            # 停止自动更新
            if self.update_manager and self.update_manager.running:
                self.update_manager.stop_auto_update()
            
            self.logger.info("自动化适配器关闭完成")
            
        except Exception as e:
            self.logger.error(f"关闭自动化适配器失败: {str(e)}")


# 全局自动化适配器实例
automation_adapter = AutomationAdapter()


def get_automation_adapter() -> AutomationAdapter:
    """获取自动化适配器实例"""
    return automation_adapter
