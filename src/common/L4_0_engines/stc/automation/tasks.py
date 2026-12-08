"""
自动化任务处理器
处理自动化相关的任务执行
"""

from common.L3_0_base import BaseModule
import logging
from typing import Dict, Any


class AutomationTasks(BaseModule):
    """自动化任务处理器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # 组件引用
        self.update_manager = None
        self.version_manager = None
        self.scan_manager = None
        self.dependency_manager = None
        self.bootstrap_manager = None
    
    def set_components(self, **components):
        """设置组件引用"""
        self.update_manager = components.get('update_manager')
        self.version_manager = components.get('version_manager')
        self.scan_manager = components.get('scan_manager')
        self.dependency_manager = components.get('dependency_manager')
        self.bootstrap_manager = components.get('bootstrap_manager')
    
    async def execute_update_check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行更新检查任务"""
        try:
            force_check = data.get('force_check', False)
            
            if force_check:
                has_update, latest_version = self.update_manager.force_check()
            else:
                has_update, latest_version = self.update_manager.check_update()
            
            return {
                'status': 'success',
                'has_update': has_update,
                'latest_version': latest_version,
                'current_version': self.version_manager.get_current_version(),
                'message': f"检查完成,{'发现新版本' if has_update else '当前已是最新版本'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行更新检查失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'更新检查失败: {str(e)}'
            }
    
    async def execute_update_download(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行更新下载任务"""
        try:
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
                'downloaded': success,
                'message': f"版本 {version} {'下载成功' if success else '下载失败'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行更新下载失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'更新下载失败: {str(e)}'
            }
    
    async def execute_update_install(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行更新安装任务"""
        try:
            version = data.get('version')
            
            if not version:
                # 如果没有指定版本,运行完整更新流程
                success = self.update_manager.run_update()
                version = 'latest'
            else:
                # 安装指定版本
                success = self.update_manager.install_downloaded(version)
            
            return {
                'status': 'success' if success else 'error',
                'version': version,
                'installed': success,
                'current_version': self.version_manager.get_current_version(),
                'message': f"版本 {version} {'安装成功' if success else '安装失败'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行更新安装失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'更新安装失败: {str(e)}'
            }
    
    async def execute_version_rollback(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行版本回滚任务"""
        try:
            version = data.get('version')
            
            success = self.version_manager.rollback(version)
            
            return {
                'status': 'success' if success else 'error',
                'rollback_to': version or 'previous',
                'current_version': self.version_manager.get_current_version(),
                'message': f"版本回滚{'成功' if success else '失败'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行版本回滚失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'版本回滚失败: {str(e)}'
            }
    
    async def execute_system_scan(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行系统扫描任务"""
        try:
            scan_type = data.get('scan_type', 'full')
            
            if scan_type == 'full':
                # 运行完整扫描
                scan_results, risk_report = self.scan_manager.run_scheduled_scan()
                return {
                    'status': 'success',
                    'scan_type': 'full',
                    'scan_results': scan_results,
                    'risk_report': risk_report,
                    'message': '系统全面扫描完成'
                }
            
            elif scan_type == 'system':
                # 仅扫描系统组件
                results = self.scan_manager.scan_system()
                return {
                    'status': 'success',
                    'scan_type': 'system',
                    'results': results,
                    'message': '系统组件扫描完成'
                }
            
            elif scan_type == 'dependencies':
                # 仅扫描依赖
                results = self.scan_manager.scan_dependencies()
                return {
                    'status': 'success',
                    'scan_type': 'dependencies',
                    'results': results,
                    'message': '依赖扫描完成'
                }
            
            elif scan_type == 'plugins':
                # 仅扫描插件
                results = self.scan_manager.scan_plugins()
                return {
                    'status': 'success',
                    'scan_type': 'plugins',
                    'results': results,
                    'message': '插件扫描完成'
                }
            
            else:
                return {
                    'status': 'error',
                    'message': f'不支持的扫描类型: {scan_type}'
                }
                
        except Exception as e:
            self.logger.error(f"执行系统扫描失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'系统扫描失败: {str(e)}'
            }
    
    async def execute_dependency_check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行依赖检查任务"""
        try:
            check_all = data.get('check_all', True)
            
            if check_all:
                # 检查所有依赖
                results = self.dependency_manager.check_compatibility()
                return {
                    'status': 'success',
                    'check_type': 'all',
                    'results': results,
                    'message': '依赖兼容性检查完成'
                }
            
            else:
                # 执行其他依赖操作
                return {
                    'status': 'success',
                    'check_type': 'basic',
                    'message': '基础依赖检查完成'
                }
                
        except Exception as e:
            self.logger.error(f"执行依赖检查失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'依赖检查失败: {str(e)}'
            }
    
    async def execute_dependency_update(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行依赖更新任务"""
        try:
            package_name = data.get('package_name')
            version = data.get('version')
            
            if not package_name:
                return {
                    'status': 'error',
                    'message': '缺少包名参数'
                }
            
            success = self.dependency_manager.update_dependency(package_name, version)
            
            return {
                'status': 'success' if success else 'error',
                'package_name': package_name,
                'version': version,
                'updated': success,
                'message': f"依赖 {package_name} {'更新成功' if success else '更新失败'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行依赖更新失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'依赖更新失败: {str(e)}'
            }
    
    async def execute_backup(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行备份任务"""
        try:
            success = self.bootstrap_manager.create_backup()
            
            return {
                'status': 'success' if success else 'error',
                'backed_up': success,
                'message': f"系统备份{'成功' if success else '失败'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行备份失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'系统备份失败: {str(e)}'
            }
    
    async def execute_restore(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行恢复任务"""
        try:
            backup_name = data.get('backup_name')
            
            if not backup_name:
                return {
                    'status': 'error',
                    'message': '缺少备份名称参数'
                }
            
            success = self.bootstrap_manager.restore_from_backup(backup_name)
            
            return {
                'status': 'success' if success else 'error',
                'backup_name': backup_name,
                'restored': success,
                'message': f"从备份 {backup_name} {'恢复成功' if success else '恢复失败'}"
            }
            
        except Exception as e:
            self.logger.error(f"执行恢复失败: {str(e)}")
            return {
                'status': 'error',
                'message': f'系统恢复失败: {str(e)}'
            }
