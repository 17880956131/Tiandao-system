#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tiandao 认知意识矩阵系统 - 服务管理器
负责管理和协调客户端与联动服务系统的启动联动机制
"""

from common.L3_0_base import BaseModule
import subprocess
import threading
import time
import json
import logging
from typing import Dict, List, Optional
from pathlib import Path
import os
_logger = logging.getLogger(__name__)

class ServiceManagerServices(BaseModule):
    """
    服务管理器类
    负责管理服务的生命周期、状态监控和启动联动
    """
    
    def __init__(self):
        self.logger = logging.getLogger('ServiceManager')
        self.logger.setLevel(logging.INFO)
        
        # 服务配置
        self.services = {}
        self.service_processes = {}
        self.service_status = {}
        
        # 锁和事件
        self.lock = threading.RLock()
        self.startup_event = threading.Event()
        self.shutdown_event = threading.Event()
        
        # 监控线程
        self.monitor_thread = None
        
        # 初始化服务配置
        self._initialize_services()
    
    def _initialize_services(self):
        """初始化服务配置"""
        project_root = Path(__file__).parent.parent.parent
        
        self.services = {
            'api_server': {
                'name': 'API服务器',
                'description': 'WebSocket和HTTP API服务',
                'command': [str(project_root / 'start.py')],
                'cwd': str(project_root),
                'port': 8765,
                'health_check_url': 'http://localhost:8080/api/status',
                'startup_delay': 5,
                'dependencies': [],
                'required': True
            },
            'web_client': {
                'name': 'Web客户端',
                'description': 'Web界面客户端',
                'command': ['npm', 'run', 'dev'],
                'cwd': str(project_root / 'client' / 'web'),
                'port': 5173,
                'health_check_url': 'http://localhost:5173',
                'startup_delay': 3,
                'dependencies': ['api_server'],
                'required': False
            },
            'desktop_client': {
                'name': '桌面客户端',
                'description': 'Electron桌面应用',
                'command': ['npm', 'start'],
                'cwd': str(project_root / 'client' / 'desktop'),
                'port': None,
                'health_check_url': None,
                'startup_delay': 8,
                'dependencies': ['api_server'],
                'required': False
            }
        }
        
        # 初始化服务状态
        for service_name in self.services:
            self.service_status[service_name] = {
                'status': 'stopped',
                'pid': None,
                'start_time': None,
                'error': None,
                'restart_count': 0
            }
    
    def start_service(self, service_name: str) -> bool:
        """
        启动单个服务
        """
        with self.lock:
            if service_name not in self.services:
                self.logger.error(f'服务不存在: {service_name}')
                return False
            
            # 检查依赖服务
            dependencies = self.services[service_name]['dependencies']
            for dep_name in dependencies:
                if dep_name not in self.service_status or self.service_status[dep_name]['status'] != 'running':
                    self.logger.warning(f'服务 {service_name} 的依赖 {dep_name} 未运行,正在启动...')
                    if not self.start_service(dep_name):
                        self.logger.error(f'无法启动依赖服务 {dep_name},取消启动 {service_name}')
                        return False
            
            # 检查服务状态
            if self.service_status[service_name]['status'] == 'running':
                self.logger.warning(f'服务 {service_name} 已经在运行')
                return True
            
            try:
                self.logger.info(f'正在启动服务: {service_name}')
                service_config = self.services[service_name]
                
                # 启动服务进程
                process = subprocess.Popen(
                    service_config['command'],
                    cwd=service_config['cwd'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    shell=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                
                # 更新服务状态
                self.service_processes[service_name] = process
                self.service_status[service_name] = {
                    'status': 'starting',
                    'pid': process.pid,
                    'start_time': time.time(),
                    'error': None,
                    'restart_count': self.service_status[service_name]['restart_count']
                }
                
                # 等待启动延迟
                time.sleep(service_config['startup_delay'])
                
                # 检查服务是否成功启动
                if self._check_service_health(service_name):
                    self.service_status[service_name]['status'] = 'running'
                    self.logger.info(f'服务 {service_name} 启动成功')
                    return True
                else:
                    self._handle_service_failure(service_name, '健康检查失败')
                    return False
                    
            except Exception as e:
                self._handle_service_failure(service_name, str(e))
                return False
    
    def stop_service(self, service_name: str) -> bool:
        """
        停止单个服务
        """
        with self.lock:
            if service_name not in self.service_processes:
                self.logger.warning(f'服务 {service_name} 未运行')
                return True
            
            try:
                self.logger.info(f'正在停止服务: {service_name}')
                process = self.service_processes[service_name]
                
                # 尝试优雅停止
                process.terminate()
                
                # 等待进程结束
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired as e:
                    _logger.warning("stop_service 执行失败: %s", e)
                    self.logger.warning(f'服务 {service_name} 停止超时,强制终止')
                    process.kill()
                    process.wait()
                
                # 更新状态
                del self.service_processes[service_name]
                self.service_status[service_name] = {
                    'status': 'stopped',
                    'pid': None,
                    'start_time': None,
                    'error': None,
                    'restart_count': self.service_status[service_name]['restart_count']
                }
                
                self.logger.info(f'服务 {service_name} 已停止')
                return True
                
            except Exception as e:
                self.logger.error(f'停止服务 {service_name} 时出错: {e}')
                return False
    
    def start_all_services(self, required_only: bool = False) -> Dict[str, bool]:
        """
        启动所有服务
        """
        results = {}
        
        # 按依赖顺序启动服务
        startup_order = self._get_startup_order()
        
        for service_name in startup_order:
            service_config = self.services[service_name]
            
            if required_only and not service_config['required']:
                continue
            
            results[service_name] = self.start_service(service_name)
        
        return results
    
    def stop_all_services(self):
        """
        停止所有服务(逆序停止,确保依赖服务先停止)
        """
        shutdown_order = list(reversed(self._get_startup_order()))
        
        for service_name in shutdown_order:
            self.stop_service(service_name)
    
    def get_service_status(self, service_name: str) -> Optional[Dict]:
        """
        获取服务状态
        """
        return self.service_status.get(service_name)
    
    def get_all_services_status(self) -> Dict[str, Dict]:
        """
        获取所有服务状态
        """
        return self.service_status.copy()
    
    def start_monitoring(self):
        """
        启动服务监控
        """
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.logger.warning('监控线程已经在运行')
            return
        
        self.shutdown_event.clear()
        self.monitor_thread = threading.Thread(target=self._monitor_services, daemon=True)
        self.monitor_thread.start()
        self.logger.info('服务监控已启动')
    
    def stop_monitoring(self):
        """
        停止服务监控
        """
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.shutdown_event.set()
            self.monitor_thread.join(timeout=5)
            self.logger.info('服务监控已停止')
    
    def _monitor_services(self):
        """
        监控服务状态的线程函数
        """
        while not self.shutdown_event.is_set():
            try:
                for service_name, process in list(self.service_processes.items()):
                    # 检查进程是否仍在运行
                    returncode = process.poll()
                    if returncode is not None:
                        # 进程已退出
                        self._handle_service_failure(service_name, f'进程异常退出,返回码: {returncode}')
                    
                    # 健康检查
                    elif not self._check_service_health(service_name):
                        self._handle_service_failure(service_name, '健康检查失败')
                
                # 记录监控统计信息
                self._log_monitoring_stats()
                
            except Exception as e:
                self.logger.error(f'监控服务时出错: {e}')
            
            # 等待下一次检查
            time.sleep(30)
    
    def _log_monitoring_stats(self):
        """
        记录监控统计信息
        """
        stats = {
            'timestamp': time.time(),
            'total_services': len(self.services),
            'running_services': sum(1 for s in self.service_status.values() if s['status'] == 'running'),
            'failed_services': sum(1 for s in self.service_status.values() if s['status'] == 'failed'),
            'total_restart_count': sum(s['restart_count'] for s in self.service_status.values())
        }
        
        self.logger.info(f'Monitoring stats: {json.dumps(stats)}')
    
    def get_performance_metrics(self) -> Dict:
        """
        获取性能指标
        """
        import psutil
        
        metrics = {
            'cpu_percent': None if os.name == "nt" else psutil.cpu_percent(interval=1),
            'memory_percent': None if os.name == "nt" else psutil.virtual_memory().percent,
            'disk_usage': psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:\\').percent,
            'service_metrics': {}
        }
        
        # 获取每个服务的资源使用情况
        for service_name, process in self.service_processes.items():
            try:
                if process.poll() is None:  # 进程仍在运行
                    if os.name == "nt":
                        # [P515 修复] Windows ctypes 按 pid 查 RSS（去 psutil
                        # Process(pid) 枚举，Job Object 下可触发静默退出）
                        from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                        _rss = _w32.process_rss_by_pid(process.pid)
                        metrics['service_metrics'][service_name] = {
                            'cpu_percent': None,
                            'memory_mb': (_rss / (1024 * 1024)) if _rss else 0.0,
                            'open_files': None,
                            'connections': None
                        }
                    else:
                        import psutil
                        proc = psutil.Process(process.pid)
                        metrics['service_metrics'][service_name] = {
                            'cpu_percent': proc.cpu_percent(interval=0.1),
                            'memory_mb': proc.memory_info().rss / (1024 * 1024),
                            'open_files': len(proc.open_files()) if hasattr(proc, 'open_files') else 0,
                            'connections': len(proc.connections()) if hasattr(proc, 'connections') else 0
                        }
            except Exception as e:
                self.logger.error(f'获取服务 {service_name} 性能指标失败: {e}')
        
        return metrics
    
    def get_system_health_report(self) -> Dict:
        """
        获取系统健康报告
        """
        health_status = 'healthy'
        issues = []
        
        # 检查服务状态
        for service_name, status in self.service_status.items():
            if status['status'] == 'failed':
                health_status = 'unhealthy'
                issues.append({
                    'type': 'service_failure',
                    'service_name': service_name,
                    'error': status['error'],
                    'restart_count': status['restart_count']
                })
        
        # 检查性能指标
        metrics = self.get_performance_metrics()
        if metrics['cpu_percent'] > 90:
            health_status = 'warning'
            issues.append({
                'type': 'high_cpu_usage',
                'value': metrics['cpu_percent']
            })
        if metrics['memory_percent'] > 90:
            health_status = 'warning'
            issues.append({
                'type': 'high_memory_usage',
                'value': metrics['memory_percent']
            })
        
        return {
            'health_status': health_status,
            'timestamp': time.time(),
            'services': self.service_status,
            'metrics': metrics,
            'issues': issues
        }
    
    def _check_service_health(self, service_name: str) -> bool:
        """
        检查服务健康状态
        """
        service_config = self.services[service_name]
        health_check_url = service_config.get('health_check_url')
        
        if not health_check_url:
            # 没有健康检查URL,假设服务正常
            return True
        
        try:
            import urllib.request
            import urllib.error
            
            req = urllib.request.Request(health_check_url, timeout=5)
            with urllib.request.urlopen(req) as response:
                return response.status == 200
                
        except Exception as e:
            self.logger.warning(f'服务 {service_name} 健康检查失败: {e}')
            return False
    
    def _handle_service_failure(self, service_name: str, error_message: str):
        """
        处理服务失败
        """
        self.logger.error(f'服务 {service_name} 失败: {error_message}')
        
        # 更新状态
        with self.lock:
            if service_name in self.service_status:
                status = self.service_status[service_name]
                status['status'] = 'failed'
                status['error'] = error_message
                status['restart_count'] += 1
                
                # 清理进程
                if service_name in self.service_processes:
                    try:
                        process = self.service_processes[service_name]
                        if process.poll() is None:
                            process.kill()
                        del self.service_processes[service_name]
                    except Exception as e:
                        self.logger.error(f'清理进程时出错: {e}')
            
            # 记录故障日志
            self._log_service_failure(service_name, error_message)
            
            # 尝试重启(最多重启3次)
            if self.service_status[service_name]['restart_count']<= 3:
                self.logger.info(f'尝试重启服务 {service_name} (第{self.service_status[service_name]["restart_count"]}次)')
                # 使用延迟重启,避免立即重启导致的问题
                threading.Thread(
                    target=lambda: self._delayed_service_start(service_name, 5),
                    daemon=True
                ).start()
            else:
                self.logger.error(f'服务 {service_name} 重启失败次数过多,停止尝试')
                # 触发告警
                self._trigger_alert(service_name, f'服务 {service_name} 连续失败超过3次')
    
    def _delayed_service_start(self, service_name: str, delay: int):
        """
        延迟启动服务
        """
        time.sleep(delay)
        try:
            self.start_service(service_name)
        except Exception as e:
            self.logger.error(f'延迟启动服务 {service_name} 失败: {e}')
    
    def _log_service_failure(self, service_name: str, error_message: str):
        """
        记录服务故障日志
        """
        log_entry = {
            'timestamp': time.time(),
            'service_name': service_name,
            'error_message': error_message,
            'restart_count': self.service_status[service_name]['restart_count'],
            'status': self.service_status[service_name]['status']
        }
        
        # 这里可以将日志写入文件或数据库
        self.logger.error(f'Service failure log: {json.dumps(log_entry)}')
    
    def _trigger_alert(self, service_name: str, message: str):
        """
        触发告警
        """
        self.logger.warning(f'ALERT: {message}')
        # 这里可以集成告警系统,如邮件、短信等
    
    def _get_startup_order(self) -> List[str]:
        """
        获取服务启动顺序(基于依赖关系)
        """
        # 拓扑排序
        visited = set()
        temp_visited = set()
        result = []
        
        def visit(service_name):
            if service_name in temp_visited:
                raise ValueError(f'检测到循环依赖: {service_name}')
            if service_name in visited:
                return
            
            temp_visited.add(service_name)
            
            # 先访问依赖
            for dep_name in self.services[service_name]['dependencies']:
                visit(dep_name)
            
            temp_visited.remove(service_name)
            visited.add(service_name)
            result.append(service_name)
        
        # 访问所有服务
        for service_name in self.services:
            if service_name not in visited:
                visit(service_name)
        
        return result
    
    def get_service_config(self, service_name: str) -> Optional[Dict]:
        """
        获取服务配置
        """
        return self.services.get(service_name)
    
    def update_service_config(self, service_name: str, config: Dict):
        """
        更新服务配置
        """
        if service_name in self.services:
            self.services[service_name].update(config)
            self.logger.info(f'服务 {service_name} 配置已更新')
        else:
            self.logger.error(f'服务 {service_name} 不存在')
    
    def shutdown(self):
        """
        关闭服务管理器
        """
        self.stop_monitoring()
        self.stop_all_services()
        self.logger.info('服务管理器已关闭')


class ClientServiceCoordinator(BaseModule):
    """
    客户端服务协调器
    负责客户端与服务系统的启动联动
    """
    
    def __init__(self):
        self.service_manager = ServiceManagerServices()
        self.logger = logging.getLogger('ClientServiceCoordinator')
        self.logger.setLevel(logging.INFO)
    
    def start_client_with_services(self, client_type: str = 'web') -> Dict:
        """
        启动客户端及其依赖服务
        """
        self.logger.info(f'开始启动 {client_type} 客户端及其依赖服务')
        
        # 启动API服务器(必须)
        api_result = self.service_manager.start_service('api_server')
        
        if not api_result:
            return {
                'success': False,
                'message': 'API服务器启动失败',
                'services': self.service_manager.get_all_services_status()
            }
        
        # 启动客户端
        client_service_name = f'{client_type}_client'
        client_result = self.service_manager.start_service(client_service_name)
        
        # 启动监控
        self.service_manager.start_monitoring()
        
        return {
            'success': client_result,
            'message': f'{client_type}客户端启动{"成功" if client_result else "失败"}',
            'services': self.service_manager.get_all_services_status()
        }
    
    def stop_client_with_services(self, client_type: str = 'web') -> Dict:
        """
        停止客户端及其相关服务
        """
        self.logger.info(f'开始停止 {client_type} 客户端及其相关服务')
        
        # 停止客户端
        client_service_name = f'{client_type}_client'
        client_result = self.service_manager.stop_service(client_service_name)
        
        # 停止监控
        self.service_manager.stop_monitoring()
        
        return {
            'success': client_result,
            'message': f'{client_type}客户端停止{"成功" if client_result else "失败"}',
            'services': self.service_manager.get_all_services_status()
        }
    
    def get_system_status(self) -> Dict:
        """
        获取系统状态
        """
        return {
            'services': self.service_manager.get_all_services_status(),
            'service_configs': self.service_manager.services,
            'timestamp': time.time()
        }
    
    def shutdown(self):
        """
        关闭协调器
        """
        self.service_manager.shutdown()
        self.logger.info('客户端服务协调器已关闭')


# 全局服务管理器实例
_service_manager_instance = None
_coordinator_instance = None

def get_service_manager() -> ServiceManagerServices:
    """
    获取服务管理器实例(单例模式)
    """
    global _service_manager_instance
    if _service_manager_instance is None:
        _service_manager_instance = ServiceManagerServices()
    return _service_manager_instance

def get_client_coordinator() -> ClientServiceCoordinator:
    """
    获取客户端协调器实例(单例模式)
    """
    global _coordinator_instance
    if _coordinator_instance is None:
        _coordinator_instance = ClientServiceCoordinator()
    return _coordinator_instance


if __name__ == '__main__':
    # 测试服务管理器
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    coordinator = ClientServiceCoordinator()
    
    try:
        # 启动Web客户端及其服务
        result = coordinator.start_client_with_services('web')
        print(f'启动结果: {result}')
        
        # 等待用户输入
        input('按 Enter 键停止服务...')
        
    finally:
        # 停止所有服务
        coordinator.shutdown()
