# -*- coding: utf-8 -*-
"""
Python模块热加载器 - 支持运行时动态重载Python模块

核心能力:
1. 监控指定模块文件变更
2. 使用 importlib.reload() 重新加载模块
3. 自动更新类定义并迁移实例状态
4. 支持函数、类、全局变量的热替换
5. 提供API接口触发手动热更新
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import sys
import importlib
import time
import threading
import hashlib
from pathlib import Path
from typing import Dict, Any, Callable, Optional, Set, Tuple
import logging

logger = logging.getLogger(__name__)


class ModuleHotReloader(ToolBase):
    """
    Python模块热加载器
    
    支持:
    - 自动监控模块文件变更
    - 智能模块重载（保留状态）
    - 类实例热替换（迁移属性）
    - 函数热替换
    - API触发手动重载
    """

    def __init__(self):
        self._monitored_modules: Dict[str, Dict[str, Any]] = {}
        self._instance_mappings: Dict[str, Set[Any]] = {}  # 类名 -> 实例集合
        self._reload_callbacks: Dict[str, list] = {}
        self._is_running = False
        self._stop_event = threading.Event()
        self._monitor_thread = None
        self._check_interval = 3.0  # 检查间隔（秒）
        
        # 记录原始模块状态用于回滚
        self._original_modules: Dict[str, Any] = {}
        self._reload_history: list = []

    def monitor_module(self, module_name: str, 
                       on_reload: Optional[Callable[[str, Any], None]] = None):
        """
        监控指定模块
        
        Args:
            module_name: 模块完整路径（如 'tiandao.L4_1_models.cognitive.unified_perception_loop'）
            on_reload: 重载成功后的回调函数
        """
        try:
            module = importlib.import_module(module_name)
            module_path = getattr(module, '__file__', None)
            
            if module_path is None:
                logger.warning(f"[HotReloader] 无法获取模块路径: {module_name}")
                return False
            
            # 保存原始模块引用用于回滚
            if module_name not in self._original_modules:
                self._original_modules[module_name] = module
            
            # 获取文件哈希
            file_hash = self._get_file_hash(module_path)
            last_modified = self._get_last_modified(module_path)
            
            self._monitored_modules[module_name] = {
                'module': module,
                'path': module_path,
                'last_hash': file_hash,
                'last_modified': last_modified,
                'callbacks': []
            }
            
            if on_reload:
                self._reload_callbacks.setdefault(module_name, []).append(on_reload)
            
            logger.info(f"[HotReloader] 开始监控模块: {module_name} -> {module_path}")
            return True
        
        except ImportError as e:
            logger.error(f"[HotReloader] 导入模块失败: {module_name}, 错误: {e}")
            return False

    def _get_file_hash(self, file_path: str) -> str:
        """计算文件哈希"""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return ''

    def _get_last_modified(self, file_path: str) -> float:
        """获取文件最后修改时间"""
        try:
            return Path(file_path).stat().st_mtime
        except Exception:
            return 0.0

    def start(self):
        """启动监控线程"""
        if self._is_running:
            logger.info("[HotReloader] 热加载器已在运行")
            return
        
        self._is_running = True
        self._stop_event.clear()
        
        def _monitor_loop():
            while not self._stop_event.is_set():
                self._check_all_modules()
                time.sleep(self._check_interval)
        
        self._monitor_thread = threading.Thread(target=_monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("[HotReloader] 模块热加载器已启动")

    def stop(self):
        """停止监控线程"""
        if not self._is_running:
            return
        
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=1.0)
        self._is_running = False
        logger.info("[HotReloader] 模块热加载器已停止")

    def _check_all_modules(self):
        """检查所有监控的模块是否有变更"""
        for module_name, info in self._monitored_modules.items():
            current_hash = self._get_file_hash(info['path'])
            current_mtime = self._get_last_modified(info['path'])
            
            if current_hash != info['last_hash'] or current_mtime != info['last_modified']:
                logger.info(f"[HotReloader] 检测到模块变更: {module_name}")
                self._reload_module(module_name)
                info['last_hash'] = current_hash
                info['last_modified'] = current_mtime

    def _reload_module(self, module_name: str):
        """重载指定模块"""
        try:
            # 获取旧模块
            old_module = self._monitored_modules[module_name]['module']
            
            # 重新加载模块
            module_spec = importlib.util.find_spec(module_name)
            if module_spec is None:
                logger.error(f"[HotReloader] 找不到模块: {module_name}")
                return
            
            # 强制重新加载
            new_module = importlib.reload(old_module)
            
            # 更新监控信息
            self._monitored_modules[module_name]['module'] = new_module
            
            # 更新系统模块缓存
            sys.modules[module_name] = new_module
            
            # 更新类实例
            self._update_class_instances(old_module, new_module)
            
            # 触发回调
            self._invoke_callbacks(module_name, new_module)
            
            # 记录历史
            self._reload_history.append({
                'module': module_name,
                'timestamp': time.time(),
                'status': 'success'
            })
            
            logger.info(f"[HotReloader] 成功重载模块: {module_name}")
            
        except Exception as e:
            logger.error(f"[HotReloader] 重载模块失败: {module_name}, 错误: {e}")
            
            # 记录失败历史
            self._reload_history.append({
                'module': module_name,
                'timestamp': time.time(),
                'status': 'failed',
                'error': str(e)
            })

    def _update_class_instances(self, old_module, new_module):
        """更新类实例（将旧实例的属性迁移到新类）"""
        for name in dir(new_module):
            old_attr = getattr(old_module, name, None)
            new_attr = getattr(new_module, name, None)
            
            # 只处理类定义
            if not isinstance(new_attr, type):
                continue
            
            # 跳过内置类型
            if name.startswith('_'):
                continue
            
            # 如果是同一个类（没有变化），跳过
            if old_attr is new_attr:
                continue
            
            # 更新所有已注册的实例
            instances = self._instance_mappings.get(name, set())
            for instance in list(instances):
                try:
                    # 创建新类的实例并迁移属性
                    new_instance = new_attr.__new__(new_attr)
                    
                    # 迁移所有属性（排除特殊属性）
                    for attr_name in dir(instance):
                        if not attr_name.startswith('_'):
                            try:
                                value = getattr(instance, attr_name)
                                setattr(new_instance, attr_name, value)
                            except Exception as e:
                                logger.warning("_update_class_instances 操作失败: %s", e)
                    
                    # 调用新类的 __init__（如果有参数）
                    try:
                        new_attr.__init__(new_instance)
                    except TypeError as e:
                        logger.debug("_update_class_instances 操作失败: %s", e)  # __init__ 需要参数，跳过
                    
                    # 替换实例
                    instances.discard(instance)
                    instances.add(new_instance)
                    
                    logger.debug(f"[HotReloader] 更新实例: {name}")
                    
                except Exception as e:
                    logger.error(f"[HotReloader] 更新实例失败: {name}, 错误: {e}")

    def _invoke_callbacks(self, module_name: str, new_module):
        """触发重载回调"""
        callbacks = self._reload_callbacks.get(module_name, [])
        for callback in callbacks:
            try:
                callback(module_name, new_module)
            except Exception as e:
                logger.error(f"[HotReloader] 回调执行失败: {callback.__name__}, 错误: {e}")

    def register_instance(self, class_name: str, instance: Any):
        """注册实例用于热更新"""
        self._instance_mappings.setdefault(class_name, set()).add(instance)

    def unregister_instance(self, class_name: str, instance: Any):
        """取消注册实例"""
        instances = self._instance_mappings.get(class_name)
        if instances and instance in instances:
            instances.remove(instance)

    def reload_module_manual(self, module_name: str) -> bool:
        """
        手动触发模块重载
        
        Args:
            module_name: 模块完整路径
        
        Returns:
            是否重载成功
        """
        if module_name not in self._monitored_modules:
            logger.warning(f"[HotReloader] 模块未被监控: {module_name}")
            return False
        
        try:
            self._reload_module(module_name)
            return True
        except Exception as e:
            logger.error(f"[HotReloader] 手动重载失败: {module_name}, 错误: {e}")
            return False

    def reload_all_modules(self):
        """重载所有监控的模块"""
        logger.info("[HotReloader] 开始重载所有模块")
        for module_name in list(self._monitored_modules.keys()):
            self.reload_module_manual(module_name)

    def rollback_module(self, module_name: str) -> bool:
        """
        回滚模块到原始状态
        
        Args:
            module_name: 模块完整路径
        
        Returns:
            是否回滚成功
        """
        if module_name not in self._original_modules:
            logger.warning(f"[HotReloader] 没有原始模块备份: {module_name}")
            return False
        
        try:
            original_module = self._original_modules[module_name]
            sys.modules[module_name] = original_module
            self._monitored_modules[module_name]['module'] = original_module
            
            # 恢复文件哈希和修改时间
            module_path = getattr(original_module, '__file__', None)
            if module_path:
                self._monitored_modules[module_name]['last_hash'] = self._get_file_hash(module_path)
                self._monitored_modules[module_name]['last_modified'] = self._get_last_modified(module_path)
            
            logger.info(f"[HotReloader] 已回滚模块: {module_name}")
            return True
        
        except Exception as e:
            logger.error(f"[HotReloader] 回滚失败: {module_name}, 错误: {e}")
            return False

    def get_status(self) -> Dict[str, Any]:
        """获取热加载器状态"""
        return {
            'is_running': self._is_running,
            'monitored_modules': list(self._monitored_modules.keys()),
            'check_interval': self._check_interval,
            'reload_history': self._reload_history[-10:],  # 最近10次记录
            'instance_count': sum(len(instances) for instances in self._instance_mappings.values())
        }

    def set_check_interval(self, interval: float):
        """设置检查间隔（秒）"""
        self._check_interval = max(0.5, min(interval, 30.0))
        logger.info(f"[HotReloader] 检查间隔已设置为 {self._check_interval} 秒")


# 全局单例
module_hot_reloader = ModuleHotReloader()


def hot_reload_decorator(module_name: str):
    """
    装饰器：标记类需要支持热更新
    
    Usage:
        @hot_reload_decorator('my_module')
        class MyClass:
            pass
    """
    def decorator(cls):
        def __new__(cls, *args, **kwargs):
            instance = super(cls, cls).__new__(cls)
            module_hot_reloader.register_instance(cls.__name__, instance)
            return instance
        cls.__new__ = __new__
        return cls
    return decorator


def reload_module(module_name: str) -> bool:
    """便捷函数：手动重载指定模块"""
    return module_hot_reloader.reload_module_manual(module_name)


def start_hot_reloader():
    """便捷函数：启动热加载器"""
    module_hot_reloader.start()


def stop_hot_reloader():
    """便捷函数：停止热加载器"""
    module_hot_reloader.stop()


__all__ = [
    'ModuleHotReloader',
    'module_hot_reloader',
    'hot_reload_decorator',
    'reload_module',
    'start_hot_reloader',
    'stop_hot_reloader'
]
