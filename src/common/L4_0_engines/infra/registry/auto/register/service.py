# -*- coding: utf-8 -*-
"""
模块自动注册服务 - 在系统启动时自动扫描并注册未注册的模块

核心功能:
1. 系统启动时自动扫描所有Python模块
2. 检测未注册的模块并自动注入配置
3. 支持热更新集成（无需重启即可生效）
4. 提供命令行和API接口触发手动扫描
"""
from common.L3_0_base import BaseModule

import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class AutoRegisterService(BaseModule):
    """
    模块自动注册服务
    
    工作流程:
    1. 系统启动时自动检测是否需要扫描
    2. 扫描所有Python文件，识别未注册模块
    3. 将新模块注入 module_integration.yaml
    4. 更新 init_order 确保正确初始化顺序
    5. 触发配置热更新（如果启用）
    """

    def __init__(self):
        self._scanner = None
        self._hot_reload_available = False
        self._enabled = True
        self._scan_on_startup = True
        self._auto_reload_after_register = True

    def initialize(self, config: Optional[Dict[str, Any]] = None):
        """初始化自动注册服务"""
        cfg = config or {}
        
        # 读取配置
        self._enabled = cfg.get("enabled", True)
        self._scan_on_startup = cfg.get("scan_on_startup", True)
        self._auto_reload_after_register = cfg.get("auto_reload_after_register", True)
        
        if not self._enabled:
            logger.info("[AutoRegister] 自动注册服务已禁用")
            return
        
        # 初始化扫描器
        try:
            from common.L4_0_engines.infra.module_collection.module_registry.auto.scanner import get_module_scanner
            self._scanner = get_module_scanner()
            logger.info("[AutoRegister] 模块扫描器已初始化")
        except Exception as e:
            logger.error(f"[AutoRegister] 初始化扫描器失败: {e}")
            self._enabled = False
            return
        
        # 检查热更新服务是否可用
        try:
            from common.L2_0_tools.module_registry.hot.reloader import module_hot_reloader
            self._hot_reload_available = True
            logger.info("[AutoRegister] 热更新服务可用")
        except Exception as e:
            logger.debug("initialize 执行失败: %s", e)
            self._hot_reload_available = False
            logger.info("[AutoRegister] 热更新服务不可用，注册后需重启")

    def scan_and_register(self, dry_run: bool = False) -> Dict[str, Any]:
        """执行扫描并注册新模块"""
        if not self._enabled or not self._scanner:
            return {"success": False, "error": "服务未启用或未初始化"}
        
        try:
            logger.info("[AutoRegister] 开始扫描未注册模块...")
            report = self._scanner.scan_and_register(dry_run=dry_run)
            
            result = {
                "success": True,
                "total_files": report.total_files,
                "already_registered": report.already_registered,
                "newly_registered": report.newly_registered,
                "skipped": report.skipped,
                "errors": report.errors,
                "report_path": report.report_path,
            }
            
            if report.newly_registered > 0 and not dry_run:
                logger.info(f"[AutoRegister] 成功注册 {report.newly_registered} 个新模块")
                
                # 如果启用了自动热更新，触发配置重载
                if self._auto_reload_after_register and self._hot_reload_available:
                    self._trigger_hot_reload()
            
            return result
        
        except Exception as e:
            logger.error(f"[AutoRegister] 扫描注册失败: {e}")
            return {"success": False, "error": str(e)}

    def _trigger_hot_reload(self):
        """触发配置热更新"""
        try:
            from common.L2_0_tools.module_registry.hot.reloader import module_hot_reloader
            
            # 重新扫描所有模块
            module_hot_reloader.reload_all_modules()
            
            # 触发配置桥接器更新
            try:
                from common.L4_0_engines.infra.hot_reload.hot.reload.integration import HotReloadBridge
                bridge = HotReloadBridge()
                bridge.trigger_reload("module_integration")
            except Exception as e:
                logger.warning("_trigger_hot_reload 执行失败: %s", e)
            
            logger.info("[AutoRegister] 已触发热更新")
            
        except Exception as e:
            logger.warning(f"[AutoRegister] 触发热更新失败: {e}")

    def run_on_startup(self) -> Dict[str, Any]:
        """在系统启动时执行自动注册"""
        if not self._scan_on_startup:
            return {"success": False, "message": "启动时扫描已禁用"}
        
        logger.info("[AutoRegister] 系统启动时执行自动注册...")
        return self.scan_and_register(dry_run=False)

    def get_status(self) -> Dict[str, Any]:
        """获取服务状态"""
        scanner_stats = self._scanner.get_stats() if self._scanner else {}
        
        return {
            "enabled": self._enabled,
            "scan_on_startup": self._scan_on_startup,
            "auto_reload_after_register": self._auto_reload_after_register,
            "hot_reload_available": self._hot_reload_available,
            "scanner": scanner_stats,
        }


# 全局单例
_auto_register_service = AutoRegisterService()


def get_auto_register_service() -> AutoRegisterService:
    """获取自动注册服务实例"""
    return _auto_register_service


def initialize_auto_register_service(config: Optional[Dict[str, Any]] = None):
    """初始化自动注册服务"""
    _auto_register_service.initialize(config)


def scan_and_register_modules(dry_run: bool = False) -> Dict[str, Any]:
    """便捷函数：执行模块扫描注册"""
    return _auto_register_service.scan_and_register(dry_run=dry_run)


def run_auto_register_on_startup() -> Dict[str, Any]:
    """便捷函数：在启动时执行自动注册"""
    return _auto_register_service.run_on_startup()


__all__ = [
    "AutoRegisterService",
    "get_auto_register_service",
    "initialize_auto_register_service",
    "scan_and_register_modules",
    "run_auto_register_on_startup",
]
