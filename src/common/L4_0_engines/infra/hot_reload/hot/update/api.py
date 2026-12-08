# -*- coding: utf-8 -*-
"""
热更新API服务 - 提供HTTP接口触发模块热更新

提供以下API:
1. POST /api/hot-reload/module/{module_name} - 重载指定模块
2. POST /api/hot-reload/all - 重载所有监控模块
3. GET /api/hot-reload/status - 获取热加载状态
4. POST /api/hot-reload/rollback/{module_name} - 回滚指定模块
5. POST /api/hot-reload/monitor/{module_name} - 监控新模块
6. GET /api/hot-reload/history - 获取热更新历史
"""
from common.L3_0_base import BaseModule

from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/hot-reload", tags=["热更新"])


class HotUpdateAPIService(BaseModule):
    """热更新API服务"""
    
    def __init__(self):
        self._module_reloader = None
        self._config_bridge = None
        self._is_initialized = False
    
    def initialize(self):
        """初始化热更新服务"""
        try:
            from common.L2_0_tools.module_registry.hot.reloader import module_hot_reloader
            from common.L4_0_engines.infra.hot_reload.hot.reload.integration import HotReloadBridge

            # [P488 修复] 原 bug：import 写错名 module_registry_hot_reloader（reloader.py 实际导出
            # module_hot_reloader，见 L341）→ ImportError，热更新服务从未成功装配（规则P案例）
            self._module_reloader = module_hot_reloader
            self._config_bridge = HotReloadBridge()
            
            # 启动模块热加载器
            self._module_reloader.start()
            
            # 启动配置热加载桥接器
            self._config_bridge.start(interval=3.0)
            
            self._is_initialized = True
            logger.info("[HotUpdateAPI] 热更新服务已初始化")
        except Exception as e:
            logger.error(f"[HotUpdateAPI] 初始化失败: {e}")
            raise
    
    @property
    def is_initialized(self):
        return self._is_initialized
    
    def get_status(self) -> Dict[str, Any]:
        """获取热更新状态"""
        if not self._is_initialized:
            return {"error": "服务未初始化"}
        
        module_status = self._module_reloader.get_status()
        bridge_status = self._config_bridge.get_status()
        
        return {
            "initialized": True,
            "module_reloader": module_status,
            "config_bridge": bridge_status,
        }
    
    def reload_module(self, module_name: str) -> Dict[str, Any]:
        """重载指定模块"""
        if not self._is_initialized:
            return {"success": False, "error": "服务未初始化"}
        
        try:
            success = self._module_reloader.reload_module_manual(module_name)
            if success:
                logger.info(f"[HotUpdateAPI] 成功重载模块: {module_name}")
                return {"success": True, "module": module_name}
            else:
                return {"success": False, "error": f"重载失败: {module_name}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def reload_all_modules(self) -> Dict[str, Any]:
        """重载所有监控模块"""
        if not self._is_initialized:
            return {"success": False, "error": "服务未初始化"}
        
        try:
            self._module_reloader.reload_all_modules()
            logger.info("[HotUpdateAPI] 已触发所有模块重载")
            return {"success": True, "message": "已触发所有模块重载"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def rollback_module(self, module_name: str) -> Dict[str, Any]:
        """回滚指定模块"""
        if not self._is_initialized:
            return {"success": False, "error": "服务未初始化"}
        
        try:
            success = self._module_reloader.rollback_module(module_name)
            if success:
                logger.info(f"[HotUpdateAPI] 已回滚模块: {module_name}")
                return {"success": True, "module": module_name}
            else:
                return {"success": False, "error": f"回滚失败: {module_name}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def monitor_module(self, module_name: str) -> Dict[str, Any]:
        """开始监控指定模块"""
        if not self._is_initialized:
            return {"success": False, "error": "服务未初始化"}
        
        try:
            success = self._module_reloader.monitor_module(module_name)
            if success:
                logger.info(f"[HotUpdateAPI] 开始监控模块: {module_name}")
                return {"success": True, "module": module_name}
            else:
                return {"success": False, "error": f"监控失败: {module_name}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def connect_config(self, config_name: str, config_path: str, 
                       callback) -> Dict[str, Any]:
        """连接配置文件热加载"""
        if not self._is_initialized:
            return {"success": False, "error": "服务未初始化"}
        
        try:
            success = self._config_bridge.connect_config_file(
                config_name, config_path, callback
            )
            if success:
                logger.info(f"[HotUpdateAPI] 已连接配置: {config_name} -> {config_path}")
                return {"success": True, "config": config_name}
            else:
                return {"success": False, "error": f"连接失败: {config_path}"}
        except Exception as e:
            return {"success": False, "error": str(e)}


# 全局实例
hot_update_api_service = HotUpdateAPIService()


# FastAPI 路由
@router.get("/status")
async def get_hot_reload_status():
    """获取热加载状态"""
    return hot_update_api_service.get_status()


@router.post("/module/{module_name}")
async def reload_module_endpoint(module_name: str):
    """重载指定模块"""
    result = hot_update_api_service.reload_module(module_name)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error"))
    return result


@router.post("/all")
async def reload_all_modules():
    """重载所有监控模块"""
    result = hot_update_api_service.reload_all_modules()
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error"))
    return result


@router.post("/rollback/{module_name}")
async def rollback_module_endpoint(module_name: str):
    """回滚指定模块"""
    result = hot_update_api_service.rollback_module(module_name)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error"))
    return result


@router.post("/monitor/{module_name}")
async def monitor_module_endpoint(module_name: str):
    """开始监控指定模块"""
    result = hot_update_api_service.monitor_module(module_name)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error"))
    return result


@router.get("/history")
async def get_hot_reload_history():
    """获取热更新历史"""
    status = hot_update_api_service.get_status()
    history = status.get("module_reloader", {}).get("reload_history", [])
    return {"history": history}


def initialize_hot_update_api():
    """初始化热更新API服务"""
    hot_update_api_service.initialize()


def get_hot_update_service() -> HotUpdateAPIService:
    """获取热更新服务实例"""
    return hot_update_api_service


__all__ = [
    "HotUpdateAPIService",
    "HotUpdateAPI",
    "hot_update_api_service",
    "router",
    "initialize_hot_update_api",
    "get_hot_update_service"
]

HotUpdateAPI = HotUpdateAPIService
