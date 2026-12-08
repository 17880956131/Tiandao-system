# -*- coding: utf-8 -*-
"""通用模型引擎路由器 (P499)

引擎层唯一入口：所有引擎机制都通过这个路由器访问。

设计原则：
  - 配置驱动：引擎路由配置在 engine_router.yaml，加新引擎只改 yaml 不改 Python
  - 单向依赖：router → L3_0_base / L4_0_engines / whole_brain，不反向
  - 懒加载：第一次访问时才初始化，不拖慢启动
  - 健康报告：随时可以查所有引擎的状态

引擎能力域：
  1. 推理引擎（llama_cpp / full_brain / openvino）
  2. 状态管理（BrainStateManager / HilbertStateManager）
  3. 组件注册表（CognitiveComponentRegistry）
  4. 动态装配（DynamicBrainAssembler）
  5. 训练循环（WholeBrainTrainingEngine）
  6. 权重生命周期（checkpoint load/save / quantize）
  7. 硬件协调（scan_hardware / recommend_device）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from common.L4_0_engines.model_engine_base import ModelEngineBase

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
logger = logging.getLogger("engine_router")

_engine_instance = None


class ModelEngineRouter:
    """通用引擎路由器 — 引擎层唯一入口"""

    def __init__(self):
        self._inference_engines: Dict[str, ModelEngineBase] = {}
        self._active_inference: Optional[str] = None
        self._state: Dict[str, Any] = {}
        self._config: Dict[str, Any] = {}
        self._initialized = False

    # ── 初始化（从配置加载）──

    def initialize(self) -> bool:
        """从配置文件初始化所有引擎"""
        if self._initialized:
            return True

        # 加载配置
        self._config = self._load_config()
        logger.info("引擎路由配置已加载")

        # 硬件检测
        self._hardware_info = None
        if self._config.get("hardware", {}).get("scan_on_startup", True):
            self._hardware_info = self._scan_hardware()

        # 注册推理引擎
        self._register_inference_engines()

        # 设置默认激活引擎
        self._set_default_active()

        self._initialized = True
        logger.info("✅ 引擎路由初始化完成")
        return True

    def _load_config(self) -> Dict[str, Any]:
        """从 engine_router.yaml 加载配置"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            # 配置路由自动扫描的长名（configs/model/module_registry/engine_router.yaml）
            cfg = load_yaml_config("model_module_registry_engine_router")
            if cfg:
                logger.info("引擎路由配置已加载")
                return cfg
        except Exception as e:
            logger.warning("配置路由加载失败: %s，使用默认配置", e)

        # 降级默认配置
        return {
            "inference_engines": {
                "llama_cpp": {"enabled": True, "priority": 10},
            },
            "default_active": "llama_cpp",
        }

    def _scan_hardware(self) -> Optional[Any]:
        """硬件检测"""
        try:
            from common.L3_0_base.capabilities import scan_hardware
            info = scan_hardware()
            backend = info.selected_backend
            # [P85x] HardwareCapability 无 gpus 字段（真实字段为 xpu_device_names/
            # cuda_device_names）——原 .gpus 访问必抛 AttributeError 导致硬件检测
            # 静默失败回退 CPU（GPU 可用却走 cpu_torch）。改为兼容真实字段。
            gpu_name = (info.xpu_device_names or info.cuda_device_names or ["CPU"])[0]
            logger.info("🔍 硬件检测: backend=%s, gpu=%s", backend, gpu_name)
            return info
        except Exception as e:
            logger.warning("硬件检测失败: %s", e)
            return None

    def _register_inference_engines(self):
        """从配置注册所有推理引擎"""
        engines_cfg = self._config.get("inference_engines", {})

        # 按优先级排序
        sorted_engines = sorted(
            engines_cfg.items(),
            key=lambda x: x[1].get("priority", 50)
        )

        for name, cfg in sorted_engines:
            # 检查是否启用
            enabled = cfg.get("enabled", True)
            if enabled == "auto":
                # auto = 根据硬件能力决定
                requires = cfg.get("requires_hardware", "")
                if requires and self._hardware_info:
                    enabled = getattr(self._hardware_info, requires, False)
                else:
                    enabled = False

            if not enabled:
                logger.info("⏭️ 引擎 %s 未启用，跳过", name)
                continue

            # [P1052-隔离] 第三方组件统一主开关门禁（默认关闭，需显式开关才接入）
            if cfg.get("third_party", False):
                from common.L4_0_engines.infra.dependency.third_party_boundary import (
                    gate_third_party,
                )
                if not gate_third_party(name):
                    continue

            # 动态导入并注册
            try:
                import importlib
                class_path = cfg.get("class", "")
                if not class_path:
                    logger.warning("引擎 %s 缺少 class 配置，跳过", name)
                    continue

                module_path, class_name = class_path.rsplit(".", 1)
                module = importlib.import_module(module_path)
                engine_cls = getattr(module, class_name)

                engine_instance = engine_cls()
                engine_config = cfg.get("config", {})
                ok = engine_instance.load(engine_config)

                if ok:
                    self.register_inference(name, engine_instance)
                    logger.info("✅ %s 引擎就绪", name)
                else:
                    logger.warning("⚠️ %s 引擎加载失败，跳过", name)
            except Exception as e:
                logger.warning("⚠️ %s 引擎注册异常: %s", name, e)

    def _set_default_active(self):
        """设置默认激活的推理引擎"""
        default = self._config.get("default_active", "")
        if default and default in self._inference_engines:
            self.set_active_inference(default)
        elif self._inference_engines:
            # 选第一个可用的
            first = list(self._inference_engines.keys())[0]
            self.set_active_inference(first)
        else:
            logger.error("❌ 没有任何推理引擎可用！")

    # ── 推理引擎路由 ──

    def register_inference(self, name: str, engine: ModelEngineBase):
        """注册推理引擎"""
        self._inference_engines[name] = engine
        logger.info("✅ 已注册推理引擎: %s", name)

    def set_active_inference(self, name: str) -> bool:
        """设置当前激活的推理引擎"""
        if name not in self._inference_engines:
            logger.error("❌ 推理引擎不存在: %s", name)
            return False
        self._active_inference = name
        logger.info("🎯 当前激活推理引擎: %s", name)
        return True

    def think(self, text: str, context: Optional[Dict] = None) -> str:
        """统一推理接口"""
        if self._active_inference is None:
            return ""
        engine = self._inference_engines.get(self._active_inference)
        if engine is None:
            return ""
        return engine.think(text, context)

    # ── 状态管理路由 ──

    def get_state_manager(self):
        """获取全脑状态管理器"""
        if "brain_state" not in self._state:
            try:
                from whole_brain.state.brain_state import BrainStateManager
                self._state["brain_state"] = BrainStateManager.get_instance()
                logger.info("✅ 状态管理器已加载")
            except Exception as e:
                logger.warning("⚠️ 状态管理器加载失败: %s", e)
                return None
        return self._state.get("brain_state")

    # ── 组件注册路由 ──

    def get_registry(self):
        """获取组件注册表"""
        if "registry" not in self._state:
            try:
                from whole_brain.assembler.registry import get_component_registry
                self._state["registry"] = get_component_registry()
                logger.info("✅ 组件注册表已加载")
            except Exception as e:
                logger.warning("⚠️ 组件注册表加载失败: %s", e)
                return None
        return self._state.get("registry")

    # ── 动态装配路由 ──

    def get_assembler(self):
        """获取动态脑装配器"""
        if "assembler" not in self._state:
            try:
                from whole_brain.assembler.dynamic import get_dynamic_brain_assembler
                self._state["assembler"] = get_dynamic_brain_assembler()
                logger.info("✅ 动态装配器已加载")
            except Exception as e:
                logger.warning("⚠️ 动态装配器加载失败: %s", e)
                return None
        return self._state.get("assembler")

    # ── 硬件信息路由 ──

    def get_hardware_info(self):
        """获取硬件信息"""
        return self._hardware_info

    # ── 健康报告 ──

    def health_report(self) -> Dict[str, Any]:
        """引擎路由健康报告"""
        return {
            "initialized": self._initialized,
            "active_inference": self._active_inference,
            "available_inference_engines": list(self._inference_engines.keys()),
            "loaded_state_components": list(self._state.keys()),
            "hardware": {
                "backend": getattr(self._hardware_info, 'selected_backend', 'unknown') if self._hardware_info else 'unknown',
                "gpu_available": getattr(self._hardware_info, 'xpu_available', False) if self._hardware_info else False,
            }
        }


# ── 全局单例 ──

def get_engine_router() -> ModelEngineRouter:
    """获取引擎路由全局单例"""
    global _engine_instance
    if _engine_instance is None:
        router = ModelEngineRouter()
        router.initialize()
        _engine_instance = router
    return _engine_instance
