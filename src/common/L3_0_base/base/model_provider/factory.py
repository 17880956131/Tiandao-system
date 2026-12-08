# -*- coding: utf-8 -*-
"""模型提供者工厂 — 配置驱动选择 + fallback 链

P1036 缺失项 #1 核心侧：
读取 configs/model/model_providers.yaml 选择活跃提供者，支持 fallback。
业务层通过 get_provider() 拿到 ModelProvider 实例，切换后端零代码改动。

类型映射惰性 import：openai_compatible 由并行智能体负责，
即使该模块缺失，本工厂仍可正常导入与构建 mock 提供者。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger("model_provider_factory")

from common.L3_0_base.base.model_provider.base import ModelProvider
from common.L3_0_base.base.model_provider.types import (
    ProviderError,
    ProviderNotAvailableError,
)


class ModelProviderFactory:
    """模型提供者工厂 — 单例 + 配置驱动 + fallback"""

    def __init__(self):
        self._singleton: Optional[ModelProvider] = None
        # type_name -> builder(provider_id, cfg) -> ModelProvider | None
        self._builders: Dict[str, Callable] = {}
        self._register_default_builders()

    # ── 类型注册 ───────────────────────────────────────────

    def _register_default_builders(self):
        """注册内置类型（惰性 import 在 builder 内部完成）"""
        self._builders["mock"] = self._build_mock
        # openai_compatible 不在这里注册硬引用，
        # 在 _build_openai_compatible 中惰性 import

    def register_provider_type(self, name: str, builder: Callable):
        """注册自定义提供者类型

        Args:
            name: 类型标识（对应配置中的 type 字段）
            builder: 构建函数，签名 (provider_id: str, cfg: dict) -> ModelProvider
        """
        self._builders[name] = builder

    # ── 内置 builder ─────────────────────────────────────

    @staticmethod
    def _build_mock(provider_id: str,
                    cfg: dict) -> Optional[ModelProvider]:
        try:
            from common.L3_0_base.base.model_provider.mock_provider import (
                MockModelProvider,
            )
            return MockModelProvider(provider_id=provider_id, config=cfg)
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_provider_factory", e, logger=logger)
            logger.warning("构建 mock 提供者失败: %s", e)
            return None

    @staticmethod
    def _build_openai_compatible(provider_id: str,
                                 cfg: dict) -> Optional[ModelProvider]:
        """惰性 import openai_compatible 提供者

        该模块由并行智能体负责；缺失时返回 None，不影响工厂导入。
        """
        try:
            from common.L3_0_base.base.model_provider.openai_compatible_provider import (
                OpenAICompatibleProvider,
            )
            return OpenAICompatibleProvider(provider_id=provider_id, config=cfg)
        except ImportError:
            logger.debug(
                "openai_compatible_provider 模块尚未就绪（并行方负责），"
                "跳过该类型构建")
            return None
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_provider_factory", e, logger=logger)
            logger.warning("构建 openai_compatible 提供者失败: %s", e)
            return None

    # ── 配置加载 ──────────────────────────────────────────

    @staticmethod
    def _load_config() -> dict:
        """从配置路由加载 model_providers.yaml"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("model_providers", required=False)
            if cfg is None:
                return {}
            return cfg
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_provider_factory", e, logger=logger)
            logger.warning("加载 model_providers 配置失败: %s", e)
            return {}

    def _get_provider_config(self, cfg: dict,
                             provider_id: str) -> dict:
        """从配置中提取指定 provider 的配置 dict"""
        mp_cfg = cfg.get("model_providers", {})
        providers = mp_cfg.get("providers", {})
        return providers.get(provider_id, {})

    def _build_by_type(self, type_name: str, provider_id: str,
                       cfg: dict) -> Optional[ModelProvider]:
        """按类型名构建提供者实例"""
        # 先查注册的 builder
        builder = self._builders.get(type_name)
        if builder is not None:
            try:
                return builder(provider_id, cfg)
            except Exception as e:  # noqa: BLE001
                handle_init_error("model_provider_factory", e, logger=logger)
                logger.warning("builder[%s] 执行失败: %s", type_name, e)
                return None

        # 内置 openai_compatible 兜底
        if type_name == "openai_compatible":
            return self._build_openai_compatible(provider_id, cfg)

        logger.warning("未知提供者类型: %s", type_name)
        return None

    # ── 核心构建逻辑 ──────────────────────────────────────

    def create_provider(self, provider_id: Optional[str] = None,
                        force_reload: bool = False) -> ModelProvider:
        """按配置创建提供者，不可用时走 fallback 链

        Args:
            provider_id: 指定提供者 ID，None 则从配置读 active
            force_reload: 是否强制重新加载配置（忽略单例）

        Returns:
            ModelProvider 实例（最终必返回可用实例，兜底 Mock）
        """
        cfg = self._load_config()
        mp_cfg = cfg.get("model_providers", {})

        # 确定活跃 provider
        active_id = provider_id or mp_cfg.get("active", "mock")
        fallback_list = mp_cfg.get("fallback", ["mock"])
        if isinstance(fallback_list, str):
            fallback_list = [fallback_list]

        # 构建活跃提供者
        provider = self._try_build(active_id, cfg)
        if provider is not None and provider.is_available():
            return provider

        # fallback 链
        for fb_id in fallback_list:
            if fb_id == active_id:
                continue  # 已试过
            provider = self._try_build(fb_id, cfg)
            if provider is not None and provider.is_available():
                logger.info("fallback 到提供者: %s", fb_id)
                return provider

        # 最终兜底：裸 MockModelProvider
        logger.warning("所有提供者均不可用，使用裸 MockModelProvider 兜底")
        from common.L3_0_base.base.model_provider.mock_provider import (
            MockModelProvider,
        )
        return MockModelProvider(provider_id="mock_fallback")

    def _try_build(self, provider_id: str,
                   full_cfg: dict) -> Optional[ModelProvider]:
        """尝试构建单个 provider，失败返回 None"""
        provider_cfg = self._get_provider_config(full_cfg, provider_id)
        type_name = provider_cfg.get("type", "mock")
        return self._build_by_type(type_name, provider_id, provider_cfg)

    # ── 单例管理 ──────────────────────────────────────────

    def get_provider(self) -> ModelProvider:
        """全局单例提供者 — 业务层统一入口"""
        if self._singleton is None:
            self._singleton = self.create_provider()
        return self._singleton

    def reset_provider(self):
        """重置单例（用于配置热切换/测试）"""
        self._singleton = None


# ============================================================
# 模块级单例与便捷函数（对标 reasoner_factory 风格）
# ============================================================

_factory = ModelProviderFactory()


def create_provider(provider_id: Optional[str] = None,
                    force_reload: bool = False) -> ModelProvider:
    """按配置创建提供者（模块级便捷函数）"""
    return _factory.create_provider(provider_id, force_reload)


def get_provider() -> ModelProvider:
    """获取全局单例提供者"""
    return _factory.get_provider()


def reset_provider():
    """重置单例"""
    _factory.reset_provider()


def register_provider_type(name: str, builder: Callable):
    """注册自定义提供者类型"""
    _factory.register_provider_type(name, builder)
