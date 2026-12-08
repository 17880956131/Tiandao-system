# -*- coding: utf-8 -*-
"""
Cognitive Integrations 变体统一工厂 — 配置驱动

使用模式:
    from common.L4_0_engines.cognitive.integrations import create_bridge
    bridge = create_bridge("perception", config={...})

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "integration_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_integrations_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_0_engines.cognitive.integrations",
            variants_package="variants",
        )
        _factory.load_from_assembly("integration_variants")
    return _factory


def create_bridge(variant_name: str, **kwargs):
    """创建认知桥接变体实例"""
    return get_integrations_factory().create(variant_name, **kwargs)


def get_bridge_class(variant_name: str):
    return get_integrations_factory().get_class(variant_name)


def list_integration_variants():
    return get_integrations_factory().list_variants()