# -*- coding: utf-8 -*-
"""
Consciousness 变体统一工厂 — 配置驱动

使用模式:
    from common.L4_0_engines.cognitive.consciousness import create_consciousness_component
    trainer = create_consciousness_component("emergence_trainer", dim=512)

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "consciousness_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_consciousness_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_0_engines.cognitive.consciousness",
            variants_package="variants",
        )
        _factory.load_from_assembly("consciousness_variants")
    return _factory


def create_consciousness_component(variant_name: str, **kwargs):
    """创建意识相关组件实例"""
    return get_consciousness_factory().create(variant_name, **kwargs)


def get_consciousness_class(variant_name: str):
    return get_consciousness_factory().get_class(variant_name)


def list_consciousness_variants():
    return get_consciousness_factory().list_variants()