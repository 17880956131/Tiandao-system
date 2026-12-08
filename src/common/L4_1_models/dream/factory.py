# -*- coding: utf-8 -*-
"""
Dream 变体统一工厂 — 配置驱动

使用模式:
    from common.L4_1_models.dream import create_dream_component
    topology = create_dream_component("dream_topology")

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "dream_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_dream_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_1_models.dream",
            variants_package="variants",
        )
        _factory.load_from_assembly("dream_variants")
    return _factory


def create_dream_component(variant_name: str, **kwargs):
    """创建梦境相关组件实例"""
    return get_dream_factory().create(variant_name, **kwargs)


def get_dream_class(variant_name: str):
    return get_dream_factory().get_class(variant_name)


def list_dream_variants():
    return get_dream_factory().list_variants()
