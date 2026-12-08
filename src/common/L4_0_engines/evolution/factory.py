# -*- coding: utf-8 -*-
"""
Evolution 变体统一工厂 — 配置驱动

使用模式:
    from common.L4_0_engines.evolution import create_evolution_component
    pool = create_evolution_component("gene_pool", capacity=1000)

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "evolution_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_evolution_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_0_engines.evolution",
            variants_package="variants",
        )
        _factory.load_from_assembly("evolution_variants")
    return _factory


def create_evolution_component(variant_name: str, **kwargs):
    """创建进化相关组件实例"""
    return get_evolution_factory().create(variant_name, **kwargs)


def get_evolution_class(variant_name: str):
    return get_evolution_factory().get_class(variant_name)


def list_evolution_variants():
    return get_evolution_factory().list_variants()