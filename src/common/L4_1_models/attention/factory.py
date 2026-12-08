# -*- coding: utf-8 -*-
"""
Attention 变体统一工厂 — 配置驱动

使用模式:
    from common.L4_1_models.attention import create_attention_component
    attn = create_attention_component("optimized_four_head_attention", d_model=512)

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "attention_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_attention_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_1_models.attention",
            variants_package="variants",
        )
        _factory.load_from_assembly("attention_variants")
    return _factory


def create_attention_component(variant_name: str, **kwargs):
    """创建注意力相关组件实例"""
    return get_attention_factory().create(variant_name, **kwargs)


def get_attention_class(variant_name: str):
    return get_attention_factory().get_class(variant_name)


def list_attention_variants():
    return get_attention_factory().list_variants()
