# -*- coding: utf-8 -*-
"""
Predictor 变体统一工厂 — 配置驱动

使用模式:
    from common.L3_0_base.base.predictor import create_predictor
    predictor = create_predictor("markov_state_predictor", num_states=256)

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "predictor_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_predictor_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L3_0_base.base.predictor",
            variants_package="variants",
        )
        _factory.load_from_assembly("predictor_variants")
    return _factory


def create_predictor(variant_name: str, **kwargs):
    """创建预测器相关组件实例"""
    return get_predictor_factory().create(variant_name, **kwargs)


def get_predictor_class(variant_name: str):
    return get_predictor_factory().get_class(variant_name)


def list_predictor_variants():
    return get_predictor_factory().list_variants()
