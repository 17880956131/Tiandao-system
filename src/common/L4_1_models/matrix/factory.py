# -*- coding: utf-8 -*-
"""
Matrix 变体统一工厂 — 配置驱动，消除硬编码变体接线

架构定位: L4 模块层

使用模式:
    # ❌ 禁止 (旧模式)
    from common.L4_1_models.matrix.variants.multimodal import MultimodalFusion

    # ✅ 正确 (新模式)
    from common.L4_1_models.matrix import create_matrix_component
    fusion = create_matrix_component("multimodal_fusion", dim=512)

注册来源:
    1. 自动扫描 variants/ 目录
    2. cognitive_matrix_assembly.yaml 中 tags 含 "matrix_variants" 的组件
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

_factory = None


def get_matrix_factory() -> AutoDiscoverVariantFactory:
    """获取 Matrix 变体工厂 (懒加载单例)"""
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_1_models.matrix",
            variants_package="variants",
        )
        _factory.load_from_assembly("matrix_variants")
    return _factory


def create_matrix_component(variant_name: str, **kwargs):
    """创建指定的 Matrix 组件实例"""
    return get_matrix_factory().create(variant_name, **kwargs)


def get_matrix_class(variant_name: str):
    """获取 Matrix 组件类（不实例化）"""
    return get_matrix_factory().get_class(variant_name)


def list_matrix_variants():
    """列出所有已注册的 Matrix 变体"""
    return get_matrix_factory().list_variants()