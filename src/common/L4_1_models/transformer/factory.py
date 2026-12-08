# -*- coding: utf-8 -*-
"""
Transformer 变体统一工厂 — 配置驱动，消除硬编码变体接线

架构定位: L4 模块层

使用模式:
    # ❌ 禁止 (旧模式)
    from common.L4_1_models.transformer.variants.hermes import HermesTransformer

    # ✅ 正确 (新模式)
    from common.L4_1_models.transformer import TransformerFactory
    model = TransformerFactory.create("hermes_transformer", dim=512, num_heads=8)

注册来源:
    1. 自动扫描 variants/ 目录 (AutoDiscoverVariantFactory)
    2. cognitive_matrix_assembly.yaml 中 tags 含 "transformer_variants" 的组件

新增变体流程:
    1. 在 variants/ 下创建新文件 (如 my_transformer.py)
    2. 在 cognitive_matrix_assembly.yaml 中注册组件 (tags: [transformer_variants])
    3. 完成 — 零代码修改即可使用
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

# 单例工厂实例
_transformer_factory = None


def get_transformer_factory() -> AutoDiscoverVariantFactory:
    """获取 Transformer 变体工厂 (懒加载单例)"""
    global _transformer_factory
    if _transformer_factory is None:
        _transformer_factory = AutoDiscoverVariantFactory(
            package_name="common.L4_1_models.transformer",
            variants_package="variants",
        )
        # 同时从 assembly 加载配置
        _transformer_factory.load_from_assembly("transformer_variants")
    return _transformer_factory


# 便捷函数 — 直接创建变体实例
def create_transformer(variant_name: str, **kwargs):
    """创建指定变体的 Transformer 实例

    Parameters
    ----------
    variant_name : str
        变体标识名，如 "hermes_transformer", "sana_block", "consciousness_gate"
    **kwargs
        传给变体构造函数的参数

    Returns
    -------
    instance : BaseTransformer 子类实例

    Examples
    --------
    >>> model = create_transformer("hermes_transformer", dim=512, num_heads=8)
    >>> gate = create_transformer("consciousness_gate", dim=768)
    """
    return get_transformer_factory().create(variant_name, **kwargs)


# 便捷函数 — 获取变体类
def get_transformer_class(variant_name: str):
    """获取变体类（不实例化）"""
    return get_transformer_factory().get_class(variant_name)


# 便捷函数 — 列出所有可用变体
def list_transformer_variants():
    """列出所有已注册的 Transformer 变体"""
    return get_transformer_factory().list_variants()
