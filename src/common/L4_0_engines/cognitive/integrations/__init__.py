# -*- coding: utf-8 -*-
"""Cognitive Integrations — 配置驱动变体工厂

v2.0: 新增工厂消除硬编码 import
"""
from .factory import (
    get_integrations_factory,
    create_bridge,
    get_bridge_class,
    list_integration_variants,
)
