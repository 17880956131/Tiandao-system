# -*- coding: utf-8 -*-
"""
Sensory 变体统一工厂 — 配置驱动

使用模式:
    from common.L4_1_models.sensory import create_sensor
    encoder = create_sensor("audio_encoder", sample_rate=16000)

注册来源:
    1. 自动扫描 variants/ 目录
    2. assembly 中 tags 含 "sensory_variants"
"""
from common.L3_0_base.base.variant_factory import AutoDiscoverVariantFactory

import logging

_logger = logging.getLogger("sensory_factory")

_factory = None


def get_sensory_factory() -> AutoDiscoverVariantFactory:
    global _factory
    if _factory is None:
        _factory = AutoDiscoverVariantFactory(
            package_name="common.L4_1_models.sensory",
            variants_package="variants",
        )
        _factory.load_from_assembly("sensory_variants")
    return _factory


def create_sensor(variant_name: str, **kwargs):
    """创建传感器/编码器变体实例"""
    try:
        return get_sensory_factory().create(variant_name, **kwargs)
    except KeyError as e:
        _logger.warning("create_sensor 执行失败: %s", e)
        # [修复 2026-10-21] 与 get_sensor_class 同款时序防御
        global _factory
        _logger.warning("sensory 变体 '%s' 首次创建失败——重建工厂重试", variant_name)
        _factory = None
        return get_sensory_factory().create(variant_name, **kwargs)


def get_sensor_class(variant_name: str):
    try:
        return get_sensory_factory().get_class(variant_name)
    except KeyError as e:
        _logger.warning("get_sensor_class 执行失败: %s", e)
        # [修复 2026-10-21] 时序防御：boot 早期 variants 包扫描可能空注册
        # （SensorAcquisition 13:56:25 报"变体未注册"而独立探针注册正常——
        # 重建单例重新扫描一次，覆盖 boot 时序；仍失败则如实抛错暴露根因）
        global _factory
        _logger.warning("sensory 变体 '%s' 首次解析失败——重建工厂重试", variant_name)
        _factory = None
        return get_sensory_factory().get_class(variant_name)


def list_sensory_variants():
    return get_sensory_factory().list_variants()