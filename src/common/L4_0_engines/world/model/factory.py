# -*- coding: utf-8 -*-
"""[DEPRECATED] factory.py — re-export 别名
迁移至 canonical: common.L4_0_engines.vision.factory
类名 VisionFactory (兼容 WorldModelFactoryWorld)。
"""
from common.L4_0_engines.vision.factory import (VisionFactory, WorldModelFactoryWorld, StubWorldModelWorld, create_world_model, DEFAULT_CONFIG)

__all__ = ['VisionFactory', 'WorldModelFactoryWorld', 'StubWorldModelWorld', 'create_world_model', 'DEFAULT_CONFIG']
