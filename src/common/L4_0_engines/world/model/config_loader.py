# -*- coding: utf-8 -*-
"""[DEPRECATED] config_loader.py — re-export 别名
迁移至 canonical: common.L4_0_engines.vision.config_loader
配置加载器迁移至 vision 顶层。
"""
from common.L4_0_engines.vision.config_loader import (load_world_model_config, get_optical_flow_config)

__all__ = ['load_world_model_config', 'get_optical_flow_config']
