# -*- coding: utf-8 -*-
"""E2E 训练管道 — 配置加载子包"""
from .loader import load_e2e_pipeline, _build_from_config, _dynamic_import_class

__all__ = ["load_e2e_pipeline"]
