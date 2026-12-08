# -*- coding: utf-8 -*-
"""薄壳: model_management"""
from common.L2_0_tools.modeling.core import ModelManagement
from common.L3_0_base.models_base.model_factory import L3BaseModelRegistry, register_model as _reg

def register_model(*args):
    """安全注册：自动翻转 str/class 顺序"""
    if len(args) >= 2 and isinstance(args[0], str):
        args = (args[1], args[0])
    return _reg(*args[:2])

def get_model(name):
    return L3BaseModelRegistry._models.get(name)

__all__ = ["ModelManagement","L3BaseModelRegistry","register_model","get_model"]

