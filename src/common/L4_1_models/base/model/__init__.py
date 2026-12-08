# -*- coding: utf-8 -*-
from common.L4_1_models.base.model_interface import BaseModel


class BaseGenerativeModel(BaseModel): pass
class BaseEncoderModel(BaseModel): pass

__all__ = ['BaseModel', 'BaseGenerativeModel', 'BaseEncoderModel']