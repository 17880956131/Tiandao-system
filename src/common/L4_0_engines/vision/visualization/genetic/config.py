# -*- coding: utf-8 -*-
"""

遗传可视化器 - 配置与初始化

从 genetic_visualizer.py 拆分，处理初始化和颜色配置
"""
from common.L3_0_base import BaseModule

import logging
_logger = logging.getLogger(__name__)


class GeneticVisConfig(BaseModule):
    """遗传可视化器配置"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.colors = {
            'input': '#4CAF50',
            'output': '#2196F3',
            'conv2d': '#FF9800',
            'dense': '#9C27B0',
            'flatten': '#607D8B',
            'maxpool2d': '#795548',
            'relu': '#FF5722',
            'softmax': '#E91E63'
        }
        self.lisp_parser = self._try_import_lisp_parser()

    def _try_import_lisp_parser(self):
        """尝试导入LISP解析器"""
        try:
            from ..lisp.parser import LISPParser
            return LISPParser()
        except ImportError as e:
            _logger.debug("_try_import_lisp_parser 执行失败: %s", e)
            self.logger.warning("LISP解析器导入失败")
            return None
