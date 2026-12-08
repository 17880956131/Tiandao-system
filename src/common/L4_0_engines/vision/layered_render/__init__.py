# -*- coding: utf-8 -*-
"""分层渲染子包 — canonical"""
from .separator import LayerSeparator
from .image.renderer import LayeredImageRenderer
from .shape.recognizer import LayeredShapeRecognizer

__all__ = ['LayerSeparator', 'LayeredImageRenderer', 'LayeredShapeRecognizer']
