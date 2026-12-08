# -*- coding: utf-8 -*-
"""API 服务器模块"""
from __future__ import annotations

try:
    from .chat import app as chat_app
except ImportError:
    chat_app = None

try:
    from .sensor import SENSOR_HOST, SENSOR_PORT
except ImportError:
    SENSOR_HOST = None
    SENSOR_PORT = None

try:
    from .stream import app as stream_app, STATE, sse
except ImportError:
    stream_app = None
    STATE = None
    sse = None

try:
    from .sync import SYNC_HOST, SYNC_PORT
except ImportError:
    SYNC_HOST = None
    SYNC_PORT = None

__all__ = [
    'chat_app', 'stream_app',
    'SENSOR_HOST', 'SENSOR_PORT',
    'SYNC_HOST', 'SYNC_PORT',
    'STATE', 'sse',
]