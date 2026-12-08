# -*- coding: utf-8 -*-
"""火种源工具函数与模块变量"""

import logging
import os

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_fire_source_paths = {}


def _init_fire_source_paths():
    if not _fire_source_paths:
        base = str(path_canon.get_data_dir("fire_source"))
        os.makedirs(base, exist_ok=True)
        _fire_source_paths["_FIRE_SOURCE_DIR"] = base
        for sub in ["checkpoints", "offline_queue", "cache", "encrypted"]:
            p = os.path.join(base, sub)
            os.makedirs(p, exist_ok=True)
            _fire_source_paths[f"_{sub.upper()}_DIR"] = p


def __getattr__(name: str):
    if name in ("_FIRE_SOURCE_DIR", "_CHECKPOINTS_DIR", "_OFFLINE_QUEUE_DIR",
                "_CACHE_DIR", "_ENCRYPTED_DIR"):
        _init_fire_source_paths()
        return _fire_source_paths[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
