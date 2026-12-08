from __future__ import annotations

import logging
import os
from typing import Optional

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_ALIGNED_DATA_DIR: Optional[str] = None

DEFAULT_EMBED_DIM = 128
DEFAULT_MAX_DYNAMIC = 10000
EMA_PRETRAINED_ALPHA = 0.95
EMA_DYNAMIC_ALPHA = 0.70
OOV_FREQ_THRESHOLD = 3
OOV_MAX_QUEUE = 500
EMBED_INIT_NOISE = 0.005
CLIP_GRAD = 1.0


def _get_aligned_data_dir() -> str:
    global _ALIGNED_DATA_DIR
    if _ALIGNED_DATA_DIR is None:
        _ALIGNED_DATA_DIR = str(path_canon.get_data_dir("aligned_vocab"))
        os.makedirs(_ALIGNED_DATA_DIR, exist_ok=True)
    return _ALIGNED_DATA_DIR


def __getattr__(name: str):
    if name == "ALIGNED_DATA_DIR":
        return _get_aligned_data_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
