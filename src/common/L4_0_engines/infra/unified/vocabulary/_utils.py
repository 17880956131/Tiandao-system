from __future__ import annotations

import logging
import os
from typing import Optional

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_VOCAB_DATA_DIR: Optional[str] = None
_SOFT_LABELS_DIR: Optional[str] = None
_MODEL_REGISTRY_PATH: Optional[str] = None

EMBED_DIM = 128
DEFAULT_MAX_VOCAB = 50000
MERGE_CONFLICT_THRESHOLD = 0.85
DYNAMIC_EXTEND_LIMIT = 2000
SIMILARITY_THRESHOLD = 0.6


def _init_vocab_paths():
    global _VOCAB_DATA_DIR, _SOFT_LABELS_DIR, _MODEL_REGISTRY_PATH
    if _VOCAB_DATA_DIR is None:
        _VOCAB_DATA_DIR = str(path_canon.get_data_dir("vocab"))
        os.makedirs(_VOCAB_DATA_DIR, exist_ok=True)
        _SOFT_LABELS_DIR = os.path.join(_VOCAB_DATA_DIR, "soft_labels")
        os.makedirs(_SOFT_LABELS_DIR, exist_ok=True)
        _MODEL_REGISTRY_PATH = os.path.join(_VOCAB_DATA_DIR, "model_registry.json")


def __getattr__(name: str):
    if name == "VOCAB_DATA_DIR":
        _init_vocab_paths()
        return _VOCAB_DATA_DIR
    if name == "SOFT_LABELS_DIR":
        _init_vocab_paths()
        return _SOFT_LABELS_DIR
    if name == "MODEL_REGISTRY_PATH":
        _init_vocab_paths()
        return _MODEL_REGISTRY_PATH
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
