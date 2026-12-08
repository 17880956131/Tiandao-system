"""持续意识引擎 - 会话状态管理"""
import hashlib
import logging
import os
import pickle
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from common.L4_0_engines.evolution.continuous.consciousness import SessionState

from common.L3_0_base import BaseModule
from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_SESSION_DIR: Optional[str] = None

def _get_session_dir() -> str:
    global _SESSION_DIR
    if _SESSION_DIR is None:
        _SESSION_DIR = str(path_canon.get_data_dir("sessions"))
        os.makedirs(_SESSION_DIR, exist_ok=True)
    return _SESSION_DIR

def __getattr__(name: str):
    if name == "SESSION_DIR":
        return _get_session_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from common.L4_0_engines.evolution.continuous.consciousness import SessionStateManager
