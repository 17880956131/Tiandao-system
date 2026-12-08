import logging
import os
from typing import Optional

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_CONTINUITY_DIR: Optional[str] = None
_CLOCK_FILE: Optional[str] = None
_SNAPSHOT_DIR: Optional[str] = None

def _init_continuity_paths():
    global _CONTINUITY_DIR, _CLOCK_FILE, _SNAPSHOT_DIR
    if _CONTINUITY_DIR is None:
        _CONTINUITY_DIR = str(path_canon.get_data_dir("continuity"))
        os.makedirs(_CONTINUITY_DIR, exist_ok=True)
        _CLOCK_FILE = os.path.join(_CONTINUITY_DIR, "consciousness_clock.json")
        _SNAPSHOT_DIR = os.path.join(_CONTINUITY_DIR, "snapshots")
        os.makedirs(_SNAPSHOT_DIR, exist_ok=True)

def _get_continuity_dir() -> str:
    _init_continuity_paths()
    return _CONTINUITY_DIR

def _get_clock_file() -> str:
    _init_continuity_paths()
    return _CLOCK_FILE

def _get_snapshot_dir() -> str:
    _init_continuity_paths()
    return _SNAPSHOT_DIR

def __getattr__(name: str):
    if name == "CONTINUITY_DIR":
        return _get_continuity_dir()
    if name == "_CLOCK_FILE":
        return _get_clock_file()
    if name == "_SNAPSHOT_DIR":
        return _get_snapshot_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
