import logging
import os
from typing import Optional

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_OS_DATA_DIR: Optional[str] = None


def _get_os_data_dir() -> str:
    global _OS_DATA_DIR
    if _OS_DATA_DIR is None:
        _OS_DATA_DIR = str(path_canon.get_data_dir("os_shell"))
        os.makedirs(_OS_DATA_DIR, exist_ok=True)
    return _OS_DATA_DIR


def __getattr__(name: str):
    if name == "OS_DATA_DIR":
        return _get_os_data_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


WATCH_PATHS_DEFAULT = [
    os.path.expanduser("~\\Documents"),
    os.path.expanduser("~\\Desktop"),
    os.path.expanduser("~\\Downloads"),
]
FILE_MONITOR_EVENTS = ["created", "modified", "deleted", "moved"]
MAX_MONITORED_FILES = 1000
ALERT_COOLDOWN_SECONDS = 5.0
