from __future__ import annotations

import logging
import os
import re
from typing import List, Optional

from common.L2_0_tools.path.canon import get_path_canon

logger = logging.getLogger(__name__)


def _get_harness_data_dir() -> str:
    return str(get_path_canon().get_data_dir("harness"))


def _ensure_harness_dir() -> str:
    d = _get_harness_data_dir()
    os.makedirs(d, exist_ok=True)
    return d


HARNESS_DATA_DIR: Optional[str] = None


def get_harness_data_dir() -> str:
    global HARNESS_DATA_DIR
    if HARNESS_DATA_DIR is None:
        HARNESS_DATA_DIR = _ensure_harness_dir()
    return HARNESS_DATA_DIR


HOOK_EVENTS = ["PreToolUse", "PostToolUse", "UserPromptSubmit",
                "Stop", "SubagentStop"]
DANGEROUS_PATTERNS = [
    r"rm\s+-rf\s+/", r"DROP\s+TABLE", r"DELETE\s+FROM",
    r">\s*/dev/[hs]d", r"mkfs\.", r"dd\s+if=",
    r"chmod\s+777\s+/", r"shutdown", r"reboot",
]
DEFAULT_RULES_PATH = "AGENTS.md"
USER_RULES_PATH = os.path.expanduser("~/.tiandao/rules.md")
SESSION_RULES_PATH = None
OBSERVE_WINDOW = 200


def extract_rule_keywords(description: str) -> List[str]:
    forbidden = re.findall(r'["\u201c]([^"\u201d]*?)[\u201d"]', description)
    if not forbidden:
        forbidden = re.findall(r'(?:禁止|不得|不允许)\s*(\S{2,20})', description)
    return forbidden
