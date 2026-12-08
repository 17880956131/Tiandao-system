# -*- coding: utf-8 -*-
"""自主安全协议 — 自我修改检测 + 代码执行沙箱守卫"""

import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base import BaseSecurityModule

logger = logging.getLogger("Security.Safety")


class SelfModificationDetector(BaseSecurityModule):
    def __init__(self):
        self._baseline: Dict[str, str] = {}

    def set_baseline(self, file_hashes: Dict[str, str]):
        self._baseline = dict(file_hashes)

    def check(self, file_hashes: Dict[str, str] = None) -> List[str]:
        changed = []
        current = file_hashes or {}
        for fpath, hval in self._baseline.items():
            if fpath in current and current[fpath] != hval:
                changed.append(fpath)
        return changed

    def compute_hash(self, content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()


class RecursionGuardSafety(BaseSecurityModule):
    def __init__(self, max_depth: int = 20, max_calls: int = 1000):
        self._max_depth = max_depth
        self._max_calls = max_calls
        self._depth = 0
        self._call_count = 0

    def enter(self) -> bool:
        if self._depth >= self._max_depth:
            return False
        if self._call_count >= self._max_calls:
            return False
        self._depth += 1
        self._call_count += 1
        return True

    def exit(self):
        if self._depth > 0:
            self._depth -= 1

    def reset(self):
        self._depth = 0
        self._call_count = 0


class SelfHarmDetector(BaseSecurityModule):
    _SELF_HARM_PATTERNS = [
        "os.remove", "shutil.rmtree", "sys.exit",
        "os.system('rm", "subprocess.run(['rm",
        "del sys.modules[", "sys.setrecursionlimit(0",
    ]

    @classmethod
    def check_code(cls, code: str) -> Tuple[bool, str]:
        for pattern in cls._SELF_HARM_PATTERNS:
            if pattern in code:
                return False, "检测到自毁模式: %s" % pattern
        return True, "ok"


# [阶段2 修复] 兼容别名 — __init__.py 导入 RecursionGuard,
# 实际类名为 RecursionGuardSafety,添加别名保持兼容
RecursionGuard = RecursionGuardSafety
