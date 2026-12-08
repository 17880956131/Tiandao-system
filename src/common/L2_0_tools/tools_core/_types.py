# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class ToolResult:
    status: str
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    msg: str = ""
    execution_time_ms: float = 0.0
    cached: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
            "msg": self.msg,
            "execution_time_ms": self.execution_time_ms,
            "cached": self.cached
        }
