from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Verdict(Enum):
    PASS = "pass"
    FAIL_FITNESS = "fail_fitness"
    FAIL_SANDBOX = "fail_sandbox"
    FAIL_SELF_HARM = "fail_self_harm"
    FAIL_RECURSION_GUARD = "fail_recursion_guard"
    FAIL_TIMEOUT = "fail_timeout"


@dataclass
class VersionRecord:
    generation: int
    parent_hash: str
    child_hash: str
    fitness: float
    rolled_back: bool
    timestamp: float
    deployment_success: bool
