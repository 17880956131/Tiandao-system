# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class EndpointState:
    """Odysseus 端点健康状态"""
    url: str
    failures: int = 0
    total_attempts: int = 0
    last_failure: float = 0.0
    last_success: float = 0.0
    cool_until: float = 0.0
    active: bool = True
