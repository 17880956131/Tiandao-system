# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class APIEntry:
    """public-apis 单个 API 条目"""
    name: str
    url: str
    description: str
    auth: str
    https: str
    cors: str
    category: str = ""
    url_alive: Optional[bool] = None
    url_status_code: Optional[int] = None
    url_error: str = ""
    url_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'APIEntry':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
