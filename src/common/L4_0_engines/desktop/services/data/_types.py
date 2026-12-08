# -*- coding: utf-8 -*-
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional


class FetchSource(Enum):
    URL = auto()
    API = auto()
    SEARCH = auto()
    RSS = auto()
    TEXT = auto()
    FILE = auto()


class PurifyLevel(Enum):
    NONE = 0
    LIGHT = 1
    STANDARD = 2
    STRICT = 3


@dataclass
class FetchConfig:
    timeout_sec: float = 30.0
    max_retries: int = 2
    retry_delay_sec: float = 1.0
    user_agent: str = "TiandaoOS/2.0 RealTimeLearner"
    max_content_bytes: int = 10 * 1024 * 1024
    rate_limit_sec: float = 0.5
    allow_redirects: bool = True
    max_redirects: int = 5
    purify_level: PurifyLevel = PurifyLevel.STANDARD


@dataclass
class FetchResult:
    url: str
    source: FetchSource
    raw_content: str
    content_type: str = ""
    status_code: int = -1
    fetched_at: float = field(default_factory=time.time)
    byte_size: int = 0
    headers: Dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and 200 <= self.status_code < 300

    @property
    def age_sec(self) -> float:
        return time.time() - self.fetched_at


@dataclass
class PurifiedData:
    source_url: str
    title: str = ""
    text: str = ""
    sentences: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    language: str = "unknown"
    content_hash: str = ""
    purify_level: PurifyLevel = PurifyLevel.STANDARD
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    purified_at: float = field(default_factory=time.time)
