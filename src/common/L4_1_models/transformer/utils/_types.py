# -*- coding: utf-8 -*-
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

import torch.nn as nn


class LoadStrategy(Enum):
    DOWNLOAD_ONLY = "download_only"
    CACHE_ONLY = "cache_only"
    DOWNLOAD_THEN_CACHE = "download_then_cache"
    CACHE_THEN_DOWNLOAD = "cache_then_download"
    MOCK_FALLBACK = "mock_fallback"


@dataclass
class LoadResult:
    success: bool
    model: Optional[nn.Module]
    source: str
    error: Optional[str] = None
    load_time: float = 0.0


@dataclass
class ModelMetadata:
    name: str
    version: str
    hash: Optional[str] = None
    size_mb: Optional[float] = None
    created_at: Optional[str] = None
    config: Optional[Dict] = None
