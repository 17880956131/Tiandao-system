# -*- coding: utf-8 -*-
"""API Registry HTTP 存活检测器"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import random
import ssl
import time
from typing import Any, List, Optional, Tuple

from ..types import APIEntry

# ── HTTP 请求 (无外部依赖的 urllib 方案) ──
try:
    import requests as _requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import urllib.request
    import urllib.error
    HAS_URLLIB = True
except ImportError:
    HAS_URLLIB = False


# ═══════════════════════════════════════════════════════
# 3. HTTP 存活检测 — 移植自 scripts/validate/links.py
# ═══════════════════════════════════════════════════════
from common.L5_2_services.api.integration.api_registry import URLChecker
