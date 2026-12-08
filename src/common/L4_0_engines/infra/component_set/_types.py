# -*- coding: utf-8 -*-
from __future__ import annotations
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Type


class ComponentStatus(Enum):
    REGISTERED = "registered"
    INSTANTIATED = "instantiated"
    WIRED = "wired"
    DEGRADED = "degraded"
    FAILED = "failed"


from common.L5_2_services.orchestrators.unified.training._types import ComponentEntry
