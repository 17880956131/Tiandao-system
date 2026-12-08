#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
研究整合类型定义
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


from common.L1_0_definitions.types.cognitive.arch.types import SystemStatus


@dataclass
class IntegrationProject:
    project_id: str
    project_name: str
    project_description: str
    status: SystemStatus
    research_findings: List[str] = field(default_factory=list)
    target_modules: List[str] = field(default_factory=list)
    roadmap: List[Dict[str, Any]] = field(default_factory=list)
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
