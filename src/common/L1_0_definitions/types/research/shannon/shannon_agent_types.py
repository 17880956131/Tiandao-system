# -*- coding: utf-8 -*-
"""Shannon Agent Registry — 类型定义（L1 定义层）

从 L4_0_engines.research.shannon.agent_registry 下沉的纯数据类型，包含：
  - AgentPhase: Shannon 五阶段管道枚举
"""
from __future__ import annotations

from enum import Enum


class AgentPhase(str, Enum):
    PRE_RECON = "pre_recon"
    RECON = "recon"
    VULN_ANALYSIS = "vuln"
    EXPLOIT = "exploit"
    REPORT = "report"
