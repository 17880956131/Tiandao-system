# -*- coding: utf-8 -*-
"""双主体协作工作空间 — 类型定义（L1 定义层）

从 L4_1_models.cognitive.dual.agent.workspace 下沉的纯数据类型，包含：
  - ProposalStatus: 提案状态枚举
  - Actor: 行动者枚举
"""
from __future__ import annotations

from enum import Enum


class ProposalStatus(Enum):
    DRAFT = "draft"
    SUBMITTED = "submitted"
    ANALYZING = "analyzing"
    VALIDATING = "validating"
    VALIDATED = "validated"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    FAILED = "failed"


class Actor(Enum):
    USER = "user"
    MODEL = "model"
    SYSTEM = "system"
