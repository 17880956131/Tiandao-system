# -*- coding: utf-8 -*-
"""对虾 API 客户端 — 类型定义（L1 定义层）

从 L4_0_engines.desktop.services.duix.api.client 下沉的纯数据类型，包含：
  - DuixTaskStatus: 对虾任务状态枚举
"""
from __future__ import annotations

from enum import Enum


class DuixTaskStatus(Enum):
    PENDING = "pending"
    TRAINING = "training"
    AUDIO_SYNTHESIZING = "audio_synthesizing"
    VIDEO_SYNTHESIZING = "video_synthesizing"
    CLEANING = "cleaning"
    COMPLETED = "completed"
    FAILED = "failed"
