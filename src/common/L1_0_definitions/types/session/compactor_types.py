# -*- coding: utf-8 -*-
"""会话压缩类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class CompactionConfig:
    max_tokens: int = 4096
    compression_threshold: float = 0.8
    summary_ratio: float = 0.3
    preserve_system_messages: bool = True
    preserve_last_n: int = 3


@dataclass
class MessageMetadata:
    timestamp: float
    role: str
    token_count: int
    importance: float = 0.5


@dataclass
class CompactionResult:
    compacted: bool
    original_tokens: int
    compacted_tokens: int
    summary: str
    messages_removed: int
    processing_time: float


__all__ = ["CompactionConfig", "MessageMetadata", "CompactionResult"]
