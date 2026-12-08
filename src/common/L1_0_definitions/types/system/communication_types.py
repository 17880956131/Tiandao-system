# -*- coding: utf-8 -*-
"""系统通信类型定义 — L1 定义层版本"""
from __future__ import annotations
from enum import Enum


class ComponentType(Enum):
    PERCEPTION = "perception"
    COGNITIVE = "cognitive"
    ACTION = "action"
    MONITOR = "monitor"
    SYSTEM = "system"


class MessageType(Enum):
    DATA = "data"
    CONTROL = "control"
    STATUS = "status"
    ERROR = "error"
    EVENT = 'EVENT'
    FEEDBACK = 'FEEDBACK'


__all__ = ["ComponentType", "MessageType"]


# 域前缀别名 — 消除与 world_model/closed_loop_message_types 的命名歧义
SystemMessageType = MessageType
