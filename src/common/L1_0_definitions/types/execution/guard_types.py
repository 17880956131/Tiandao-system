# -*- coding: utf-8 -*-
"""执行守卫类型定义 — L1 定义层版本"""
from __future__ import annotations
from enum import Enum


class GuardPhase(str, Enum):
    PRE_EXEC = "pre_exec"
    TRACK_PREDICT = "track_predict"
    STEP_PREDICT = "step_predict"
    SAFETY_CHECK = "safety_check"
    EXECUTE = "execute"
    SENSOR_READ = "sensor_read"
    COMPARE = "compare"
    COGNITIVE_FEEDBACK = "cognitive_feedback"
    CORRECT = "correct"
    ABORT = "abort"
    POST_EXEC = "post_exec"
    COMPLETE = "complete"


class StepDecision(str, Enum):
    PROCEED = "proceed"
    CORRECT = "correct"
    ABORT = "abort"


class CorrectionStrategy(str, Enum):
    SIMPLE = "simple"
    PID = "pid"
    GRIP_FORCE = "grip_force"


__all__ = ["GuardPhase", "StepDecision", "CorrectionStrategy"]
