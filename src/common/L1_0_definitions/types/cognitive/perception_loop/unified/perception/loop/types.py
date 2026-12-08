# -*- coding: utf-8 -*-
"""
UnifiedPerceptionLoop 数据模型与枚举

包含:
  - LoopPhase      — 循环阶段枚举
  - TaskState      — 任务生命周期状态 (对齐 A2A 9状态)
  - PerceptionData — 多模态感知数据
  - CognitiveState — 认知状态向量
  - ActionPlan     — 动作规划
  - FeedbackData   — 听觉/触觉/视觉反馈
  - VerificationReport       — 输出侧验证报告
  - InputVerificationReport  — 输入侧验证报告
  - TaskArtifact   — 任务产物 (对齐 A2A Artifact)
  - LoopSession    — 循环会话 (对齐 A2A contextId)
  - LoopResult     — 单次循环结果
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class LoopPhase(str, Enum):
    SEE = "see"
    THINK = "think"
    SPEAK = "speak"
    ACT = "act"
    HEAR = "hear"
    VERIFY = "verify"
    CORRECT = "correct"
    DONE = "done"
    ABORT = "abort"
    COGNITIVE_MATRIX = "cognitive_matrix"
    KNOWLEDGE_GRAPH = "knowledge_graph"
    PERCEPTION = "perception"
    TOKEN_FEEDBACK = "token_feedback"
    TRANSFORMER = "transformer"
    COGNITE = "cognite"
    PERCEIVE = "perceive"


class TaskState(str, Enum):
    """任务生命周期状态 — 对齐 A2A TaskState (9状态)

    终态 (不可变, 不可重启):
      COMPLETED | FAILED | CANCELED | REJECTED

    中断态 (可恢复):
      INPUT_REQUIRED | AUTH_REQUIRED

    过渡态:
      SUBMITTED → WORKING → (终态 | 中断态)

    对齐: A2A spec/a2a.proto#L187-L208
    """
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    REJECTED = "rejected"
    INPUT_REQUIRED = "input_required"
    AUTH_REQUIRED = "auth_required"

    @property
    def is_terminal(self) -> bool:
        return self in (TaskState.COMPLETED, TaskState.FAILED,
                         TaskState.CANCELED, TaskState.REJECTED)

    @property
    def is_interrupted(self) -> bool:
        return self in (TaskState.INPUT_REQUIRED, TaskState.AUTH_REQUIRED)


@dataclass
class PerceptionData:
    visual: Optional[Dict[str, Any]] = None
    audio: Optional[Dict[str, Any]] = None
    tactile: Optional[Dict[str, Any]] = None
    optical_flow_motion: Optional[Dict[str, Any]] = None
    yolo_detections: List[Dict] = field(default_factory=list)
    frame_shape: Tuple[int, int, int] = (0, 0, 0)
    latency_ms: float = 0.0
    raw_input: Any = None
    timestamp: float = 0.0
    confidence: float = 0.0
    modalities: List[str] = field(default_factory=list)


@dataclass
class PerceptionLoopState:
    energy: float = 0.5
    entropy: float = 0.5
    attention: float = 0.5
    confidence: float = 0.5
    active_concepts: List[str] = field(default_factory=list)
    wave_values: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionPlan:
    speech: str = ""
    motion: str = ""
    force_target: Optional[float] = None
    corrections: List[Dict] = field(default_factory=list)
    origin: str = "unknown"
    action: 'Any' = None
    params: 'Any' = None
    steps: 'Any' = None


@dataclass
class FeedbackData:
    audio_text: str = ""
    tactile_reading: Dict[str, Any] = field(default_factory=dict)
    visual_change: bool = False
    user_reaction: str = ""
    correction: 'Any' = None
    reward: 'Any' = None
    success: 'Any' = None


from common.L4_0_engines.infra.sandbox.verifier import VerificationReport


@dataclass
class InputVerificationReport:
    """输入侧三线验证报告 — 感知→认知 的校验结果

    三个维度:
      fact_ok:    KG 实体校验 → "蓝色苹果"→矛盾→请求重采
      semantic_ok: TF 时序校验 → 光流与物体运动是否一致
      confidence:  NN 特征置信度 → 低置信度→降级/丢弃
    """
    passed: bool
    score: float
    fact_ok: bool = True
    semantic_ok: bool = True
    confidence: float = 0.5
    contradictions: List[str] = field(default_factory=list)
    low_confidence_detections: int = 0
    retry_recommended: bool = False
    reason: str = ""
    issues: 'Any' = None
    valid: 'Any' = None


@dataclass
class TaskArtifact:
    """任务产物 — 对齐 A2A Artifact (分块输出)

    A2A 模型 (spec/a2a.proto#L280-L293):
      Artifact { artifact_id, parts: [Part], metadata }
      Part { oneof { text | raw | url | data } }

    每个 artifact 由多个 Part 组成，每个 Part 标记 append + last_chunk。
    支持流式增量输出: 系统逐步生成 → 客户端逐步渲染。
    """
    artifact_id: str = ""
    name: str = ""
    description: str = ""
    parts: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def add_part(self, content_type: str, content: Any,
                  last_chunk: bool = False):
        part = {
            "type": content_type,
            "content": content,
            "append": len(self.parts) > 0,
            "last_chunk": last_chunk,
            "index": len(self.parts),
        }
        self.parts.append(part)

    def get_text(self) -> str:
        return "".join(
            p["content"] for p in self.parts
            if p["type"] == "text" and isinstance(p["content"], str))

    def is_complete(self) -> bool:
        return any(p.get("last_chunk", False) for p in self.parts)

    @property
    def part_count(self) -> int:
        return len(self.parts)


@dataclass
class LoopSession:
    """循环会话 — 对齐 A2A contextId + Task grouping

    A2A 模型 (docs/topics/life-of-a-task.md):
      contextId 逻辑分组多个 Task 和 Message
      客户端用 contextId 追踪同一个会话
      多个任务通过 contextId 和 reference_task_ids 形成任务链

    天道具化:
      session_id (≈ contextId) → 跨轮 LoopResult 分组
      task_chain (≈ tasks) → 同一会话内所有循环结果
      active_state → 当前任务状态 (TaskState)
    """
    session_id: str = ""
    task_chain: List[Any] = field(default_factory=list)
    active_state: TaskState = TaskState.SUBMITTED
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def append_result(self, result: Any):
        self.task_chain.append(result)

    def can_continue(self) -> bool:
        return not self.active_state.is_terminal

    def to_summary(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "cycles": len(self.task_chain),
            "active_state": self.active_state.value,
            "is_terminal": self.active_state.is_terminal,
            "elapsed_s": round(time.time() - self.created_at, 1),
        }


@dataclass
class LoopResult:
    status: str
    phase: LoopPhase
    perception: PerceptionData = field(default_factory=PerceptionData)
    cognitive: PerceptionLoopState = field(default_factory=PerceptionLoopState)
    action: ActionPlan = field(default_factory=ActionPlan)
    feedback: FeedbackData = field(default_factory=FeedbackData)
    verification: VerificationReport = field(default_factory=lambda:
        VerificationReport(passed=False, score=0.0))
    corrections: int = 0
    elapsed_ms: float = 0.0
    summary: str = ""
    data: 'Any' = None
    success: 'Any' = None


__all__ = [
    "LoopPhase", "TaskState", "PerceptionData", "PerceptionLoopState",
    "ActionPlan", "FeedbackData", "VerificationReport",
    "InputVerificationReport", "TaskArtifact", "LoopSession", "LoopResult",
    "CognitiveState",
    # 域前缀别名 — 消除跨域命名歧义
    "UnifiedPerceptionLoopPhase", "UnifiedPerceptionData",
    "PerceptionVerificationReport",
]

CognitiveState = PerceptionLoopState

# 域前缀别名 — 消除与 perception_cognition_loop / decision / verification_types 的命名歧义
UnifiedPerceptionLoopPhase = LoopPhase
UnifiedPerceptionData = PerceptionData
PerceptionVerificationReport = VerificationReport
