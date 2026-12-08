"""security_types.py — 安全数据类型（L1 基础层）"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Any, List
from enum import Enum
import time


from common.L1_0_definitions.types.safety.physical_key_types import PhysicalKey


# 域前缀别名 — 消除与 safety/physical_key_types 的命名歧义
SecurityPhysicalKey = PhysicalKey


class ThreatSeverity(Enum):
    """威胁严重等级"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Offender:
    """违规实体记录"""
    entity_id: str
    entity_type: str
    violations: int = 0
    credit: float = 100.0
    severity_history: List[str] = field(default_factory=list)
    isolated: bool = False
    banned: bool = False
    first_seen: float = field(default_factory=time.time)
    last_violation: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.entity_id, "type": self.entity_type,
            "violations": self.violations, "credit": round(self.credit, 1),
            "isolated": self.isolated, "banned": self.banned,
            "last_violation": self.last_violation,
        }


__all__ = ['PhysicalKey', 'ThreatSeverity', 'Offender']
