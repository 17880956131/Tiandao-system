# -*- coding: utf-8 -*-
"""Security Provider Re-export Shim（续派对接 P595-17）

背景：目录重组后，原 orchestrators.security 模块已不存在；security provider 的 9 个符号
分散在 L1_0_definitions 与 L5_0_core/security 多个文件。本垫片是**纯转发薄模块**——
把 9 个符号从真实位置聚合到一个 service_registry 可解析的 provider 入口，不新增任何
安全逻辑/权限/执行路径（P145：不新建独立系统；P371：适配器式 re-export）。

符号真实导出位置（探针 xupai_probe_sec 实测 9/9 OK）：
  ThreatLevel / AttackType / ThreatInfo
      <- common.L1_0_definitions.types.threat_types
  ModelIntegrityVerifier
      <- common.L5_0_core.security.verification.integrity_verifier
  AIBehaviorAnalyzer
      <- common.L5_0_core.security.detection.behavior_analyzer
  AIThreatAlertSystem
      <- common.L5_0_core.security.detection.alert_system
  AISecurityDefenseCore / initialize_ai_security_defense / get_ai_security_defense
      <- common.L5_0_core.security.defense.defense_core
"""

# --- 类型定义（L1_0_definitions） ---
from common.L1_0_definitions.types.threat_types import (
    ThreatLevel,
    AttackType,
    ThreatInfo,
)

# --- 模型完整性校验 ---
from common.L5_0_core.security.verification.integrity_verifier import (
    ModelIntegrityVerifier,
)

# --- 行为分析 / 告警 ---
from common.L5_0_core.security.detection.behavior_analyzer import (
    AIBehaviorAnalyzer,
)
from common.L5_0_core.security.detection.alert_system import (
    AIThreatAlertSystem,
)

# --- 防御核心 ---
from common.L5_0_core.security.defense.defense_core import (
    AISecurityDefenseCore,
    initialize_ai_security_defense,
    get_ai_security_defense,
)

__all__ = [
    "ThreatLevel",
    "AttackType",
    "ThreatInfo",
    "ModelIntegrityVerifier",
    "AIBehaviorAnalyzer",
    "AIThreatAlertSystem",
    "AISecurityDefenseCore",
    "initialize_ai_security_defense",
    "get_ai_security_defense",
]
