# -*- coding: utf-8 -*-
"""安全模块 — 天盾加密 + 自主安全协议

子模块:
  shield.py    AES加密/解密 + 速率限制 + 输入过滤
  safety.py    自修改检测 + 递归守卫 + 自毁检测

向后兼容: 同时透传 runtime/security/ 的权威实现（延迟加载）。
"""

from .shield import AESCipher, RateLimiter, InputFilter as SafeInputFilter
from .secure_channel import SecureChannel, get_secure_channel
from .safety import (
    SelfModificationDetector, RecursionGuard, SelfHarmDetector,
)
from common.L3_0_base.base.service.service_locator import get_service
from common.L1_0_definitions.brand import get_logger

_runtime_security_symbols = {
    "ThreatLevel", "AttackType", "ThreatInfo",
    "AISecurityDefenseCore", "AIThreatAlertSystem",
    "AIBehaviorAnalyzer", "ModelIntegrityVerifier",
    "initialize_ai_security_defense", "get_ai_security_defense",
}

AISecurityDefense = None
ThreatDetector = None
InputFilter = SafeInputFilter
SecurityMonitor = None


def _ensure_runtime_security():
    """延迟加载 runtime.security，避免顶层反向依赖"""
    global AISecurityDefense, ThreatDetector, SecurityMonitor
    global ThreatLevel, AttackType, ThreatInfo
    global AISecurityDefenseCore, AIThreatAlertSystem
    global AIBehaviorAnalyzer, ModelIntegrityVerifier
    global initialize_ai_security_defense, get_ai_security_defense

    _sec = get_service("security")
    if _sec:
        ThreatLevel = _sec.get("ThreatLevel")
        AttackType = _sec.get("AttackType")
        ThreatInfo = _sec.get("ThreatInfo")
        AISecurityDefenseCore = _sec.get("AISecurityDefenseCore")
        AIThreatAlertSystem = _sec.get("AIThreatAlertSystem")
        AIBehaviorAnalyzer = _sec.get("AIBehaviorAnalyzer")
        ModelIntegrityVerifier = _sec.get("ModelIntegrityVerifier")
        initialize_ai_security_defense = _sec.get("initialize_ai_security_defense")
        get_ai_security_defense = _sec.get("get_ai_security_defense")
        AISecurityDefense = AISecurityDefenseCore
        ThreatDetector = AIBehaviorAnalyzer
        SecurityMonitor = AIThreatAlertSystem


class AuditLogger:
    """安全审计日志记录器"""
    def __init__(self):
        import logging
        self._log = get_logger("security.audit")

    def log_event(self, event_type, details=None, severity="INFO"):
        self._log.log(getattr(__import__("logging"), severity.upper(), 20),
                      "AUDIT [%s] %s", event_type, details or {})

    def get_recent_events(self, n=20):
        return []


def get_submodule(alias):
    import logging
    get_logger("security").debug("get_submodule(%s): 扁平结构", alias)
    return None


def list_submodules():
    return {"shield": "AES加密/输入过滤", "safety": "自修改检测/递归守卫"}


def get_module_info():
    return {"package": "common.L4_0_engines.safety.security",
            "note": "flat module: _shield + _safety + runtime/security passthrough"}


def __getattr__(name):
    if name in _runtime_security_symbols or name in (
        "AISecurityDefense", "ThreatDetector", "SecurityMonitor"
    ):
        _ensure_runtime_security()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AESCipher", "RateLimiter", "SafeInputFilter",
    "SecureChannel", "get_secure_channel",
    "SelfModificationDetector", "RecursionGuard", "SelfHarmDetector",
    "AISecurityDefense", "ThreatDetector", "InputFilter",
    "SecurityMonitor", "AuditLogger",
    "ThreatLevel", "AttackType", "ThreatInfo",
    "AISecurityDefenseCore", "AIThreatAlertSystem",
    "AIBehaviorAnalyzer", "ModelIntegrityVerifier",
    "initialize_ai_security_defense", "get_ai_security_defense",
    "get_submodule", "list_submodules", "get_module_info",
]
