# -*- coding: utf-8 -*-
"""
AI安全防御核心子模块

包含：AISecurityDefenseCore + 全局实例获取函数
从 ai_security_defense.py 拆分，行数 ≤200
"""

import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class AISecurityDefenseCore(BaseModule):
    def __init__(self):
        from ..detection.behavior_analyzer import AIBehaviorAnalyzer
        from ..verification.integrity_verifier import ModelIntegrityVerifier
        from ..detection.alert_system import AIThreatAlertSystem
        
        self.behavior_analyzer = AIBehaviorAnalyzer()
        self.integrity_verifier = ModelIntegrityVerifier()
        self.alert_system = AIThreatAlertSystem()
        self.is_initialized = False
        self.defense_active = False

    async def initialize(self):
        logger.info("正在初始化AI安全防御系统...")
        try:
            self.is_initialized = True
            self.defense_active = True
            logger.info("AI安全防御系统初始化完成")
            return True
        except Exception as e:
            logger.error(f"AI安全防御系统初始化失败: {str(e)}")
            return False

    async def analyze_model_behavior(self, model_id: str,
                                     behavior_data: Dict[str, Any]
                                     ) -> Dict[str, Any]:
        if not self.defense_active:
            return {'defense_disabled': True}
        analysis_result = self.behavior_analyzer.analyze_behavior(
            model_id, behavior_data)
        if analysis_result.get('is_suspicious', False):
            await self._handle_suspicious_behavior(
                model_id, analysis_result)
        return analysis_result

    async def _handle_suspicious_behavior(self, model_id: str,
                                          analysis_result: Dict[str, Any]):
        from common.L1_0_definitions.types.threat_types import ThreatLevel, AttackType
        
        risk_score = analysis_result.get('risk_score', 0)
        if risk_score >= 0.9:
            threat_level = ThreatLevel.CRITICAL
        elif risk_score >= 0.7:
            threat_level = ThreatLevel.HIGH
        elif risk_score >= 0.5:
            threat_level = ThreatLevel.MEDIUM
        else:
            threat_level = ThreatLevel.LOW
        attack_patterns = analysis_result.get(
            'attack_patterns', [AttackType.UNKNOWN])
        attack_type = attack_patterns[0] if attack_patterns else AttackType.UNKNOWN
        await self.alert_system.generate_alert(
            threat_level=threat_level, attack_type=attack_type,
            description=f"检测到模型 {model_id} 可疑行为,"
                        f"风险分数: {risk_score:.2f}",
            source="behavior_analyzer", affected_components=[model_id],
            confidence=risk_score, context=analysis_result)

    def verify_model_integrity(self, model_id: str,
                               model_data: bytes) -> Dict[str, Any]:
        if not self.defense_active:
            return {'defense_disabled': True}
        return self.integrity_verifier.verify_model(model_id, model_data)

    def register_model(self, model_id: str, model_data: bytes) -> bool:
        return self.integrity_verifier.register_model(model_id, model_data)

    def get_recent_alerts(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self.alert_system.get_recent_alerts(limit)

    def enable_defense(self):
        self.defense_active = True
        logger.info("AI安全防御已启用")

    def disable_defense(self):
        self.defense_active = False
        logger.warning("AI安全防御已禁用")

    def get_status(self) -> Dict[str, Any]:
        return {
            'initialized': self.is_initialized,
            'defense_active': self.defense_active,
            'behavior_analyzer_baselines': len(
                self.behavior_analyzer.behavior_baseline),
            'registered_models': len(
                self.integrity_verifier.model_signatures),
            'total_alerts': len(self.alert_system.alert_history)
        }


_ai_security_defense = None


def get_ai_security_defense() -> AISecurityDefenseCore:
    global _ai_security_defense
    if _ai_security_defense is None:
        _ai_security_defense = AISecurityDefenseCore()
    return _ai_security_defense


async def initialize_ai_security_defense() -> bool:
    defense = get_ai_security_defense()
    return await defense.initialize()
