# -*- coding: utf-8 -*-
"""
AI威胁预警系统子模块

包含：AIThreatAlertSystem（生成和管理威胁预警）
从 ai_security_defense.py 拆分，行数 ≤200
"""

import asyncio
import logging
import time
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class AIThreatAlertSystem(BaseModule):
    def __init__(self):
        # [修复 2026-08-17 懒加载死引用] .threat_types 无实现 → 真实落点
        from common.L1_0_definitions.types.threat_types import ThreatInfo
        
        self.alert_history: List[ThreatInfo] = []
        self.max_history = 1000
        self.alert_callbacks: List[callable] = []

    async def generate_alert(
        self, threat_level, attack_type,
        description: str, source: str, affected_components: List[str],
        confidence: float = 0.8, context: Dict[str, Any] = None
    ):
        # [修复 2026-08-17 懒加载死引用] .threat_types 无实现 → 真实落点
        from common.L1_0_definitions.types.threat_types import ThreatInfo
        
        threat_info = ThreatInfo(
            threat_id=f"threat_{int(time.time() * 1000000)}",
            threat_level=threat_level, attack_type=attack_type,
            description=description, source=source,
            timestamp=time.time(), confidence=confidence,
            affected_components=affected_components,
            context=context or {})
        self.alert_history.append(threat_info)
        if len(self.alert_history) > self.max_history:
            self.alert_history = self.alert_history[-self.max_history:]
        log_message = (
            f"[{threat_level.value.upper()}] {description} (来源: {source})")
        if threat_level == ThreatLevel.CRITICAL:
            logger.critical(log_message)
        elif threat_level == ThreatLevel.HIGH:
            logger.error(log_message)
        elif threat_level == ThreatLevel.MEDIUM:
            logger.warning(log_message)
        else:
            logger.info(log_message)
        for callback in self.alert_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(threat_info)
                else:
                    callback(threat_info)
            except Exception as e:
                logger.error(f"预警回调执行失败: {str(e)}")
        return threat_info

    def get_recent_alerts(self, limit: int = 100,
                          threat_level=None):
        alerts = self.alert_history.copy()
        if threat_level:
            alerts = [a for a in alerts
                      if a.threat_level == threat_level]
        alerts.sort(key=lambda x: x.timestamp, reverse=True)
        alerts = alerts[:limit]
        return [{
            'threat_id': a.threat_id,
            'threat_level': a.threat_level.value,
            'attack_type': a.attack_type.value,
            'description': a.description,
            'source': a.source,
            'timestamp': a.timestamp,
            'confidence': a.confidence,
            'affected_components': a.affected_components,
            'handled': a.handled
        } for a in alerts]

    def register_alert_callback(self, callback: callable):
        if callback not in self.alert_callbacks:
            self.alert_callbacks.append(callback)
            logger.info("预警回调已注册")

    def unregister_alert_callback(self, callback: callable):
        if callback in self.alert_callbacks:
            self.alert_callbacks.remove(callback)
            logger.info("预警回调已注销")
