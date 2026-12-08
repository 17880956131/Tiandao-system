"""
platform.py
完整的商业化认知平台
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from typing import Dict

from common.L4_0_engines.cognitive.security.auth import PhysicalKeyAuth
from common.L4_0_engines.cognitive.security.engine import AsyncParallelEngine
from common.L4_0_engines.cognitive.security.maintenance import SelfMaintenanceSystem
from common.L4_0_engines.cognitive.security.matrix import IsolatedServiceMatrixL422

_l = logging.getLogger(__name__)


class CommercialCognitivePlatform(BaseModule):
    """
    完整的商业化认知平台
    """

    def __init__(self):
        self.key_auth = PhysicalKeyAuth()
        self.service_matrix = IsolatedServiceMatrixL422()
        self.engine = AsyncParallelEngine(
            max_workers=100,
            service_matrix=self.service_matrix
        )
        self.maintenance = SelfMaintenanceSystem(self.service_matrix)

        self.engine.start()
        self.maintenance.start()

        print("🏢 商业化认知平台启动")
        print("   物理密钥认证 | 数据隔离 | 异步并行 | 自维护")

    def authenticate_with_key(self, key_id: str, signature: bytes, challenge: bytes):
        """使用物理密钥认证"""
        success, session_token = self.key_auth.authenticate(key_id, signature, challenge)
        if success:
            return session_token
        return None

    def process(self, session_token: str, user_id: str, input_data):
        """处理请求"""
        valid, key_id = self.key_auth.verify_session(session_token)
        if not valid:
            return {'error': '未认证或会话过期'}

        request = {
            'request_id': hashlib.md5(f"{user_id}{time.time()}".encode()).hexdigest(),
            'user_id': user_id,
            'input_data': input_data
        }

        return self.engine.submit_sync(request)

    def get_stats(self) -> Dict:
        """获取系统统计"""
        return {
            'engine': self.engine.get_stats(),
            'active_sessions': len(self.key_auth.active_sessions),
            'user_dbs': len(self.service_matrix.user_dbs)
        }


__all__ = ['CommercialCognitivePlatform']
