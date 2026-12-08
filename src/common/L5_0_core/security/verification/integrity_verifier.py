# -*- coding: utf-8 -*-
"""
模型完整性校验子模块

包含：ModelIntegrityVerifier（确保模型未被篡改）
从 ai_security_defense.py 拆分，行数 ≤200
"""

import hashlib
import logging
import time
from typing import Dict, Any, Set

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule
class ModelIntegrityVerifier(BaseModule):
    def __init__(self):
        self.model_signatures: Dict[str, str] = {}
        self.whitelist_hashes: Set[str] = set()
        self.last_verified: Dict[str, float] = {}

    def calculate_hash(self, model_data: bytes) -> str:
        return hashlib.sha256(model_data).hexdigest()

    def register_model(self, model_id: str, model_data: bytes) -> bool:
        try:
            model_hash = self.calculate_hash(model_data)
            self.model_signatures[model_id] = model_hash
            self.whitelist_hashes.add(model_hash)
            self.last_verified[model_id] = time.time()
            logger.info(f"模型已注册: {model_id}")
            return True
        except Exception as e:
            logger.error(f"模型注册失败: {str(e)}")
            return False

    def verify_model(self, model_id: str,
                     model_data: bytes) -> Dict[str, Any]:
        try:
            current_hash = self.calculate_hash(model_data)
            if current_hash in self.whitelist_hashes:
                return {'status': 'trusted', 'confidence': 1.0,
                        'hash': current_hash}
            if model_id in self.model_signatures:
                if self.model_signatures[model_id] == current_hash:
                    self.last_verified[model_id] = time.time()
                    return {'status': 'verified', 'confidence': 0.95,
                            'hash': current_hash}
            deep_check_passed = self._deep_integrity_check(model_data)
            return {
                'status': 'suspicious' if not deep_check_passed
                else 'unverified',
                'confidence': 0.5 if deep_check_passed else 0.1,
                'hash': current_hash,
                'warning': 'Model integrity verification failed'
            }
        except Exception as e:
            logger.error(f"模型验证失败: {str(e)}")
            return {'status': 'error', 'confidence': 0.0, 'error': str(e)}

    def _deep_integrity_check(self, model_data: bytes) -> bool:
        try:
            if len(model_data) < 100:
                return False
            suspicious_patterns = [
                b'eval(', b'exec(', b'__import__', b'subprocess',
            ]
            for pattern in suspicious_patterns:
                if pattern in model_data:
                    return False
            return True
        except Exception:
            return False
