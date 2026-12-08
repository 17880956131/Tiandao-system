# -*- coding: utf-8 -*-
"""安全子系统 - 天盾防御模块"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import os
import shutil
import time
import base64
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from cryptography.fernet import Fernet

    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False


class DefenseShield(BaseModule):
    _tiandao_meta = {
        "name": "tiandun_shield",
        "brain_region": "prefrontal_shield",
        "brain_function": "前额叶防护盾 — 关键词匹配与基础防护",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "check",
        "description": "关键词匹配与基础防护盾",
    }

    def __init__(self, encryption_password: Optional[bytes] = None):
        self._blocked_patterns: list[str] = [
            "sql injection",
            "drop table",
            "union select",
            "<script>",
            "javascript:",
            "onerror=",
            "../",
            "%2e%2e%2f",
            "eval(",
            "exec(",
            "__import__",
            "os.system",
            "subprocess.",
        ]
        self._whitelisted_ips: set = set()
        self._request_counts: Dict[str, Tuple[int, float]] = {}
        self._max_requests_per_window = 60
        self._window_seconds = 60.0
        self._block_count = 0
        self._pass_count = 0

        self._encryption_key: Optional[bytes] = None
        self._fernet: Any = None
        if HAS_CRYPTO:
            if encryption_password:
                key = hashlib.sha256(encryption_password).digest()
                self._encryption_key = base64.urlsafe_b64encode(key)
            else:
                self._encryption_key = Fernet.generate_key()
            self._fernet = Fernet(self._encryption_key)
        self._encrypted_weights: Dict[str, bytes] = {}

    def filter_input(self, content: str) -> Tuple[bool, str]:
        content_lower = content.lower()
        for pattern in self._blocked_patterns:
            if pattern in content_lower:
                self._block_count += 1
                logger.warning("shield blocked input matching '%s'", pattern)
                return False, f"blocked: pattern '{pattern}' detected"
        self._pass_count += 1
        return True, "passed"

    def check_rate_limit(self, requester_id: str) -> bool:
        now = time.time()
        count, window_start = self._request_counts.get(requester_id, (0, now))
        if now - window_start > self._window_seconds:
            count = 1
            window_start = now
        else:
            count += 1

        self._request_counts[requester_id] = (count, window_start)

        if len(self._request_counts) > 1000:
            stale = [
                k
                for k, (c, ws) in self._request_counts.items()
                if now - ws > self._window_seconds * 3
            ]
            for k in stale:
                self._request_counts.pop(k, None)

        return count <= self._max_requests_per_window

    def encrypt_weights(self, name: str, weights: np.ndarray) -> bool:
        if not HAS_CRYPTO or self._fernet is None:
            logger.warning(
                "cryptography not available, weight encryption skipped"
            )
            return False
        try:
            token = self._fernet.encrypt(weights.tobytes())
            self._encrypted_weights[name] = token
            return True
        except Exception as e:
            logger.error("weight encryption failed: %s", e)
            return False

    def decrypt_weights(
        self, name: str, shape: Tuple[int, ...]
    ) -> Optional[np.ndarray]:
        token = self._encrypted_weights.get(name)
        if token is None or self._fernet is None:
            return None
        try:
            plain = self._fernet.decrypt(token)
            return np.frombuffer(plain, dtype=np.float32).reshape(shape)
        except Exception as e:
            logger.error("weight decryption failed: %s", e)
            return None

    def disaster_recovery(self, checkpoint_dir: str, target_dir: str) -> bool:
        if not os.path.isdir(checkpoint_dir):
            logger.error(
                "recovery: checkpoint dir not found: %s", checkpoint_dir
            )
            return False
        try:
            if os.path.exists(target_dir):
                backup = target_dir + ".recovery_bak"
                if os.path.exists(backup):
                    shutil.rmtree(backup)
                shutil.move(target_dir, backup)

            shutil.copytree(checkpoint_dir, target_dir)
            logger.info(
                "disaster recovery: restored from %s to %s",
                checkpoint_dir,
                target_dir,
            )
            return True
        except Exception as e:
            logger.error("disaster recovery failed: %s", e)
            return False

    def get_shield_report(self) -> Dict[str, Any]:
        return {
            "total_checks": self._block_count + self._pass_count,
            "blocked": self._block_count,
            "passed": self._pass_count,
            "patterns_active": len(self._blocked_patterns),
            "rate_limit_window": f"{self._max_requests_per_window}/{self._window_seconds}s",
            "encrypted_keys": len(self._encrypted_weights),
            "encryption_active": HAS_CRYPTO and self._fernet is not None,
        }


__all__ = ["DefenseShield"]

TiandunShield = DefenseShield  # [品牌兼容] 旧名别名指向同一类（新代码请用 DefenseShield）
