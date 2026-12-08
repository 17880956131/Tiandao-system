# -*- coding: utf-8 -*-
"""天盾安全核心 — AES加密封装 + 输入过滤 + 速率限制"""

import hashlib
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

from common.L3_0_base import BaseSecurityModule

logger = logging.getLogger("Security.Shield")


# ── 配置驱动：读 configs/systems/policy/security.yaml（cipher 段），L8 缺失降级占位 ──
_PLACEHOLDER_KEY = hashlib.sha256("tiandao_dev_placeholder".encode()).digest()


def _load_cipher_key() -> Tuple[bytes, bool]:
    """读取 cipher 密钥（配置驱动，禁止硬编码）。

    返回 (key32, is_placeholder)。configs/systems/policy/security.yaml 缺失或 key_hex 空 →
    使用开发占位密钥并标记 placeholder（正式部署必须配置独立密钥）。
    """
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        _cfg = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _cfg = _get_cfg("security", required=False)
        except Exception as e:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            logger.debug("_load_cipher_key 执行失败: %s", e)
            _cfg = None
        if not _cfg:
            _cfg = str(path_canon.get_configs_dir("security.yaml"))
        if _cfg and os.path.exists(_cfg):
            with open(_cfg, "r", encoding="utf-8") as _f:
                _data = _yaml.safe_load(_f.read()) or {}
            _key_hex = (_data.get("security", {}).get("cipher", {}) or {}).get("key_hex", "") or ""
            if len(_key_hex) == 64:
                return bytes.fromhex(_key_hex), False
            if _key_hex:
                logger.warning("cipher.key_hex 长度非法（需 64 hex），使用占位密钥")
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("cipher 配置读取失败，使用占位密钥: %s", _e)
    return _PLACEHOLDER_KEY, True


class AESCipher(BaseSecurityModule):
    """AES-256-GCM 加密封装（配置驱动密钥 + 随机 nonce + 认证标签）。

    2026-08-22 安全加固：Fernet → AES-GCM（随机 nonce，语义安全）；
    密钥配置驱动（configs/systems/policy/security.yaml cipher.key_hex），替换原硬编码默认。
    ImportError 降级不再返回不可解密的 hash（原实现静默损坏数据），
    改为 L8 告警 + 返回 None（调用方按不可用处理，不静默明文）。
    """

    def __init__(self, key: bytes = None):
        if key is not None:
            self._key = key[:32].ljust(32, b'\x00')
            self._placeholder = False
        else:
            self._key, self._placeholder = _load_cipher_key()

    def _gcm(self):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        return AESGCM(self._key)

    def encrypt(self, data: bytes) -> Optional[bytes]:
        """AES-GCM 加密：返回 nonce(12) + 密文 + tag(16) 拼接，None=不可用（L8）"""
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            nonce = os.urandom(12)
            ct = AESGCM(self._key).encrypt(nonce, data, None)
            return nonce + ct
        except ImportError as e:
            logger.debug("encrypt 执行失败: %s", e)
            logger.warning("cryptography 不可用：AES-GCM 加密降级不可用（不静默明文）")
            return None
        except Exception as _e:  # noqa: BLE001 — L8
            logger.warning("AES-GCM 加密失败: %s", _e)
            return None

    def decrypt(self, encrypted: bytes) -> Optional[bytes]:
        """AES-GCM 解密：输入为 encrypt() 输出（nonce||ct||tag），失败返回 None"""
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            if not encrypted or len(encrypted) < 12 + 16:
                return None
            nonce, ct = encrypted[:12], encrypted[12:]
            return AESGCM(self._key).decrypt(nonce, ct, None)
        except Exception as _e:  # noqa: BLE001 — 认证失败/依赖缺失均视为不可解密
            logger.debug("AES-GCM 解密失败: %s", _e)
            return None

    @property
    def is_placeholder(self) -> bool:
        """是否使用占位密钥（开发验证用；正式部署应配置独立密钥）"""
        return self._placeholder

    def encrypt_weights(self, weights: Dict[str, Any]) -> Tuple[Optional[bytes], str]:
        import pickle
        data = pickle.dumps(weights)
        encrypted = self.encrypt(data)
        checksum = hashlib.sha256(encrypted if encrypted is not None else b"").hexdigest()[:16]
        return encrypted, checksum

    def decrypt_weights(self, encrypted: bytes) -> Optional[Dict[str, Any]]:
        decrypted = self.decrypt(encrypted)
        if decrypted is None:
            return None
        try:
            import pickle
            return pickle.loads(decrypted)
        except Exception as e:
            logger.warning("decrypt_weights 执行失败: %s", e)
            return None


class RateLimiterShield(BaseSecurityModule):
    def __init__(self, max_per_second: float = 100.0):
        self._max_rate = max_per_second
        self._window = 1.0
        self._timestamps: list = []

    def allow(self) -> bool:
        now = time.time()
        self._timestamps = [t for t in self._timestamps
                            if now - t < self._window]
        if len(self._timestamps) < self._max_rate:
            self._timestamps.append(now)
            return True
        return False

    def current_rate(self) -> float:
        now = time.time()
        self._timestamps = [t for t in self._timestamps
                            if now - t < self._window]
        return len(self._timestamps) / max(self._window, 0.001)


# [阶段2 修复] 兼容别名 — __init__.py 导入 RateLimiter,
# 实际类名为 RateLimiterShield,添加别名保持兼容
RateLimiter = RateLimiterShield


class InputFilter(BaseSecurityModule):
    _DANGEROUS_PATTERNS = [
        "__import__", "eval(", "exec(", "compile(", "open(", "os.",
        "subprocess", "__builtins__", "__globals__", "__getattribute__",
    ]

    @classmethod
    def filter(cls, text: str) -> Tuple[str, bool]:
        lower = text.lower()
        for pattern in cls._DANGEROUS_PATTERNS:
            if pattern in lower:
                logger.warning("输入过滤: 检测到危险模式 %s", pattern)
                return "", False
        return text, True

    @classmethod
    def is_safe(cls, text: str) -> bool:
        _, safe = cls.filter(text)
        return safe
