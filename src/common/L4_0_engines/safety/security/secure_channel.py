# -*- coding: utf-8 -*-
"""SecureChannel — E2EE 指令加密通道（公网蜂窝远程控制链路）

2026-08-22 公网蜂窝远程控制与加密安全专项落地。
目标：手机/无人机 ↔ 天道系统 经公网中继传输控制指令时，
- L2 内容保密：AES-256-GCM（随机 nonce + 认证标签），中继只见密文
- L3 防篡改：HMAC-SHA256 签名（独立签名密钥）
- L3 防重放：单调序号 + 时间窗（序号回退超窗拒绝）+ 时间戳容忍窗
- L3 防冒充：预置共享密钥（e2ee_key/hmac_key 配置驱动，后续可升级 ECDH 动态协商）

L8：cryptography 缺失 / 配置异常 / 验签失败 → 告警并返回 None，不崩溃、不静默明文。
配置：configs/systems/policy/security.yaml → security.channel 段（配置驱动，禁止硬编码密钥）。
"""


from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("Security.SecureChannel")

# 配置缺省时的开发占位密钥（正式部署必须配置独立密钥）
_PLACEHOLDER_E2EE = hashlib.sha256("tiandao_dev_e2ee".encode()).digest()
_PLACEHOLDER_HMAC = hashlib.sha256("tiandao_dev_hmac".encode()).digest()


def _load_channel_config() -> Dict[str, Any]:
    """读取 configs/systems/policy/security.yaml → security.channel 段（L8 缺失降级默认）"""
    cfg = {
        "e2ee_key": _PLACEHOLDER_E2EE,
        "hmac_key": _PLACEHOLDER_HMAC,
        "replay_window_s": 300,
        "ts_tolerance_s": 60,
        "payload_max_bytes": 65536,
        "placeholder": True,
    }
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        _p = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _p = _get_cfg("security", required=False)
        except Exception as e:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            logger.debug("_load_channel_config 执行失败: %s", e)
            _p = None
        if not _p:
            _p = str(path_canon.get_configs_dir("security.yaml"))
        if _p and os.path.exists(_p):
            with open(_p, "r", encoding="utf-8") as _f:
                _ch = (_yaml.safe_load(_f.read())
                       .get("security", {}).get("channel", {}) or {})
            _e = _ch.get("e2ee_key_hex", "") or ""
            _h = _ch.get("hmac_key_hex", "") or ""
            if len(_e) == 64:
                cfg["e2ee_key"] = bytes.fromhex(_e)
                cfg["placeholder"] = cfg["placeholder"] and False
            if len(_h) == 64:
                cfg["hmac_key"] = bytes.fromhex(_h)
            cfg["replay_window_s"] = float(_ch.get("replay_window_s", cfg["replay_window_s"]))
            cfg["ts_tolerance_s"] = float(_ch.get("ts_tolerance_s", cfg["ts_tolerance_s"]))
            cfg["payload_max_bytes"] = int(_ch.get("payload_max_bytes", cfg["payload_max_bytes"]))
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("channel 配置读取失败，使用默认: %s", _e)
    return cfg


class SecureChannel:
    """E2EE 指令加密通道（单实例/多次复用，维护序号状态防重放）"""

    def __init__(self):
        self._cfg = _load_channel_config()
        self._seq = 0
        self._last_seen: Dict[str, float] = {}  # device → last_seq 时间戳（防重放状态）
        self._last_seq_ts: Dict[str, float] = {}
        self._lock = __import__("threading").Lock()

    # ── 基础能力 ──

    @property
    def is_placeholder(self) -> bool:
        return bool(self._cfg.get("placeholder"))

    def _aes_encrypt(self, data: bytes) -> Optional[bytes]:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            nonce = os.urandom(12)
            ct = AESGCM(self._cfg["e2ee_key"]).encrypt(nonce, data, None)
            return nonce + ct
        except Exception as _e:  # noqa: BLE001 — L8
            logger.warning("AES-GCM 加密不可用: %s", _e)
            return None

    def _aes_decrypt(self, blob: bytes) -> Optional[bytes]:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            if not blob or len(blob) < 12 + 16:
                return None
            return AESGCM(self._cfg["e2ee_key"]).decrypt(blob[:12], blob[12:], None)
        except Exception as e:  # noqa: BLE001 — 认证失败视为无效
            logger.warning("_aes_decrypt 执行失败: %s", e)
            return None

    def _sign(self, payload: bytes) -> str:
        return hmac.new(self._cfg["hmac_key"], payload, hashlib.sha256).hexdigest()

    # ── 发送端：加密指令 ──

    def encrypt_command(self, payload: Dict[str, Any], device: str = "") -> Optional[Dict[str, Any]]:
        """指令加密：pack(ts, seq, body) → AES-GCM 密文 → HMAC 签名 → 信封

        返回信封 {v, ts, seq, ct, sig}；失败（加密不可用）返回 None（L8）。
        """
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if len(body) > self._cfg["payload_max_bytes"]:
                logger.warning("指令超出 payload_max_bytes=%d，拒绝加密", self._cfg["payload_max_bytes"])
                return None
            with self._lock:
                self._seq += 1
                seq = self._seq
            ts = int(time.time())
            pack = json.dumps({"ts": ts, "seq": seq, "b64": _b64(body)},
                              ensure_ascii=False).encode("utf-8")
            ct = self._aes_encrypt(pack)
            if ct is None:
                return None
            sig = self._sign(ct)
            return {"v": 1, "ts": ts, "seq": seq,
                    "ct": _b64(ct), "sig": sig, "dev": device}
        except Exception as _e:  # noqa: BLE001 — L8
            logger.warning("指令加密失败: %s", _e)
            return None

    # ── 接收端：解密 + 验签 + 防重放 ──

    def decrypt_verify(self, envelope: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """验签 → 时间窗 → 序号防重放 → AES-GCM 解密 → JSON body。

        任一步失败返回 None（L8 记录原因，调用方按无效指令拒绝）。
        """
        try:
            ct = _unb64(envelope.get("ct", ""))
            sig = envelope.get("sig", "")
            if not ct or not sig:
                return None
            # 1) 验签（防篡改）
            if not hmac.compare_digest(sig, self._sign(ct)):
                logger.warning("SecureChannel: 签名校验失败（疑似篡改）")
                return None
            # 2) 时间戳容忍窗
            ts = int(envelope.get("ts", 0))
            now = int(time.time())
            if abs(now - ts) > self._cfg["ts_tolerance_s"]:
                logger.warning("SecureChannel: 时间戳超容忍窗（ts=%d now=%d）", ts, now)
                return None
            # 3) 序号防重放
            seq = int(envelope.get("seq", 0))
            dev = str(envelope.get("dev", ""))
            with self._lock:
                last = self._last_seen.get(dev, 0)
                last_ts = self._last_seq_ts.get(dev, 0.0)
                if seq <= last and (now - last_ts) > self._cfg["replay_window_s"]:
                    logger.warning("SecureChannel: 序号回退超窗（seq=%d last=%d），疑似重放", seq, last)
                    return None
                if seq > last:
                    self._last_seen[dev] = seq
                    self._last_seq_ts[dev] = float(now)
            # 4) AES-GCM 解密
            pack = self._aes_decrypt(ct)
            if pack is None:
                logger.warning("SecureChannel: 密文解密失败")
                return None
            data = json.loads(pack.decode("utf-8"))
            # 包内 ts/seq 与信封一致校验（防拆包重放）
            if int(data.get("ts", 0)) != ts or int(data.get("seq", 0)) != seq:
                logger.warning("SecureChannel: 包内 ts/seq 与信封不一致")
                return None
            return json.loads(_unb64(data.get("b64", "")).decode("utf-8"))
        except Exception as _e:  # noqa: BLE001 — L8
            logger.warning("SecureChannel: 解密验证失败: %s", _e)
            return None

    def reset(self, device: str = ""):
        """重置指定设备防重放状态（设备重登/换绑时调用）"""
        with self._lock:
            self._last_seen.pop(device, None)
            self._last_seq_ts.pop(device, None)


def _b64(data: bytes) -> str:
    import base64
    return base64.b64encode(data).decode("ascii")


def _unb64(s: str) -> bytes:
    import base64
    return base64.b64decode(s.encode("ascii"))


# 单例（供服务端全局复用；设备级序号状态在 decrypt_verify 内按 dev 隔离）
_SECURE_CHANNEL: Optional[SecureChannel] = None


def get_secure_channel() -> SecureChannel:
    global _SECURE_CHANNEL
    if _SECURE_CHANNEL is None:
        _SECURE_CHANNEL = SecureChannel()
    return _SECURE_CHANNEL
