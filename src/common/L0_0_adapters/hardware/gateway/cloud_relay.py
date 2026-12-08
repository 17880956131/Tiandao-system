# -*- coding: utf-8 -*-
"""CloudRelay — 方案①厂商云通道（无人机蜂窝远程控制）

2026-08-22 公网蜂窝远程控制专项落地。三通道降级链的"厂商云"通道。

定位：无人机经厂商云平台（DJI 司空2 / 厂商云 API 等）接入，
      手机 App 走厂商云控制，天道系统通过厂商云 API 桥接。
      本模块为**通用厂商云适配器**（HTTP 驱动），真实接入时按厂商文档
      填 base_url/api_key/接口路径即可，无需改调用方。

硬约束：配置驱动（hardware_gateway.yaml cloud_api 段）/ L8（未配置/不可达 →
      available=False 如实降级，不 crash）/ 门控在 HardwareGateway 层统一执行
      （本后端只做通道传输，不做决策）。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("CloudRelay")


class CloudAPIBackend:
    """厂商云 API 适配器 — 通用 HTTP 驱动

    config:
      enabled   : 总开关（false → 通道不可用，如实降级）
      base_url  : 厂商云 API 基址（如 https://api.dji-cloud.com/...）
      api_key   : 厂商云密钥
      timeout_s : HTTP 超时
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self._enabled = bool(cfg.get("enabled", False))
        self._base_url = str(cfg.get("base_url", "") or "").strip()
        self._api_key = str(cfg.get("api_key", "") or "")
        self._timeout = float(cfg.get("timeout_s", 5.0))
        self._last_probe = 0.0
        self._probe_ok = False

    # ── 可用性探测（L8：未配置/不可达 → False，不 crash）──

    def available(self, refresh: bool = False) -> bool:
        if not self._enabled or not self._base_url:
            return False
        if not refresh and time.time() - self._last_probe < 30:
            return self._probe_ok
        self._last_probe = time.time()
        try:
            import httpx
            r = httpx.get(self._base_url.rstrip("/") + "/health",
                          timeout=self._timeout)
            self._probe_ok = r.status_code < 500
        except Exception as _e:  # noqa: BLE001 — 网络不可达/厂商未就绪
            logger.debug("厂商云探测失败: %s", _e)
            self._probe_ok = False
        return self._probe_ok

    def device_info(self) -> Dict[str, Any]:
        return {"source": "cloud_api", "available": self.available(),
                "base_url": self._base_url or "(未配置)"}

    # ── 控制下行（通用厂商云动作透传）──

    def control(self, action: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """向厂商云下发动作指令。

        返回统一格式：{"ok": bool, "result": {厂商原始响应}}。
        未配置/不可达 → {"ok": False, "error": ...}（L8 降级，不抛异常）。
        """
        params = params or {}
        if not self.available():
            return {"ok": False, "error": "厂商云不可用（未配置或不可达）",
                    "available": False}
        try:
            import httpx
            payload = {"action": action, "params": params,
                       "ts": int(time.time())}
            headers = {}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            r = httpx.post(self._base_url.rstrip("/") + "/control",
                           json=payload, headers=headers, timeout=self._timeout)
            if r.status_code >= 400:
                return {"ok": False, "error": f"厂商云返回 {r.status_code}: {r.text[:120]}",
                        "available": True}
            try:
                result = r.json()
            except Exception:
                result = {"raw": r.text[:200]}
            return {"ok": True, "available": True, "result": result}
        except Exception as e:  # noqa: BLE001 — L8
            return {"ok": False, "error": f"厂商云调用异常: {e}", "available": False}


def _load_cloud_cfg(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """读取 hardware_gateway.yaml → cloud_api 段（配置驱动）"""
    cfg = {"enabled": False, "base_url": "", "api_key": "", "timeout_s": 5.0}
    try:
        from common.L2_0_tools.path.canon import path_canon
        import yaml as _yaml
        if config:
            _d = config
        else:
            _p = path_canon.get_configs_dir("hardware_gateway.yaml")
            _d = _yaml.safe_load(_p.read_text(encoding="utf-8")) if _p and _p.exists() else {}
        _c = _d.get("hardware_gateway", {}).get("cloud_api") or _d.get("cloud_api") or {}
        if _c:
            cfg["enabled"] = bool(_c.get("enabled", False))
            cfg["base_url"] = str(_c.get("base_url", "") or "")
            cfg["api_key"] = str(_c.get("api_key", "") or "")
            cfg["timeout_s"] = float(_c.get("timeout_s", 5.0))
    except Exception as _e:  # noqa: BLE001 — L8
        logger.debug("cloud_api 配置读取失败，使用默认: %s", _e)
    return cfg
