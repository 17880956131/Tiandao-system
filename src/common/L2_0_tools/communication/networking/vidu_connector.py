# -*- coding: utf-8 -*-
"""Vidu 开放平台视频生成后端（生数科技）— 经统一 ExternalBackend 接口接入。

定位（诚实边界，2026-12-07 实测修正）：
  - **异步线** :class:`ViduVideoBackend` —— 任务制云端视频生成：POST 提交 →
    task_id → 轮询 → 视频 URL（约 1–5 分钟，URL 有效期 24h），realtime=False。
  - **实时线** :class:`ViduRealtimeBackend` —— S2-Avatar 实时交互：
    POST ``/live/s_avatar/realtime`` 创建 live 会话（返回 live/rtc/client_secret），
    再经 WebSocket + AliRTC 推流；model 取值 vidu-s1/s2/s3。不连 RTC 不推流时
    平台 ``billed_seconds=0``，实测零费用。本类只做 HTTP 编排，不实现 WS/RTC。
  - 国内环境 host ``api.vidu.cn``，海外 ``api.vidu.com``，Key 与环境必须匹配。
  - 标准库 urllib 实现，零第三方依赖；不重写任何视频/口型算法。

密钥安全：api_key 仅来自构造参数或环境变量 ``VIDU_API_KEY``，本文件不写明文。
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.external_backend.protocol import ExternalBackend

_logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.vidu.com"
_CREATE_PATH = "/ent/v2/text2video"
_QUERY_PATH = "/ent/v2/tasks/{task_id}/creations"

# 官方文档登记的模型（接入时快照，新增模型以平台文档为准）。
SUPPORTED_MODELS: List[str] = [
    "viduq3-turbo", "viduq3-pro",
    "viduq2-pro-fast", "viduq2-pro", "viduq2-turbo",
    "viduq1", "viduq1-classic",
]

_TERMINAL_STATES = {"success", "failed"}

# 实时 S2-Avatar 线（2026-12-07 官方 quickstart + 实测对齐）。
_REALTIME_DEFAULT_BASE_URL = "https://api.vidu.cn"
_REALTIME_CREATE_PATH = "/live/s_avatar/realtime"
_REALTIME_WS_PATH = "/live/ws/live/connect"
REALTIME_MODELS: List[str] = ["vidu-s1", "vidu-s2", "vidu-s3"]


class ViduVideoBackend(ExternalBackend):
    """Vidu 异步文生视频后端，统一外部后端接口的具体适配层。"""

    BACKEND_KIND = "vidu_video_generation"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
        default_model: str = "viduq3-turbo",
        poll_interval_s: float = 8.0,
        wait_timeout_s: float = 360.0,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name or self.BACKEND_KIND, config)
        self._api_key = api_key or os.environ.get("VIDU_API_KEY", "")
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._timeout = float(timeout)
        self.default_model = default_model if default_model in SUPPORTED_MODELS else "viduq3-turbo"
        self.poll_interval_s = float(poll_interval_s)
        self.wait_timeout_s = float(wait_timeout_s)
        self._available = bool(self._api_key)
        if not self._available:
            _logger.info("Vidu 未配置 api_key（环境变量 VIDU_API_KEY 为空），后端不可用")

    # ── ExternalBackend 契约 ─────────────────────────────────────────

    def is_available(self) -> bool:
        # 只反映密钥是否就绪，不在构造/探测期发起网络请求。
        return self._available

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "domain": "video_generation",
            "provider": "vidu",
            "realtime": False,
            "streaming": False,
            "async_task": True,
            "network": True,
            "latency_class": "minutes",
            "models": list(SUPPORTED_MODELS),
            "default_model": self.default_model,
            "result_url_ttl_hours": 24,
        }

    def degraded_reason(self) -> str:
        return "" if self._available else "未配置 VIDU_API_KEY，Vidu 云端视频生成不可用"

    def _initialize(self) -> None:
        return None

    def _shutdown(self) -> None:
        return None

    # ── HTTP 编排 ────────────────────────────────────────────────────

    def _request(self, method: str, path: str,
                 body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("Vidu api_key 未配置，无法发起请求")
        data = None
        headers = {"Authorization": "Token " + self._api_key}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self._base_url + path, data=data,
                                     headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                payload = resp.read().decode("utf-8", "replace")
                return json.loads(payload) if payload else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(err_body)
            except (ValueError, TypeError):
                parsed = {"http_status": exc.code, "raw": err_body[:300]}
            parsed.setdefault("http_status", exc.code)
            return parsed

    def create_text2video(
        self,
        prompt: str,
        model: Optional[str] = None,
        duration: int = 5,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        audio: bool = False,
        seed: Optional[int] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """提交文生视频任务，返回平台响应（含 task_id / state / credits）。"""
        payload: Dict[str, Any] = {
            "model": model or self.default_model,
            "prompt": prompt,
            "duration": int(duration),
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "audio": bool(audio),
        }
        if seed:
            payload["seed"] = int(seed)
        payload.update(extra)
        return self._request("POST", _CREATE_PATH, payload)

    def query_creation(self, task_id: str) -> Dict[str, Any]:
        """查询任务 creations（state + 视频 URL 列表）。"""
        return self._request("GET", _QUERY_PATH.format(task_id=task_id))

    def wait_for_creation(self, task_id: str,
                         poll_interval_s: Optional[float] = None,
                         timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """轮询直到 success/failed 或超时；超时返回最后一次状态。"""
        interval = self.poll_interval_s if poll_interval_s is None else float(poll_interval_s)
        deadline = self.wait_timeout_s if timeout_s is None else float(timeout_s)
        start = time.monotonic()
        last: Dict[str, Any] = {}
        while time.monotonic() - start <= deadline:
            last = self.query_creation(task_id)
            if str(last.get("state", "")) in _TERMINAL_STATES:
                return last
            time.sleep(interval)
        last.setdefault("state", "timeout")
        return last


class ViduRealtimeBackend(ExternalBackend):
    """Vidu S2-Avatar 实时会话后端（仅 HTTP 编排，不含 WS/RTC 媒体推流）。

    诚实边界：
      - :meth:`create_realtime` 只负责创建 live 会话并返回平台下发的
        live/rtc/client_secret；真正的 WebSocket 信令与 AliRTC 音视频推流由
        客户端（浏览器/本地信令层）完成，本类不引入 websocket/webrtc 依赖。
      - 创建后若不连 RTC 推流，平台不产生计费（实测 billed_seconds=0）；
        一旦推流即按 S2 实时单价计费，成本闸由上层路由统一控制。
    """

    BACKEND_KIND = "vidu_realtime_avatar"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
        default_model: str = "vidu-s2",
        default_call_mode: str = "audio",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name or self.BACKEND_KIND, config)
        self._api_key = api_key or os.environ.get("VIDU_API_KEY", "")
        self._base_url = (base_url or _REALTIME_DEFAULT_BASE_URL).rstrip("/")
        self._timeout = float(timeout)
        self.default_model = default_model if default_model in REALTIME_MODELS else "vidu-s2"
        self.default_call_mode = default_call_mode if default_call_mode in ("audio", "video") else "audio"
        self._available = bool(self._api_key)
        if not self._available:
            _logger.info("Vidu 未配置 api_key（环境变量 VIDU_API_KEY 为空），实时后端不可用")

    # ── ExternalBackend 契约 ─────────────────────────────────────────

    def is_available(self) -> bool:
        # 只反映密钥是否就绪，不在构造/探测期发起网络请求。
        return self._available

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "domain": "realtime_avatar",
            "provider": "vidu",
            "realtime": True,
            "streaming": True,
            "async_task": False,
            "network": True,
            "latency_class": "subsecond",
            "models": list(REALTIME_MODELS),
            "default_model": self.default_model,
            "call_modes": ["audio", "video"],
            "rtc": "artc",
            "billed_only_when_publishing": True,
        }

    def degraded_reason(self) -> str:
        return "" if self._available else "未配置 VIDU_API_KEY，Vidu 实时 Avatar 不可用"

    def _initialize(self) -> None:
        return None

    def _shutdown(self) -> None:
        return None

    # ── HTTP 编排 ────────────────────────────────────────────────────

    def auth_headers(self) -> Dict[str, str]:
        """实时握手/HTTP 鉴权头（凭证走头，不进 query；放 query 会 401）。"""
        if not self._api_key:
            raise RuntimeError("Vidu api_key 未配置，无法构造鉴权头")
        return {"Authorization": "Token " + self._api_key}

    def create_realtime(
        self,
        image_uri: str,
        persona: str = "",
        character_id: Optional[str] = None,
        model: Optional[str] = None,
        call_mode: Optional[str] = None,
        avatar_name: Optional[str] = None,
        voice: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """创建实时 live 会话，返回平台响应（含 live.id / rtc / client_secret）。

        ``image_uri`` 必须是真实可公网访问的图片地址，否则平台返回 500。
        """
        if not self._api_key:
            raise RuntimeError("Vidu api_key 未配置，无法创建实时会话")
        avatar: Dict[str, Any] = {
            "persona": persona or "",
            "image_uri": image_uri,
            "name": avatar_name or "",
        }
        if voice is not None:
            avatar["voice"] = voice
        body: Dict[str, Any] = {
            "call_mode": call_mode or self.default_call_mode,
            "model": model or self.default_model,
            "avatar": avatar,
        }
        if character_id is not None:
            body["character_id"] = str(character_id)
        body.update(extra)

        data = json.dumps(body).encode("utf-8")
        headers = self.auth_headers()
        headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self._base_url + _REALTIME_CREATE_PATH, data=data,
            headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                payload = resp.read().decode("utf-8", "replace")
                return json.loads(payload) if payload else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(err_body)
            except (ValueError, TypeError):
                parsed = {"http_status": exc.code, "raw": err_body[:300]}
            parsed.setdefault("http_status", exc.code)
            return parsed

    def build_ws_url(self, live_id: str, conn_id: str) -> str:
        """拼接实时信令 WS 地址（仅 query 带 live_id/conn_id，凭证走握手头）。"""
        query = "?live_id={}&conn_id={}".format(
            urllib.parse.quote(str(live_id)), urllib.parse.quote(str(conn_id)))
        return self._base_url.replace("https://", "wss://", 1) + _REALTIME_WS_PATH + query


__all__ = [
    "ViduVideoBackend",
    "ViduRealtimeBackend",
    "SUPPORTED_MODELS",
    "REALTIME_MODELS",
]
