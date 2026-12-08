# -*- coding: utf-8 -*-
"""
云台执行后端 — Camera PTZ Executor (ONVIF)

[2026-10-26] 买监控摄像头的第二块目的：行动规划与测试（视觉感知 → 模型决策 → 行动控制闭环）。
摄像头云台（PTZ）即现成执行器：模型看画面 → 决策（目标偏移 → 转向）→ 云台转动 → 回看验证。

本后端 = 云台动作的 ONVIF 翻译层：
  动作域（统一抽象）        → ONVIF SOAP（WS-UsernameToken 认证）
  left/right/up/down/stop   → ContinuousMove + Stop（PanTilt 速度矢量）
  pan_to/tilt_to            → AbsoluteMove（预留，视设备支持）

禁假纪律：
  - ONVIF 未开启/不可达 → probe 返回 unavailable，执行动作返回 success=False + 原因，
    绝不伪造"动作已执行"。虚拟执行器（虚拟底盘）只用于链路逻辑测试，不冒充真实行动。

组件依赖：requests（已装 2.34.2）；不使用 python-onvif（零额外依赖，SOAP 手工构造）。
"""

from __future__ import annotations

import base64
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import requests
    _REQUESTS_AVAILABLE = True
except Exception:  # pragma: no cover
    _REQUESTS_AVAILABLE = False

# ONVIF 命名空间
_NS_DEV = "http://www.onvif.org/ver10/device/wsdl"
_NS_MEDIA = "http://www.onvif.org/ver10/media/wsdl"
_NS_PTZ = "http://www.onvif.org/ver20/ptz/wsdl"
_NS_SOAP = "http://www.w3.org/2003/05/soap-envelope"


@dataclass
class PtzActionResult:
    """云台动作执行结果（对齐 action_executor.ExecutionResult 语义）"""
    success: bool
    message: str
    duration_ms: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.success


class CameraPtzExecutor:
    """ONVIF 云台执行后端 — 配置驱动（URL/凭据来自 device_manager.yaml 的 camera_ptz 设备）"""

    ACTIONS = ("left", "right", "up", "down", "stop", "pan_to", "tilt_to", "home")

    def __init__(
        self,
        onvif_url: Optional[str] = None,
        username: str = "admin",
        password: str = "",
        timeout: float = 5.0,
        device_id: str = "camera_ptz",
    ) -> None:
        self._url = (onvif_url or "").rstrip("/")
        self._username = username
        self._password = password
        self._timeout = timeout
        self._device_id = device_id
        self._available: Optional[bool] = None
        self._profile_token: Optional[str] = None
        self._reason: str = ""
        self._probe_ts: Optional[float] = None
        # [R8-B2 2026-10-27] 转动状态暴露：_ptz_moving_until = 最近一次转动/稳定窗口
        # 截止时间戳（is_moving() 判据）。此前无状态暴露——感知/训练侧无法感知"正在转动"
        # （P898 挂账）；现供 rotating 打标与频控前置（先于任何 camera_look_* 触发源上线）。
        self._ptz_moving_until: float = 0.0

    # ── 探测与可用性 ──────────────────────────────────────────────
    def probe(self, force: bool = False) -> Dict[str, Any]:
        """探测 ONVIF 可用性（GetSystemDateAndTime 无需认证 → 服务存在性）。
        返回状态字典；probe 失败绝不误报可用。"""
        if self._available is not None and not force:
            return self.status()
        if not _REQUESTS_AVAILABLE:
            self._available = False
            self._reason = "requests 缺失"
            return self.status()
        if not self._url:
            self._available = False
            self._reason = "onvif_url 未配置（请在 device_manager.yaml camera_ptz 设备填写）"
            return self.status()
        soap = (
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<s:Envelope xmlns:s="{_NS_SOAP}">'
            f"<s:Body><GetSystemDateAndTime xmlns=\"{_NS_DEV}\"/></s:Body></s:Envelope>"
        )
        try:
            resp = requests.post(
                self._url,
                data=soap,
                headers={"Content-Type": 'application/soap+xml; charset="utf-8"'},
                timeout=self._timeout,
            )
            ok = resp.status_code in (200, 500) and b"GetSystemDateAndTimeResponse" in resp.content
            self._available = ok
            self._reason = "" if ok else f"ONVIF 无响应（HTTP {resp.status_code}，可能未在 App 开启 ONVIF）"
            self._probe_ts = time.time()
        except Exception as e:  # noqa: BLE001 — 网络异常诚实上报
            self._available = False
            self._reason = f"ONVIF 不可达: {e}"
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "device": self._device_id,
            "available": self._available,
            "reason": self._reason,
            "url": self._url or "(未配置)",
            "probe_ts": self._probe_ts,
        }

    # ── 转动状态暴露（[R8-B2] 供感知/训练侧 rotating 打标与频控前置）──
    def _mark_moving(self, run_s: float, settle_s: float = 0.5) -> None:
        """记录转动窗口：转动 run_s 秒 + settle_s 画面稳定期后视为静止。
        由真实动作路径（_continuous_move/_absolute_move）调用，纯时间语义，零模拟。"""
        self._ptz_moving_until = time.time() + max(0.0, run_s) + settle_s

    def is_moving(self) -> bool:
        """当前是否处于转动/画面稳定窗口内（真实状态：转动进行中或刚停止未稳定）。"""
        return time.time() < self._ptz_moving_until

    # ── 认证（WS-UsernameToken PasswordDigest）────────────────────
    def _soap_headers(self) -> List[str]:
        nonce = uuid.uuid4().bytes
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        digest = base64.b64encode(
            hashlib.sha1(nonce + created.encode() + self._password.encode()).digest()
        ).decode()
        token = (
            f'<wsse:Security xmlns:wsse="http://docs.oasis-open.org/wss/2004/01/'
            f'oasis-200401-wss-wssecurity-secext-1.0.xsd">'
            f'<wsse:UsernameToken>'
            f"<wsse:Username>{self._username}</wsse:Username>"
            f'<wsse:Password Type="http://docs.oasis-open.org/wss/2004/01/'
            f'oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</wsse:Password>'
            f"<wsse:Nonce>{base64.b64encode(nonce).decode()}</wsse:Nonce>"
            f"<wsu:Created xmlns:wsu=\"http://docs.oasis-open.org/wss/2004/01/"
            f"oasis-200401-wss-wssecurity-utility-1.0.xsd\">{created}</wsu:Created>"
            f"</wsse:UsernameToken></wsse:Security>"
        )
        return [token]

    def _post(self, body: str) -> Optional[requests.Response]:
        if not self._available:
            # 未探测时先探测一次（不冒充可用）
            self.probe()
            if not self._available:
                return None
        headers = {"Content-Type": 'application/soap+xml; charset="utf-8"'}
        tokens = self._soap_headers()
        envelope = (
            f'<s:Envelope xmlns:s="{_NS_SOAP}" xmlns:a="http://www.w3.org/2005/08/addressing">'
            f"<s:Header>{tokens[0]}"
            f'<a:Action s:mustUnderstand="1"></a:Action></s:Header><s:Body>{body}</s:Body></s:Envelope>'
        )
        try:
            resp = requests.post(self._url, data=envelope, headers=headers, timeout=self._timeout)
            return resp
        except Exception as e:  # noqa: BLE001
            self._available = False
            self._reason = f"ONVIF 请求失败: {e}"
            return None

    def _get_profile_token(self) -> Optional[str]:
        """取第一个 ProfileToken（GetProfiles 属 media 服务，需认证）。"""
        if self._profile_token:
            return self._profile_token
        body = f'<GetProfiles xmlns="{_NS_MEDIA}"/>'
        resp = self._post(body)
        if resp is None:
            return None
        import re

        # TP-LINK 家用 IPC 用属性式 token（实测 token="profile_1"），非标准 <tt:token> 元素
        m = re.search(r'<tt:ProfileToken[^>]*token="([^"]+)"|<tt:Profiles[^>]*token="([^"]+)"|token="(profile_\d+)"', resp.text)
        if m:
            self._profile_token = m.group(1) or m.group(2) or m.group(3)
        else:
            self._reason = "GetProfiles 未返回 profile token（认证失败或设备不支持 ONVIF PTZ）"
        return self._profile_token

    # ── 动作执行 ──────────────────────────────────────────────────
    def execute(self, action: str, **kwargs) -> PtzActionResult:
        """执行云台动作。action ∈ self.ACTIONS。
        left/right/up/down：连续移动（默认 1.0s 后自动 stop；step=秒数可调）
        stop：立即停
        home：回中点
        """
        t0 = time.time()
        if action not in self.ACTIONS:
            return PtzActionResult(False, f"未知云台动作: {action}", extra={"allowed": list(self.ACTIONS)})
        token = self._get_profile_token()
        if not token:
            return PtzActionResult(
                False, self._reason or "ONVIF 不可用（未开启/认证失败）",
                extra={"probe": self.status()},
            )
        try:
            if action == "stop":
                ok, msg = self._continuous_move(token, 0.0, 0.0, 0.0)
            elif action == "home":
                ok, msg = self._absolute_move(token, 0.0, 0.0)
            elif action in ("left", "right"):
                x = -1.0 if action == "left" else 1.0
                ok, msg = self._continuous_move(token, x, 0.0, float(kwargs.get("step", 0.6)))
            elif action in ("up", "down"):
                y = 1.0 if action == "up" else -1.0
                ok, msg = self._continuous_move(token, 0.0, y, float(kwargs.get("step", 0.6)))
            else:  # pan_to / tilt_to 预留（多数家用 IPC 仅 ContinuousMove）
                return PtzActionResult(False, f"{action} 需设备支持 AbsoluteMove，当前走 ContinuousMove 抽象")
        except Exception as e:  # noqa: BLE001
            return PtzActionResult(False, f"云台动作 {action} 失败: {e}")
        return PtzActionResult(
            ok, msg, duration_ms=int((time.time() - t0) * 1000),
            extra={"action": action, "profile_token": token},
        )

    def _continuous_move(self, token: str, x: float, y: float, run_s: float) -> tuple:
        body = (
            f'<ContinuousMove xmlns="{_NS_PTZ}">'
            f"<ProfileToken>{token}</ProfileToken>"
            f"<Velocity><PanTilt x=\"{x}\" y=\"{y}\" space=\"http://www.onvif.org/ver10/tptz/PanTiltSpaces/VelocityGenericSpace\"/></Velocity>"
            f"</ContinuousMove>"
        )
        resp = self._post(body)
        if resp is None:
            return False, "ONVIF 不可达"
        if resp.status_code != 200:
            return False, f"ContinuousMove HTTP {resp.status_code}: {resp.text[:120]}"
        if run_s > 0:
            # [R8-B2] 转动状态：发 ContinuousMove 前置标记转动窗口（run_s + 0.5s 稳定期），
            # 感知/训练侧读 is_moving() 打标 rotating（画面变化期间帧不冒充稳定观测）
            self._mark_moving(run_s)
            time.sleep(run_s)
            self._post(f'<Stop xmlns="{_NS_PTZ}"><ProfileToken>{token}</ProfileToken><PanTilt>true</PanTilt></Stop>')
        else:
            # stop 动作：运动即刻终止，短稳定窗（0.3s）后视为静止
            self._mark_moving(0.0, settle_s=0.3)
        return True, f"云台 {('左/右/上/下')[0 if x < 0 else (1 if x > 0 else (2 if y > 0 else 3))]} 移动 {run_s}s（ContinuousMove）"

    def _absolute_move(self, token: str, pan: float, tilt: float) -> tuple:
        body = (
            f'<AbsoluteMove xmlns="{_NS_PTZ}">'
            f"<ProfileToken>{token}</ProfileToken>"
            f'<Position><PanTilt x="{pan}" y="{tilt}" space="http://www.onvif.org/ver10/tptz/PanTiltSpaces/PositionGenericSpace"/></Position>'
            f"<Speed><PanTilt x=\"0.5\" y=\"0.5\" space=\"http://www.onvif.org/ver10/tptz/PanTiltSpaces/SpeedGenericSpace\"/></Speed>"
            f"</AbsoluteMove>"
        )
        resp = self._post(body)
        if resp is None:
            return False, "ONVIF 不可达"
        if resp.status_code != 200:
            return False, f"AbsoluteMove HTTP {resp.status_code}: {resp.text[:120]}"
        # [R8-B2] 回中为绝对移动，实际耗时未知 → 1s 稳定窗（推断值，如实标注；比连续
        # 移动 0.48s 更长以覆盖回程画面变化）
        self._mark_moving(1.0)
        return True, f"云台回中/绝对定位 pan={pan} tilt={tilt}"

    # ── 状态报告 ──────────────────────────────────────────────────
    def report(self) -> Dict[str, Any]:
        return {
            "type": "camera_ptz",
            "actions": list(self.ACTIONS),
            **self.status(),
        }


def get_ptz_executor_from_config(config: Dict[str, Any]) -> CameraPtzExecutor:
    """从设备配置构建执行器（配置驱动，url/凭据来自 device_manager.yaml）。
    构建后登记进模块级实例表（_PTZ_INSTANCES），供 ptz_moving_now() 查询转动状态
    ——只登记真实执行器（gateway 注册路径），零模拟、零冒充。"""
    inst = CameraPtzExecutor(
        onvif_url=config.get("url", ""),
        username=config.get("username", "admin"),
        password=config.get("password", ""),
        timeout=float(config.get("timeout", 5.0)),
        device_id=config.get("id", "camera_ptz"),
    )
    # [R8-B2] 同 device_id 去重登记（重建即替换，避免旧实例残留）
    for _i, _old in enumerate(_PTZ_INSTANCES):
        if _old._device_id == inst._device_id:
            _PTZ_INSTANCES[_i] = inst
            break
    else:
        _PTZ_INSTANCES.append(inst)
    return inst


# [R8-B2 2026-10-27] 模块级实例登记（仅 get_ptz_executor_from_config 构建的真实执行器）：
# 供训练/感知侧查询"当前是否在转动"（rotating 打标），零模拟、零冒充。
_PTZ_INSTANCES: List["CameraPtzExecutor"] = []


def ptz_moving_now() -> bool:
    """任一已登记云台执行器处于转动/稳定窗口内 → True（无执行器/未注册 → False）。"""
    return any(inst.is_moving() for inst in _PTZ_INSTANCES)
