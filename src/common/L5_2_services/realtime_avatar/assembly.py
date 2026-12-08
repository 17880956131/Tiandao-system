# -*- coding: utf-8 -*-
"""L5 实时数字人装配模块 — 接线既有 thinker / 口型 / 语音环 / 渲染窗。

定位（端到端数字人链路断点 c）：取代 ``avatar_window`` 的 demo 模式，把
    本地 LLM think 回调 → 既有语音闭环（STT 听 / TTS 说）→ 实时口型服务
    → VRM 渲染窗
串成一条实时状态流。本模块只做子类化接线与编排，不重造任何模型或口型规则。

接线要点（诚实边界）：
  - TTS 子类化：合成时记住当前句，播放起点用 ``time.monotonic()*1000`` 记录，
    与口型轮询同一时间基准；句子文本 + wav 路径 + 起点喂给口型服务。
  - 窗口子类化：不启动 demo；轮询保留 ident→ParamMapper 基础 morph，嘴部键
    以口型服务为准合并。
  - 打断：本期为键盘打断（Esc，可选 Space）。单麦克风 + 外放、无 AEC 回声
    消除，纯声学抢话不可靠，本期不伪装声学抢话。

L8：任一组件构造/调用异常都软失败，不抛出打断整条闭环。
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Callable, Dict, Optional

# 必须早于 torch / 数值库：MKL/OMP 单线程治理，规避线程池卸载竞态（对齐 main.py）
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("TIANDAO_FORCE_SINGLE_THREAD", "1")

logger = logging.getLogger("RealtimeAvatar")

# 注：thinker / voice_loop 顶层并不 import torch，“先引项目模块即可先锁 torch
# DLL” 的旧说法不成立。CRT 首载锁定由 avatar_window 顶部的 System32 CRT 预载
# 完成（见 avatar_window._preload_system32_crt，TIANDAO_CRT_PRELOAD=0 可关）。
from common.L4_0_engines.cognitive.realtime_llm_thinker import RealtimeLlmThinker  # noqa: E402
from common.L4_0_engines.cognitive.streaming_voice_loop import (  # noqa: E402
    StreamingTTS,
    VoiceLoop,
)
from common.L5_2_services.avatar_shell.avatar_window import AvatarShellWindow  # noqa: E402
from common.L5_2_services.avatar_shell.mouth_morph_bridge import LEGAL_MOUTH_MORPHS  # noqa: E402
from common.L5_2_services.avatar_shell.realtime_lip_sync_service import (  # noqa: E402
    RealtimeLipSyncService,
)

_CONFIG_NAME = "realtime_avatar"
_SHELL_CONFIG_NAME = "avatar_shell"


def _project_root() -> str:
    """本文件向上 4 级定位项目根（src/common/L5_2_services/realtime_avatar）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, *([".."] * 4)))


def _read_yaml(root: str, rel: str) -> Dict[str, Any]:
    """直读 yaml 段；文件缺失/解析异常返回空 dict（L8 软失败）。"""
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        return {}
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001 - L8 配置不可用走内置缺省
        logger.debug("配置读取失败(用缺省): %s", exc)
        return {}


def _load_assembly_config(root: str) -> Dict[str, Any]:
    cfg = _read_yaml(root, os.path.join("configs", "services", f"{_CONFIG_NAME}.yaml"))
    return cfg.get(_CONFIG_NAME) or {}


def _load_shell_config(root: str) -> Dict[str, Any]:
    cfg = _read_yaml(root, os.path.join("configs", "services", f"{_SHELL_CONFIG_NAME}.yaml"))
    return cfg.get(_SHELL_CONFIG_NAME) or {}


# ═══════════════════════════════════════════════════════════════
# TTS 子类化：把句子文本 / wav 路径 / 播放起点喂给口型服务
# ═══════════════════════════════════════════════════════════════


class LipSyncTTS(StreamingTTS):
    """带口型联动的 TTS：合成记句、播放起点对齐口型服务。

    时间基准：``time.monotonic()*1000``。``begin_sentence`` 的 ``start_ms`` 与
    窗口轮询 ``current_morphs(now_ms)`` 必须同源，否则口型与语音错位。
    """

    def __init__(self, lip_service: Optional[RealtimeLipSyncService], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._lip = lip_service
        self._current_sentence: str = ""

    def _synthesize_wav(self, sentence: str) -> Optional[str]:
        """先记住当前句，再走父类 SAPI 合成（含缓存/音色参数）。"""
        self._current_sentence = sentence or ""
        return super()._synthesize_wav(sentence)

    def _play_wav(self, wav_path: str) -> bool:
        """记录播放起点并通知口型服务，再交给父类 sounddevice 播放。"""
        start_ms = time.monotonic() * 1000.0
        if self._lip is not None:
            try:
                self._lip.begin_sentence(self._current_sentence, wav_path, start_ms=start_ms)
            except Exception as exc:  # noqa: BLE001 - L8 口型不影响播放
                logger.warning("口型 begin_sentence 失败: %s", exc)
        return super()._play_wav(wav_path)


# ═══════════════════════════════════════════════════════════════
# 语音闭环子类化：挂载口型 TTS，句尾复位口型，提供打断入口
# ═══════════════════════════════════════════════════════════════


class RealtimeVoiceLoop(VoiceLoop):
    """在既有 VoiceLoop 上挂口型联动 TTS，并暴露键盘打断复位。"""

    def __init__(
        self,
        think_callback: Callable[[str], str],
        lip_service: Optional[RealtimeLipSyncService],
        *,
        tts_rate: int = 150,
        echo_gate_delay: float = 0.5,
        enable_ser: bool = False,
        on_state_change: Optional[Callable[[str], None]] = None,
        **kwargs: Any,
    ) -> None:
        self._lip = lip_service
        super().__init__(
            think_callback=think_callback,
            tts_rate=tts_rate,
            echo_gate_delay=echo_gate_delay,
            enable_ser=enable_ser,
            on_state_change=on_state_change,
            **kwargs,
        )
        # 替换为口型联动 TTS，保留既有 speak 起止回调绑定
        self.tts = LipSyncTTS(
            self._lip,
            rate=tts_rate,
            on_speak_start=self._on_speak_start,
            on_speak_end=self._on_speak_end,
        )

    def _on_speak_end(self) -> None:
        """整段播放结束：先复位口型休息态，再走父类回声门恢复监听。"""
        if self._lip is not None:
            try:
                self._lip.stop()
            except Exception as exc:  # noqa: BLE001 - L8
                logger.warning("口型 stop 失败: %s", exc)
        super()._on_speak_end()

    def interrupt(self) -> None:
        """键盘打断：停本轮 TTS、复位口型、打开回声门回到 listening。

        注意：这是主动打断，不是声学抢话。单麦 + 外放无 AEC 时，语音触发的
        抢话不可靠，本期不提供声学打断。
        """
        try:
            self.tts.stop()
        except Exception as exc:  # noqa: BLE001 - L8
            logger.warning("TTS stop 失败: %s", exc)
        if self._lip is not None:
            try:
                self._lip.stop()
            except Exception as exc:  # noqa: BLE001 - L8
                logger.warning("口型 stop 失败: %s", exc)
        try:
            self.stt.set_echo_active(False)
        except Exception as exc:  # noqa: BLE001 - L8
            logger.warning("回声门复位失败: %s", exc)
        self._set_state("listening")


# ═══════════════════════════════════════════════════════════════
# 渲染窗子类化：不跑 demo，轮询合并口型 morph（嘴部以口型为准）
# ═══════════════════════════════════════════════════════════════


class RealtimeAvatarWindow(AvatarShellWindow):
    """实时闭环窗口：复用既有 VRM 渲染，叠加口型 morph，跳过 demo 模式。"""

    def __init__(
        self,
        config: Dict[str, Any],
        project_root: str,
        lip_service: Optional[RealtimeLipSyncService],
        poll_interval_ms: Optional[int] = None,
    ) -> None:
        self._lip = lip_service
        super().__init__(config, project_root)
        if poll_interval_ms is not None:
            self.poll_timer.setInterval(int(poll_interval_ms))

    def show(self) -> None:
        """只显示 GL 部件，绝不启动既有 demo 认知态序列。"""
        self.gl_widget.show()

    def _poll_params(self) -> None:
        """基础 morph 来自 ident→ParamMapper；嘴部键以口型服务为准合并。"""
        try:
            snap = self.ident.to_dict()
            self._current_snap = snap
            morph_weights = self.mapper.to_morph_weights(snap)
            material_color = self.mapper.to_material_color(snap)
        except Exception as exc:  # noqa: BLE001 - L8 参数异常走中性兜底
            logger.debug("基础参数读取失败: %s", exc)
            morph_weights, material_color = {}, (0.7, 0.7, 0.7)

        lip_morphs: Dict[str, float] = {}
        if self._lip is not None:
            try:
                now_ms = time.monotonic() * 1000.0
                lip_morphs = self._lip.current_morphs(now_ms=now_ms) or {}
            except Exception as exc:  # noqa: BLE001 - L8 口型失败不堵渲染
                logger.debug("口型轮询失败: %s", exc)
                lip_morphs = {}

        # 嘴部 morph 以口型服务为准：先剔除基础 morph 里的嘴部键，再合并口型
        merged: Dict[str, float] = {k: v for k, v in morph_weights.items() if k not in LEGAL_MOUTH_MORPHS}
        merged.update(lip_morphs)
        self.gl_widget.update_render_params(merged, material_color)


# ═══════════════════════════════════════════════════════════════
# 运行时装配编排
# ═══════════════════════════════════════════════════════════════


class RealtimeAvatarRuntime:
    """端到端实时数字人编排：按既定顺序装配并启动 thinker / 口型 / 语音环 / 窗。

    构造期支持依赖注入（测试 seam）：thinker / lip_service / voice_loop /
    window 均可传入替身，避免测试触碰真实麦克风、扬声器与 GL 上下文。
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        project_root: Optional[str] = None,
        thinker: Optional[RealtimeLlmThinker] = None,
        lip_service: Optional[RealtimeLipSyncService] = None,
        voice_loop: Optional[RealtimeVoiceLoop] = None,
        window: Optional[RealtimeAvatarWindow] = None,
    ) -> None:
        self.project_root = project_root or _project_root()
        self.config = config if config is not None else _load_assembly_config(self.project_root)
        if not isinstance(self.config, dict):
            self.config = {}

        shell_cfg = _load_shell_config(self.project_root)
        win_overrides = self.config.get("window", {}) or {}
        self._window_config: Dict[str, Any] = dict(shell_cfg)
        self._window_config.setdefault("poll_interval_ms", 150)
        if "poll_interval_ms" in win_overrides:
            self._window_config["poll_interval_ms"] = win_overrides["poll_interval_ms"]

        self.thinker = thinker if thinker is not None else RealtimeLlmThinker()
        self.lip = lip_service if lip_service is not None else RealtimeLipSyncService()
        self.loop: Optional[RealtimeVoiceLoop] = voice_loop
        self.window: Optional[RealtimeAvatarWindow] = window
        self._shortcuts: list = []

    # ── 装配 ──────────────────────────────────────────────────────────

    def build(self) -> None:
        """构造语音环与窗口（注入替身则跳过真实构造）。"""
        vcfg = self.config.get("voice_loop", {}) or {}
        if self.loop is None:
            self.loop = RealtimeVoiceLoop(
                self.thinker.think,
                self.lip,
                tts_rate=int(vcfg.get("tts_rate", 150)),
                echo_gate_delay=float(vcfg.get("echo_gate_delay", 0.5)),
                enable_ser=bool(vcfg.get("enable_ser", False)),
                on_state_change=self._on_state_change,
            )
        if self.window is None:
            poll_ms = self._window_config.get("poll_interval_ms", 150)
            self.window = RealtimeAvatarWindow(
                self._window_config, self.project_root, self.lip, poll_interval_ms=poll_ms
            )
        self._bind_interrupt()

    def _on_state_change(self, state: str) -> None:
        logger.info("RealtimeAvatar 状态 → %s", state)

    def _bind_interrupt(self) -> None:
        """在窗口部件上注册键盘打断快捷键（配置驱动；缺省 Esc）。"""
        icfg = self.config.get("interrupt", {}) or {}
        if not icfg.get("enabled", True) or self.window is None:
            return
        keys = [icfg.get("esc_key", "Escape")]
        alt = icfg.get("alt_keys", []) or []
        keys.extend(alt)
        try:
            from PyQt5.QtGui import QKeySequence
            from PyQt5.QtWidgets import QShortcut

            widget = getattr(self.window, "gl_widget", None)
            for key in keys:
                if not key:
                    continue
                sc = QShortcut(QKeySequence(str(key)), widget)
                sc.activated.connect(self.interrupt)
                self._shortcuts.append(sc)
        except Exception as exc:  # noqa: BLE001 - L8 快捷键不可用不影响主闭环
            logger.warning("快捷键绑定失败: %s", exc)

    # ── 启停 ──────────────────────────────────────────────────────────

    def start(self) -> None:
        """按启动顺序：预热 LLM → 起语音环 → 显示窗口。"""
        scfg = self.config.get("startup", {}) or {}
        if scfg.get("preheat_llm", True):
            try:
                self.thinker.preheat()
            except Exception as exc:  # noqa: BLE001 - L8 预热失败不堵启动
                logger.warning("LLM 预热失败: %s", exc)
        if scfg.get("start_voice_loop", True) and self.loop is not None:
            self.loop.start()
        if scfg.get("show_window", True) and self.window is not None:
            self.window.show()

    def run(self) -> int:
        """进入 Qt 事件循环（窗口存在时）。"""
        if self.window is not None and hasattr(self.window, "run"):
            return self.window.run()
        return 0

    def interrupt(self) -> None:
        """转发打断到语音环（停 TTS + 复位口型 + 回 listening）。"""
        if self.loop is not None and hasattr(self.loop, "interrupt"):
            self.loop.interrupt()

    def shutdown(self) -> None:
        """停止语音环与口型，释放闭环。"""
        try:
            if self.loop is not None:
                self.loop.stop()
        except Exception as exc:  # noqa: BLE001 - L8
            logger.warning("语音环停止失败: %s", exc)
        try:
            if self.lip is not None:
                self.lip.stop()
        except Exception as exc:  # noqa: BLE001 - L8
            logger.warning("口型停止失败: %s", exc)

    # ── 观测（内存 / 延迟 / 截图证据）──────────────────────────────────

    @staticmethod
    def memory_rss_mb() -> float:
        """当前进程常驻物理内存（RSS，MB）。"""
        try:
            import psutil

            return psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception as exc:  # noqa: BLE001 - L8
            logger.warning("内存读取失败: %s", exc)
            return 0.0

    def measure_think(self, prompt: str) -> Dict[str, Any]:
        """真实走一次 thinker，返回回答与单轮延迟（毫秒）。"""
        t0 = time.perf_counter()
        answer = self.thinker.think(prompt)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {"answer": answer, "latency_ms": round(dt_ms, 1)}

    def capture_screenshot(self, filepath: str) -> bool:
        """委托 GL 部件抓帧存证（offscreen 平台同样可抓 framebuffer）。"""
        if self.window is None:
            return False
        widget = getattr(self.window, "gl_widget", None)
        if widget is None or not hasattr(widget, "capture_screenshot"):
            return False
        try:
            widget.capture_screenshot(filepath)
            return True
        except Exception as exc:  # noqa: BLE001 - L8
            logger.warning("截图失败: %s", exc)
            return False


__all__ = [
    "LipSyncTTS",
    "RealtimeAvatarRuntime",
    "RealtimeAvatarWindow",
    "RealtimeVoiceLoop",
]
