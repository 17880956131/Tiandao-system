# -*- coding: utf-8 -*-
"""
语音操作闭环（VoiceOperationLoop）— 语音下达指令 → 自主理解 → 执行操作 → 语音反馈

链路（《语音操作助手专项记录》）：
  麦克风（sensory_bridge.get_microphone_audio，§8.1 设备枚举）
    → STT（P96 self_stt_transcribe / whisper 本地优先）
    → 意图文本 → PhoneOperationLoop.run（§8.7 屏幕感知→决策→执行→验证→回流）
    → 结果文本 → TTS（P97 piper_synthesize / SAPI5 兜底）→ 语音反馈

全本地零流量（L12）。L8：STT 失败→文本输入；TTS 失败→文本反馈；任一步降级不 crash。

stt_fn/tts_fn/mic_fn 可注入（测试 mock / 替换组件），默认走本地链路。
"""
import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("voice_operation_loop")


class VoiceOperationLoop:
    """语音操作闭环：语音输入 → 理解 → 执行 → 语音反馈"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 phone_loop: Any = None,
                 stt_fn: Optional[Callable] = None,
                 tts_fn: Optional[Callable] = None,
                 mic_fn: Optional[Callable] = None):
        self._cfg = config or {}
        self._phone_loop = phone_loop      # PhoneOperationLoop
        self._stt_fn = stt_fn              # (audio, sr) -> text|None
        self._tts_fn = tts_fn              # (text) -> waveform|None
        self._mic_fn = mic_fn              # () -> audio|None
        self._stats: Dict[str, int] = {"loops": 0, "voice_in": 0,
                                       "text_in": 0, "stt_ok": 0,
                                       "stt_fail": 0, "tts_ok": 0,
                                       "tts_fail": 0, "exec_ok": 0,
                                       "exec_fail": 0}

    # ── 组件可用性（L8 延迟 import + 降级）──

    def _stt(self, audio: Any, sr: int = 16000) -> Optional[str]:
        if self._stt_fn is not None:
            return self._stt_fn(audio, sr)
        try:
            from common.L4_0_engines.cognitive.local_stt_bridge import (
                local_stt_transcribe)
            # 本地桥统一入口（faster-whisper → 自研 STT → Ollama 降级）
            return local_stt_transcribe(audio, sr)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("STT 不可用: %s", str(e)[:80])
            return None

    def _tts(self, text: str) -> Optional[Any]:
        if self._tts_fn is not None:
            return self._tts_fn(text)
        try:
            from common.L4_0_engines.cognitive.third_party_tts import (
                piper_synthesize)
            return piper_synthesize(text)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("TTS 不可用: %s", str(e)[:80])
            return None

    def _mic(self) -> Optional[Any]:
        if self._mic_fn is not None:
            return self._mic_fn()
        try:
            from whole_brain.sensory_bridge import _SensorBridge
            return _SensorBridge.get_instance().get_microphone_audio(2.0)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("麦克风不可用: %s", str(e)[:80])
            return None

    # ── 主闭环 ──

    def run(self, instruction_text: Optional[str] = None,
            use_voice: bool = True) -> Dict[str, Any]:
        """执行一次语音操作闭环

        Args:
            instruction_text: 直接文本指令（None → 走语音输入）
            use_voice: 允许麦克风语音输入（文本为空时）

        Returns: {ok, input_mode, instruction, stt_text, loop_result, tts_ok, ...}
        """
        self._stats["loops"] += 1
        report: Dict[str, Any] = {"ok": False}

        # ① 输入：文本直达 or 语音→STT
        instruction = instruction_text
        if not instruction and use_voice:
            self._stats["voice_in"] += 1
            audio = self._mic()
            if audio is not None:
                text = self._stt(audio)
                if text:
                    self._stats["stt_ok"] += 1
                    instruction = text.strip()
                else:
                    self._stats["stt_fail"] += 1
            report["input_mode"] = "voice"
        else:
            self._stats["text_in"] += 1
            report["input_mode"] = "text"
        report["stt_text"] = instruction
        if not instruction:
            report["reason"] = "无语音输入且 STT 失败"
            return report

        # ② 理解+执行（PhoneOperationLoop，§8.7）
        if self._phone_loop is None:
            report["reason"] = "phone_loop 不可用"
            return report
        try:
            loop_r = self._phone_loop.run(instruction)
        except Exception as e:  # noqa: BLE001 — L8
            loop_r = {"ok": False, "error": str(e)[:80]}
        report["loop_result"] = loop_r
        self._stats["exec_ok" if loop_r.get("ok") else "exec_fail"] += 1

        # ③ 反馈：结果 → TTS 语音
        feedback = self._feedback_text(loop_r)
        report["feedback_text"] = feedback
        wav = self._tts(feedback)
        report["tts_ok"] = wav is not None
        self._stats["tts_ok" if wav is not None else "tts_fail"] += 1

        report["ok"] = bool(loop_r.get("ok"))
        return report

    def _feedback_text(self, loop_r: Dict[str, Any]) -> str:
        """结果 → 语音反馈文本（简洁人话）"""
        if not loop_r.get("ok"):
            act = loop_r.get("act_result") or {}
            return f"无法执行：{act.get('reason') or loop_r.get('error') or '指令无法匹配'}"
        act = loop_r.get("act_result") or {}
        el = (act.get("element") or {}).get("text") or "目标"
        if loop_r.get("verified"):
            return f"已点击{el}，操作成功"
        return f"已执行点击{el}"

    def get_activation_report(self) -> Dict[str, Any]:
        return {"module": "VoiceOperationLoop (语音操作助手)",
                "activation": {"ok": True},
                "stats": dict(self._stats)}
