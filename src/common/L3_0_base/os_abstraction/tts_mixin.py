# -*- coding: utf-8 -*-
"""
src/common/L3_0_base/os_abstraction/tts_mixin.py — TTS 合成 Mixin

[P168] Mixin 扩展模式：text_to_speech 从 generic.py 拆分（P515 去 psutil
改造后 generic.py 超 1000 行约束）。GenericOSAdapter 继承本 Mixin。
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Optional

_logger = logging.getLogger(__name__)

# B1：低 IL 进程经中 IL broker 取 SAPI wav 的默认地址；TIANDAO_TTS_BROKER 置空或 "0" 关闭。
_DEFAULT_BROKER = "http://127.0.0.1:18765"


class TtsMixin:
    """TTS 文本→WAV 合成（Windows SAPI5 / Linux espeak / macOS say）"""

    def _broker_enabled(self) -> bool:
        """TIANDAO_TTS_BROKER 显式置空或 "0" 关闭；未设置（缺省）启用默认地址。"""
        val = os.environ.get("TIANDAO_TTS_BROKER")
        if val is None:
            return True
        return val.strip() not in ("", "0")

    def _tts_via_broker(self, text: str, out_wav: str,
                        voice: Optional[str], rate: int, volume: int) -> bool:
        """经中 IL SAPI broker 合成 wav 写入 out_wav；成功 True，软失败 False。

        B1：venv python 派生进程为低 IL，System.Speech 在低 IL 下 SelectVoice/Speak
        被拒；broker 由裸 base python310（中 IL）常驻，loopback HTTP 返回 audio/wav。
        任何异常 / 不可达 / 返回体过小都返回 False，交由调用方回退直接派生路径。
        """
        base = os.environ.get("TIANDAO_TTS_BROKER", _DEFAULT_BROKER).strip().rstrip("/")
        if not base or base == "0":
            return False
        payload = json.dumps(
            {"text": text, "voice": voice, "rate": int(rate), "volume": int(volume)}
        ).encode("utf-8")
        req = urllib.request.Request(
            base + "/tts", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            # loopback 禁代理，避免走系统 HTTP 代理
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=15) as resp:
                body = resp.read()
            if len(body) <= 100:
                _logger.debug("TTS broker 返回体过小: %d 字节", len(body))
                return False
            with open(out_wav, "wb") as fh:
                fh.write(body)
            return True
        except Exception as exc:  # noqa: BLE001 - L8 软失败，回退直接派生
            _logger.debug("TTS broker 不可用，回退直接派生: %s", exc)
            return False

    def text_to_speech(self, text: str, out_wav: str,
                       voice: Optional[str] = None,
                       rate: int = 0, volume: int = 100) -> bool:
        """TTS 合成文本 → WAV 文件（跨平台）

        Windows：PowerShell System.Speech（SAPI5）；文本经临时文件传入避免
        引号/换行转义问题；voice 为空时自动选择中文语音（zh* / Chinese / Huihui）。
        Linux：espeak-ng（若可用）；macOS：say。
        """
        try:
            info = self.get_platform_info()
            import subprocess as _sp
            if info.os_type == "windows":
                out_abs = os.path.abspath(out_wav)
                os.makedirs(os.path.dirname(out_abs), exist_ok=True)
                rate = max(-10, min(10, int(rate)))
                volume = max(0, min(100, int(volume)))
                # B1：低 IL 进程优先经中 IL broker 取真实 wav；失败软失败回退直接派生
                if self._broker_enabled() and self._tts_via_broker(
                    text, out_abs, voice, rate, volume
                ):
                    return True
                txt_file = out_abs + ".txt"
                with open(txt_file, "w", encoding="utf-8") as f:
                    f.write(text)
                if voice:
                    voice_cmd = ("try { $s.SelectVoice('" + voice.replace("'", "''")
                                 + "') } catch {} ")
                else:
                    voice_cmd = (
                        "$voices = $s.GetInstalledVoices(); "
                        "foreach ($v in $voices) { $i = $v.VoiceInfo; "
                        "if ($i.Culture.Name -like 'zh*' -or $i.Name -like '*Chinese*' "
                        "-or $i.Name -like '*Huihui*') { $s.SelectVoice($i.Name); break } } ")
                ps = (
                    "$t = Get-Content -Raw -Encoding UTF8 '" + txt_file.replace("'", "''") + "'; "
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Rate = {rate}; " + voice_cmd +
                    f"$s.Volume = {volume}; "
                    "$s.SetOutputToWaveFile('" + out_abs.replace("'", "''") + "'); "
                    "$s.Speak($t); $s.Dispose()"
                )
                r = _sp.run(["powershell", "-NoProfile", "-Command", ps],
                            capture_output=True, timeout=20)
                ok = os.path.exists(out_abs) and os.path.getsize(out_abs) > 100
                if not ok:
                    _logger.debug("text_to_speech SAPI失败: %s",
                                  r.stderr.decode(errors="ignore")[:200])
                return ok
            elif info.os_type == "linux":
                out_abs = os.path.abspath(out_wav)
                os.makedirs(os.path.dirname(out_abs), exist_ok=True)
                try:
                    _sp.run(["espeak-ng", "-w", out_abs, text],
                            capture_output=True, timeout=20)
                    if os.path.exists(out_abs) and os.path.getsize(out_abs) > 100:
                        return True
                except Exception as e:
                    _logger.debug("text_to_speech 操作失败: %s", e)
                try:
                    _sp.run(["espeak", "-w", out_abs, text],
                            capture_output=True, timeout=20)
                    return os.path.exists(out_abs) and os.path.getsize(out_abs) > 100
                except Exception as e:
                    _logger.debug("text_to_speech 操作失败: %s", e)
            elif info.os_type == "macos":
                out_abs = os.path.abspath(out_wav)
                os.makedirs(os.path.dirname(out_abs), exist_ok=True)
                try:
                    _sp.run(["say", "-o", out_abs, text],
                            capture_output=True, timeout=20)
                    return os.path.exists(out_abs) and os.path.getsize(out_abs) > 100
                except Exception as e:
                    _logger.debug("text_to_speech 操作失败: %s", e)
        except Exception as e:
            _logger.debug("text_to_speech失败: %s", e)
        return False
