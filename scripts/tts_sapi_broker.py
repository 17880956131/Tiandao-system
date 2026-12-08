# -*- coding: utf-8 -*-
"""中 IL 本地 SAPI TTS 代理（仅标准库）。

背景（B1，规则Q 如实留存）：项目根与 `.venv\Scripts\python.exe` 带 Low Mandatory
Label，venv python 派生的进程恒为低完整性级别（Low IL）；低 IL 下 System.Speech
的 `SelectVoice`/`Speak` 被 COM 安全策略拒绝（SPERR_NOT_FOUND，"系统上未安装语音…"），
直接派生 powershell 只能产出 0 字节 wav。基础解释器 python310 无低标签=中 IL，其派生
的 SAPI 合成正常。故由本代理在中 IL 常驻，低 IL 项目进程经 loopback HTTP 取真实 wav。

接口（仅 loopback，不对外开放）：
  GET  /ping            -> {"ok": true, "msg": "pong"}
  POST /tts             -> audio/wav（200）；入参 JSON：text / voice / rate / volume
                          失败返回 JSON 503/400。

配置（环境变量，均有内置缺省）：
  TIANDAO_TTS_BROKER_HOST  默认 127.0.0.1
  TIANDAO_TTS_BROKER_PORT  默认 18765

本模块不 import 任何项目源码 / 第三方包，可由裸 base python310 直接启动。
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_HOST = os.environ.get("TIANDAO_TTS_BROKER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("TIANDAO_TTS_BROKER_PORT", "18765"))

# 单实例临时输出文件；每次合成前清空，避免上一轮残块被误读。
_WAV_OUT = os.path.join(tempfile.gettempdir(), "tiandao_tts_broker.wav")


def _build_script(out_path: str, voice: str | None, rate: int, volume: int) -> str:
    """构造 SAPI PowerShell 脚本（文本经 env TTS_TEXT 传入，规避引号/编码）。"""
    if voice:
        safe_voice = voice.replace("'", "''")
        select = f"try {{ $s.SelectVoice('{safe_voice}') }} catch {{}}"
    else:
        # 自动选择首个中文语音（zh* / Chinese / Huihui），与 OSAL 既有口径一致
        select = (
            "$voices = $s.GetInstalledVoices(); "
            "foreach ($v in $voices) { $i = $v.VoiceInfo; "
            "if ($i.Culture.Name -like 'zh*' -or $i.Name -like '*Chinese*' "
            "-or $i.Name -like '*Huihui*') { $s.SelectVoice($i.Name); break } } "
        )
    return (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = {int(rate)}; $s.Volume = {int(volume)}; "
        f"{select}"
        f"$s.SetOutputToWaveFile('{out_path}'); "
        "$s.Speak($env:TTS_TEXT); $s.Dispose()"
    )


def synthesize(text: str, voice: str | None, rate: int, volume: int) -> tuple[bytes | None, str | None]:
    """中 IL 下经 SAPI 合成 wav；返回 (wav 字节, None) 或 (None, 错误串)。"""
    if os.path.exists(_WAV_OUT):
        try:
            os.remove(_WAV_OUT)
        except OSError:
            pass
    script = _build_script(_WAV_OUT, voice, rate, volume)
    enc = base64.b64encode(script.encode("utf-16-le")).decode()
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-EncodedCommand", enc],
            capture_output=True, timeout=30,
            env=dict(os.environ, TTS_TEXT=text),
        )
    except Exception as exc:  # noqa: BLE001 - 子进程派生异常软失败
        return None, f"{type(exc).__name__}: {exc}"
    if os.path.exists(_WAV_OUT) and os.path.getsize(_WAV_OUT) > 100:
        with open(_WAV_OUT, "rb") as fh:
            return fh.read(), None
    err = r.stderr.decode(errors="ignore").strip()[:300]
    return None, err or "SAPI 未产出有效 wav"


class _Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/ping":
            self._send(200, b'{"ok":true,"msg":"pong"}')
        else:
            self._send(404, b'{"ok":false,"error":"not found"}')

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/tts":
            self._send(404, b'{"ok":false,"error":"not found"}')
            return
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except Exception:  # noqa: BLE001
            data = {}
        text = str(data.get("text", "") or "").strip()
        if not text:
            self._send(400, b'{"ok":false,"error":"text required"}')
            return
        voice = data.get("voice") or None
        try:
            rate = int(data.get("rate", 0))
            volume = int(data.get("volume", 100))
        except (TypeError, ValueError):
            rate, volume = 0, 100
        wav, err = synthesize(text, voice, rate, volume)
        if wav is None:
            self._send(503, json.dumps({"ok": False, "error": err},
                                       ensure_ascii=False).encode("utf-8"))
            return
        self._send(200, wav, "audio/wav")

    def log_message(self, *args: object) -> None:
        # 静默访问日志，避免污染服务端输出
        return


def main() -> None:
    server = ThreadingHTTPServer((DEFAULT_HOST, DEFAULT_PORT), _Handler)
    print(f"tts broker listening on http://{DEFAULT_HOST}:{DEFAULT_PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
