# -*- coding: utf-8 -*-
"""P865 音频 worker 子进程宿主（能力模块）

主进程 P608-native-gate 禁入 sounddevice（P610 崩溃史：portaudio 流打开
0xc06d007f）。本 worker 为独立进程——无 gate——真实音频（麦克风录音/扬声器播放）
全部在此进程内完成——崩溃仅影响 worker（主进程存活 + 自动重启）。

协议：stdio JSON 行协议（每行一个 JSON——UTF-8）
  请求:  {"cmd": "ping" | "query_devices" | "record" | "play" | "stop" | "status", ...}
  响应:  {"ok": true, ...} | {"ok": false, "error": "..."}

数据通道：
  - record 结果：worker 写 .npy 到共享临时目录（不跨进程传大张量——P610 模式）
  - play 输入：主进程写 .npy 到共享临时目录，worker 读取播放

用法（由 audio_worker_client.py spawn——CREATE_NO_WINDOW）：
  python scripts/audio_worker.py
"""

import io
import json
import os
import sys
import tempfile
import time

_SHARED_DIR = os.path.join(tempfile.gettempdir(), "tiandao_audio_worker")

# [P865] 角色闸门（XPU worker 同款）：非 audio 角色直接退出——防误当主进程跑
if os.environ.get("TIANDAO_WORKER_ROLE") != "audio":
    sys.stderr.write("[AUDIO-WORKER] 非 audio 角色，退出\n")
    sys.exit(2)

# [P865] venv site-packages 自注入：worker 由主进程 sys.executable spawn
# （XPU worker 同款——uv python 继承产进程 PYTHONPATH）——双保险：若环境无
# PYTHONPATH 注入，脚本自己把 .venv 挂上（相对路径——不硬编码）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SITE = os.path.join(_ROOT, ".venv", "Lib", "site-packages")
if os.path.isdir(_SITE) and _SITE not in sys.path:
    sys.path.insert(0, _SITE)


import logging
_logger = logging.getLogger(__name__)
def _load_sounddevice():
    """延迟导入 sounddevice——模块 import 即验证（无 gate——独立进程）"""
    import sounddevice as sd  # noqa: F401
    return sd


def _handle_record(sd, params, shared_dir):
    """录制固定时长音频——结果落盘 npy 返回路径"""
    import numpy as np

    duration = float(params.get("duration", 1.0))
    samplerate = int(params.get("samplerate", 16000))
    channels = int(params.get("channels", 1))
    dtype = str(params.get("dtype", "float32"))

    _dtype_map = {"float32": np.float32, "int16": np.int16, "float64": np.float64}
    np_dtype = _dtype_map.get(dtype, np.float32)

    num_samples = int(duration * samplerate)
    audio = sd.rec(num_samples, samplerate=samplerate, channels=channels, dtype=np_dtype)
    sd.wait()
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.flatten()

    os.makedirs(shared_dir, exist_ok=True)
    out_path = os.path.join(shared_dir, "record_%d.npy" % int(time.time() * 1000))
    np.save(out_path, arr)
    return {
        "ok": True,
        "file": out_path,
        "shape": list(arr.shape),
        "samples": int(arr.size),
        "duration": float(arr.size / samplerate),
    }


def _handle_play(sd, params, shared_dir):
    """播放音频文件（npy/wav）——同步阻塞至播放结束"""
    import numpy as np

    file_path = str(params.get("file", ""))
    wait = bool(params.get("wait", True))
    if not file_path or not os.path.isfile(file_path):
        return {"ok": False, "error": "play file not found: %s" % file_path}

    if file_path.endswith(".wav"):
        try:
            import soundfile as sf
            audio, sr = sf.read(file_path)
            if audio.ndim > 1:
                audio = audio[:, 0]
        except Exception:
            audio, sr = None, None
    else:
        audio = np.load(file_path)
        sr = int(params.get("samplerate", 16000))

    if audio is None:
        return {"ok": False, "error": "cannot read audio file"}

    sd.play(audio, sr)
    if wait:
        sd.wait()
    return {"ok": True, "played_samples": int(audio.size), "sample_rate": sr}


def main():
    sd = None
    try:
        sd = _load_sounddevice()
    except Exception as e:
        _logger.debug("main 操作失败: %s", e)

    os.makedirs(_SHARED_DIR, exist_ok=True)
    _beat_log = None

    def _beat(msg):
        """worker 存活/退出心跳——独立文件日志（stderr=DEVNULL 不可见——诊断用）"""
        nonlocal _beat_log
        try:
            if _beat_log is None:
                _beat_log = open(os.path.join(_ROOT, "logs", "audio_worker_beat.log"),
                                 "a", encoding="utf-8")
            _beat_log.write("[%s] pid=%d %s\n" % (time.strftime("%H:%M:%S"), os.getpid(), msg))
            _beat_log.flush()
        except Exception as e:
            _logger.debug("_beat 操作失败: %s", e)

    _beat("START sd=%s" % (sd is not None))
    _beat("ENV exe=%s uv=%s ve=%s count=%d stdin_tty=%s fd=%s" % (
        os.path.basename(sys.executable),
        sorted(k for k in os.environ if k.startswith("UV_"))[:6],
        os.environ.get("VIRTUAL_ENV", ""),
        len(os.environ),
        sys.stdin.isatty(),
        sys.stdin.fileno(),
    ))
    _last_beat = time.time()
    for line in sys.stdin:
        _now = time.time()
        if _now - _last_beat >= 10:
            _beat("BEAT alive sd=%s" % (sd is not None))
            _last_beat = _now
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd", "")
            if cmd == "ping":
                resp = {"ok": True, "sounddevice": sd is not None,
                        "version": getattr(sd, "__version__", None) if sd else None}
            elif sd is None:
                resp = {"ok": False, "error": "sounddevice unavailable in worker"}
            elif cmd == "query_devices":
                devs = sd.query_devices()
                default = list(sd.default.device) if sd.default.device else []
                resp = {"ok": True, "count": len(devs),
                        "default": default,
                        "devices": [{"name": d.get("name", ""), "max_input_channels": d.get("max_input_channels", 0), "max_output_channels": d.get("max_output_channels", 0)} for d in devs[:50]]}
            elif cmd == "record":
                resp = _handle_record(sd, req, _SHARED_DIR)
            elif cmd == "play":
                resp = _handle_play(sd, req, _SHARED_DIR)
            elif cmd == "status":
                resp = {"ok": True, "pid": os.getpid(), "sounddevice": True,
                        "shared_dir": _SHARED_DIR}
            else:
                resp = {"ok": False, "error": "unknown cmd: %s" % cmd}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
        try:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception:
            break
    _beat("EXIT stdin-eof")
    try:
        if _beat_log:
            _beat_log.close()
    except Exception as e:
        _logger.debug("main 操作失败: %s", e)


if __name__ == "__main__":
    main()
