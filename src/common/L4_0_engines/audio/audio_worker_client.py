# -*- coding: utf-8 -*-
"""P865 音频 worker client — 主进程侧封装（能力模块）

职责：
  1. Popen spawn scripts/audio_worker.py（CREATE_NO_WINDOW——弹窗治理纪律）
  2. stdio JSON 行 RPC（ping/query_devices/record/play/status）
  3. 崩溃检测（EOF）→ 自动重启 + 计数（隔离核心目标）
  4. record 结果经共享 npy 路径取回（不跨进程传大张量——P610 模式）

用法：
    from common.L4_0_engines.audio.audio_worker_client import get_audio_worker_client
    client = get_audio_worker_client()
    ok, devs = client.query_devices()
    audio = client.record(duration=1.0, samplerate=16000)  # -> np.ndarray 或 None

kill switch：configs 层 `audio_worker: false` 默认关——开启后主进程音频走 worker。
"""

import glob
import json
import logging
import os
import subprocess
import sys
import threading
import time

import numpy as np

from common.L1_0_definitions.strict_init import handle_init_error
_logger = logging.getLogger(__name__)

# [P993] 层级化停机标志：停机中 worker 被看门狗停止后不自动重启
try:
    from common.L2_0_tools.process.shutdown_coordinator import is_shutdown_requested
except Exception as e:  # noqa: BLE001 — 导入失败保守返回 False（不改变旧行为）
    _logger.warning("audio_worker_client 执行失败: %s", e)
    def is_shutdown_requested():  # type: ignore[misc]
        return False

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_WORKER_SCRIPT = os.path.join(_PROJECT_ROOT, "scripts", "audio_worker.py")



def _log():
    global _logger
    if _logger is None:
        import logging
        _logger = logging.getLogger("audio_worker_client")
    return _logger


class AudioWorkerClient:
    """音频 worker 子进程 client——崩溃自动重启"""

    def __init__(self, script_path: str = _WORKER_SCRIPT, restart_limit: int = 3):
        self._script = script_path
        self._restart_limit = restart_limit
        self._proc = None
        self._lock = threading.Lock()
        self._restarts = 0
        self._shared_dir = os.path.join(os.environ.get("TEMP", "/tmp"), "tiandao_audio_worker")

    # ── 进程生命周期 ──

    def start(self) -> bool:
        with self._lock:
            return self._spawn()

    def _resolve_interp(self) -> str:
        """spawn 解释器——优先 uv python 直链（绕开 shim→uv stdio 断裂根因）。

        [P865] 根因坐实：产内经 shim（.venv\\Scripts\\python.exe）spawn 的 worker
        启动正常（beat START/ENV）但 stdin 1 秒内 EOF（shim→uv 重定向链 stdio
        断裂——client 写端与 worker 读端异管道）。uv python 直链 + 脚本自注入
        venv site-packages（_SITE）——E2E 全链路验证通过（PING/DEVICES/RECORD）。

        优先级：配置键 audio_worker_python（显式）> .venv/pyvenv.cfg home（裸基础解释器，
        与 xpu_worker_client 同源）> %APPDATA%\\uv\\python\\* 探测 > sys.executable（fallback）。

        [2026-11-12] 补 pyvenv.cfg home 这一级：uv 已从本机卸载，%APPDATA%\\uv 不再存在，
        原逻辑会退化到 sys.executable（venv 内 shim）。venv 上下文会让 cv2 CAP_DSHOW
        恒 isOpened=False（实测 3 venv 全 False / 2 裸解释器全 True），故必须直拉裸真身。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _cfg = load_yaml_config("unified_training") or {}
            _cfg_py = (_cfg.get("audio_worker_python") or "").strip()
            if _cfg_py and os.path.isfile(_cfg_py):
                return _cfg_py
        except Exception as e:  # noqa: BLE001
            _logger.warning("_resolve_interp 执行失败: %s", e)
        # [2026-11-12] pyvenv.cfg home = 裸基础解释器（与 xpu_worker_client / 启动脚本同源）
        try:
            _cfg_p = os.path.join(_PROJECT_ROOT, ".venv", "pyvenv.cfg")
            if os.path.exists(_cfg_p):
                with open(_cfg_p, "r", encoding="utf-8") as _f:
                    for _line in _f:
                        _s = _line.strip()
                        if _s.lower().startswith("home") and "=" in _s:
                            _home = _s.split("=", 1)[1].strip()
                            if _home and os.path.isfile(os.path.join(_home, "python.exe")):
                                return os.path.join(_home, "python.exe")
        except Exception as e:  # noqa: BLE001
            _logger.warning("_resolve_interp 执行失败: %s", e)
        try:
            _appdata = os.environ.get("APPDATA", "")
            _cands = sorted(glob.glob(os.path.join(_appdata, "uv", "python", "*", "python.exe")))
            for _p in _cands:
                if os.path.isfile(_p):
                    return _p
        except Exception as e:  # noqa: BLE001
            _logger.warning("_resolve_interp 执行失败: %s", e)
        return sys.executable

    def _spawn(self) -> bool:
        # [P993] 层级化停机中：worker 被看门狗停止后不自动重启（防"杀掉→被拉起"）
        if is_shutdown_requested():
            return False
        if self._proc and self._proc.poll() is None:
            return True
        # [P865] spawn + 握手重试：对齐 XPU client（spawn 后立即 ping 验证真活）。
        # 背景：16:25 产内 spawn 曾成功（共享目录建）但进程随后消失、16:30-16:32
        # 偶发未启动（shim 阶段死——疑似 boot 并发 spawn 竞争）——握手可暴露
        # "Popen 返回但子进程未活"，失败 terminate 后重试最多 3 次。
        for _attempt in range(3):
            _env = os.environ.copy()
            _env["TIANDAO_WORKER_ROLE"] = "audio"
            try:
                _interp = self._resolve_interp()
                _p = subprocess.Popen(
                    [_interp, self._script],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True, encoding="utf-8",
                    env=_env,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
                self._proc = _p
            except Exception as e:  # noqa: BLE001
                _log().error("audio worker spawn 异常(第%d次): %s", _attempt + 1, e)
                time.sleep(1.0)
                continue
            # 握手验证（裸读写——不调 _call：_call 在锁内调 _ensure_alive→_spawn，
            # 再入 _call 会递归死锁）。sleep(0.1) 提前握手：区分"即时句柄无效"
            # （握手也 EOF）与"延迟关闭"（握手通——之后 EOF）。握手后再隔 1s
            # 二次 ping：坐实延迟关闭。
            try:
                time.sleep(0.1)
                self._proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
                self._proc.stdin.flush()
                _line = self._proc.stdout.readline()
                _resp = json.loads(_line) if _line else {}
                if not _resp.get("ok"):
                    _log().warning("audio worker 握手失败(第%d次): %s——terminate",
                                   _attempt + 1, _resp.get("error"))
                    raise RuntimeError("handshake failed")
                # 二次 ping——1s 后验证延迟关闭
                time.sleep(1.0)
                self._proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
                self._proc.stdin.flush()
                _line2 = self._proc.stdout.readline()
                _resp2 = json.loads(_line2) if _line2 else {}
                if not _resp2.get("ok"):
                    _log().warning("audio worker 二次 ping 失败——延迟关闭坐实: %s",
                                   _resp2.get("error"))
                    return True  # 首次握手已通——worker 曾存活——延迟关闭待专项
                return True
            except Exception as e:  # noqa: BLE001
                _log().warning("audio worker 握手异常(第%d次): %s", _attempt + 1, e)
            # [P-僵尸治理] terminate 后必须 wait 回收内核进程对象，并关闭
            # stdin/stdout 管道句柄；否则子进程已死但句柄未释放，会在进程表
            # 残留为 0 线程/0 句柄僵尸（历史 269 个空壳根因）。
            try:
                _p.terminate()
                try:
                    _p.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    _p.kill()
                    _p.wait(timeout=5)
            except Exception as e:  # noqa: BLE001
                _logger.warning("_spawn 进程回收失败: %s", e)
            finally:
                for _stream in (_p.stdin, _p.stdout):
                    try:
                        if _stream is not None:
                            _stream.close()
                    except Exception as e:  # noqa: BLE001, S110
                        handle_init_error("audio_worker_client", e, logger=_logger)
            time.sleep(1.0)
        return False

    def _ensure_alive(self) -> bool:
        if self._proc and self._proc.poll() is None:
            return True
        if self._restarts >= self._restart_limit:
            return False
        self._restarts += 1
        _log().warning("audio worker 崩溃（EOF/exit=%s）——重启 #%d",
                       getattr(self._proc, "returncode", None), self._restarts)
        return self._spawn()

    def close(self):
        with self._lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                    self._proc.stdin.flush()
                except Exception as e:  # noqa: BLE001
                    _logger.warning("close 执行失败: %s", e)
                try:
                    self._proc.terminate()
                except Exception as e:  # noqa: BLE001
                    _logger.warning("close 执行失败: %s", e)
            self._proc = None

    def _drop_proc(self):
        """丢弃旧 worker 引用前 terminate——防孤儿（孤儿源：_call 失败路径原只置 None 不杀）。"""
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception as e:  # noqa: BLE001
                _logger.warning("_drop_proc 执行失败: %s", e)
        self._proc = None

    # ── RPC ──

    def _call(self, payload: dict, timeout: float = 30.0):
        """发送一行 JSON 请求并读取一行响应"""
        with self._lock:
            if not self._ensure_alive():
                return {"ok": False, "error": "audio worker not alive after %d restarts" % self._restarts}
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except Exception as e:  # noqa: BLE001
                _log().warning("audio worker 写入失败: %s——标记崩溃", e)
                self._drop_proc()
                return {"ok": False, "error": "write failed: %s" % e}
            try:
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
            except Exception as e:  # noqa: BLE001
                _log().warning("audio worker 读取失败: %s——标记崩溃", e)
                self._drop_proc()
                return {"ok": False, "error": "read failed: %s" % e}
            if not line:
                _log().warning("audio worker EOF——标记崩溃")
                self._drop_proc()
                return {"ok": False, "error": "worker EOF"}
            try:
                _resp = json.loads(line)
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": "bad json: %s" % e}
            # [P1028] 健康响应 → 重置崩溃计数器。
            # 原实现 _restarts 只增不减：运行期内累计 3 次 EOF（哪怕中间恢复过）
            # 就永久判定 "not alive after 3 restarts" → 看门狗据此执行整机
            # 层级化停机（2026-11-11 08:52 实证）。改为"连续失败"语义：
            # 成功一次即归零，只有连续失败才触发上限。
            if _resp.get("ok"):
                self._restarts = 0
            return _resp

    # ── 业务方法 ──

    def ping(self) -> bool:
        resp = self._call({"cmd": "ping"}, timeout=10.0)
        return bool(resp.get("ok") and resp.get("sounddevice"))

    def query_devices(self):
        resp = self._call({"cmd": "query_devices"}, timeout=15.0)
        if not resp.get("ok"):
            return None
        return resp.get("devices", [])

    def record(self, duration: float = 1.0, samplerate: int = 16000,
               channels: int = 1, dtype: str = "float32"):
        """录音——经共享 npy 路径取回（同步阻塞）"""
        resp = self._call({"cmd": "record", "duration": duration,
                           "samplerate": samplerate, "channels": channels,
                           "dtype": dtype}, timeout=max(10.0, duration * 3 + 10))
        if not resp.get("ok"):
            _log().warning("worker record 失败: %s", resp.get("error"))
            return None
        file_path = resp.get("file")
        if not file_path or not os.path.isfile(file_path):
            _log().warning("worker record 文件缺失: %s", file_path)
            return None
        try:
            arr = np.load(file_path)
            try:
                os.remove(file_path)
            except Exception as e:  # noqa: BLE001
                _logger.warning("record 执行失败: %s", e)
            return arr
        except Exception as e:  # noqa: BLE001
            _log().warning("读取录音文件失败: %s", e)
            return None

    def play(self, audio_data, sample_rate: int = 16000, wait: bool = True) -> bool:
        """播放——音频数据落盘 npy 后交给 worker 播放"""
        if audio_data is None or len(audio_data) == 0:
            return False
        os.makedirs(self._shared_dir, exist_ok=True)
        path = os.path.join(self._shared_dir, "play_%d.npy" % int(time.time() * 1000))
        try:
            np.save(path, np.asarray(audio_data))
        except Exception as e:  # noqa: BLE001
            _log().warning("播放数据落盘失败: %s", e)
            return False
        resp = self._call({"cmd": "play", "file": path, "samplerate": sample_rate,
                           "wait": wait}, timeout=max(15.0, len(audio_data) / sample_rate * 3 + 10))
        try:
            os.remove(path)
        except Exception as e:  # noqa: BLE001
            _logger.warning("play 执行失败: %s", e)
        return bool(resp.get("ok"))


# ── sounddevice 鸭子适配器（引擎调用点零改动接入） ──

class WorkerSoundDeviceAdapter:
    """sounddevice 兼容层——主进程 P608 禁入时，向引擎提供 query_devices/rec/wait/play。

    引擎原有 sd.xxx 调用点无需改动——由 _ensure_sounddevice 返回本适配器。
    """

    def __init__(self, client: AudioWorkerClient):
        self._client = client
        self._pending = None

    def query_devices(self):
        devs = self._client.query_devices()
        if devs is None:
            raise RuntimeError("audio worker 设备查询失败")
        return devs

    @property
    def default(self):
        return (0, 0)

    def rec(self, num_samples, samplerate=16000, channels=1, dtype="float32"):
        duration = max(0.1, num_samples / max(samplerate, 1))
        self._pending = self._client.record(duration=duration, samplerate=samplerate,
                                            channels=channels, dtype=dtype)
        if self._pending is None:
            raise RuntimeError("audio worker 录音失败")
        return self._pending

    def wait(self):
        # record/play 均同步完成——无需额外等待
        return

    def play(self, audio_data, sample_rate=16000):
        self._client.play(audio_data, sample_rate=sample_rate, wait=True)

    def stop(self):
        # [P865] 空操作——worker 是常驻隔离服务，不应随引擎实例 GC/cleanup 被杀。
        # 根因：UnifiedAudioEngine.__del__ → cleanup() → sd.stop() → 原实现调
        # client.close() → terminate worker——引擎实例引用丢失 GC 时 worker 被杀
        # （beat 无 EXIT 记录吻合）。显式关闭走 client.close()（仅进程退出时）。
        return


# ── 单例 ──

_client_instance = None
_instance_lock = threading.Lock()


def get_audio_worker_client() -> AudioWorkerClient:
    global _client_instance
    with _instance_lock:
        if _client_instance is None:
            _client_instance = AudioWorkerClient()
            _client_instance.start()
        return _client_instance
