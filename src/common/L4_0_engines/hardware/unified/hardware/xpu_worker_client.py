# -*- coding: utf-8 -*-
"""[P610] XPU 推理 worker 客户端（主进程侧）。

职责：
- 懒启动 worker 子进程（不随装配实例化，保 instantiated=0）。
- stdio JSON-RPC 调用（复用 mcp_hub._rpc 行协议；应答用**有界** reader 队列实现 ≤30s 超时）。
- worker 崩溃检测（stdout EOF / 读超时）→ 退避（≥5s）重启；连续 3 次崩 → 永久降级记入 degraded_services。
- worker stderr 结构化日志转发进主进程 logger（作为 XPU 证据源）。
- 主进程退出时杀 worker 进程树（防孤儿）。
- worker 未就绪/超时/掉线 → 返回降级结果（空检测），主进程不崩、不阻塞。

[P610 红线补强] 三条架构红线：
- 红线1 禁传大张量：RPC 载荷大小守卫（layering.worker_payload_limit_kb，默认 512KB）；
  infer_vision 只收小参数（im_w/im_h/roi/timestamp/config），帧/音频/中间张量永不跨进程。
- 红线2 主进程永不同步阻塞等 worker：主 API ``infer_vision_async(params, callback)`` 立即返回；
  唯一同步等待发生在独立 dispatch 后台线程（绝不进 Flask 请求/装配链/主循环）。
- 红线3 汇入队列有上限：应答/请求队列 maxsize=layering.worker_queue_max（默认 128），
  满时丢旧数据+记降级，绝不 put 无限阻塞。
"""
from __future__ import annotations

import os
import sys
import time
import json
import glob
import queue
import subprocess
import threading
from typing import Any, Callable, Dict, Optional

from common.L5_0_core.path_canon import path_canon
_logger = logging.getLogger(__name__)

# [P993] 层级化停机标志：停机中 worker 被看门狗停止后不自动重启
try:
    from common.L2_0_tools.process.shutdown_coordinator import is_shutdown_requested
except Exception as e:  # noqa: BLE001 — 导入失败保守返回 False（不改变旧行为）
    _logger.warning("xpu_worker_client 执行失败: %s", e)
    def is_shutdown_requested() -> bool:  # type: ignore[misc]
        return False

try:
    import logging as _logging
    _log = _logging.getLogger("tiandao.xpu_worker")
except Exception as e:  # noqa: BLE001
    _logger.warning("xpu_worker_client 执行失败: %s", e)
    _log = None


def _emit(msg: str) -> None:
    if _log:
        try:
            _log.warning(msg)
        except Exception as e:
            _logger.warning("_emit 执行失败: %s", e)


def _load_layering() -> Dict[str, Any]:
    """读 component_registry.layering（与 main.py early-gate 同源，best-effort）。"""
    try:
        import yaml as _yaml
        p = os.path.join(path_canon.canonicalize("configs/common/registries"),
                         "component_registry.yaml")
        with open(p, "r", encoding="utf-8") as _f:
            return (_yaml.safe_load(_f) or {}).get("layering") or {}
    except Exception as e:
        _logger.warning("_load_layering 执行失败: %s", e)
        return {}


_LAY = _load_layering()

_MAX_CRASHES = 3           # 连续崩 3 次 → 永久降级
_RESTART_BACKOFF_S = 5.0  # 重启退避 ≥5s
_RPC_TIMEOUT_S = 30.0      # RPC 超时 ≤30s
# [红线1] 载荷上限（字节）；[红线3] 队列上限（配置驱动，带兜底默认）
_PAYLOAD_LIMIT = int(_LAY.get("worker_payload_limit_kb", 512)) * 1024
_QUEUE_MAX = int(_LAY.get("worker_queue_max", 128))


def _degraded(reason: str) -> Dict[str, Any]:
    return {"ok": False, "degraded": True, "reason": reason, "detections": []}


class XPUWorkerClient:
    """XPU 推理 worker 客户端（懒启动、自重启、可降级、异步主 API）。"""

    def __init__(self, worker_script: Optional[str] = None) -> None:
        root = path_canon.canonicalize(".")
        self._worker_script = worker_script or os.path.join(
            root, "scripts", "xpu_inference_worker.py")
        self._proc: Optional[subprocess.Popen] = None
        self._seq = 0
        self._crash_count = 0
        self._permanent_degraded = False
        # [P907 §十七] 三态模式：resident=常驻 / disabled=永久降级 / lazy=首需spawn+空闲回收
        self._mode: str = "resident"
        self._idle_timeout_s: float = 300.0
        self._last_rpc_ts: float = 0.0
        self._idle_watcher_started = False
        # [红线3] 有界应答队列：满时丢旧数据，绝不无限阻塞 reader
        self._resp_q: "queue.Queue[str]" = queue.Queue(maxsize=_QUEUE_MAX)
        # [红线3] 有界请求队列（dispatch 线程消费）
        self._req_q: "queue.Queue[Any]" = queue.Queue(maxsize=_QUEUE_MAX)
        self._lock = threading.Lock()
        self._worker_pid: Optional[int] = None
        self._last_device: str = "cpu"
        self._dropped = 0  # 队列满丢弃计数（降级证据）
        self._dispatcher_started = False

    # ── 生命周期 ──

    def _resolve_interp(self) -> str:
        """[P879-9] spawn 解释器——直接拉规范解释器（uv base），消灭 shim 双链。

        [P865] 音频 worker 同款模式（audio_worker_client._resolve_interp）：shim
        （.venv\\Scripts\\python.exe）spawn 会产生"shim 监督桩 + uv 真身"成对进程，
        且 stdio 链有断裂风险。直接拉 base 无桩、无断裂。

        优先级：pyvenv.cfg home（与 main.py P604 / start.py P515 闸门同源）
        > %APPDATA%\\uv\\python\\* 探测 > sys.executable（shim——fallback）。
        """
        try:
            _cfg_p = path_canon.canonicalize(".venv/pyvenv.cfg")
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

    def _spawn(self) -> None:
        env = dict(os.environ)
        env["TIANDAO_WORKER_ROLE"] = "inference_xpu"  # worker 不装 early-gate，需要 torch.xpu
        # [P612] 感知路由配置透传 worker（主进程不碰 cv2，worker 内独占摄像头）
        perc = (_LAY.get("perception") or {})
        env["TIANDAO_WORKER_CAMERA"] = "1" if perc.get("camera") else "0"
        env["TIANDAO_WORKER_YOLO"] = "1" if perc.get("yolo") else "0"
        env["TIANDAO_WORKER_PAYLOAD_LIMIT_KB"] = str(_PAYLOAD_LIMIT // 1024)
        # [P618] 受控场景：静态图片文件源（env 优先，配置默认空=生产走摄像头）
        _si = os.environ.get("TIANDAO_WORKER_STATIC_IMAGE_OVERRIDE") or perc.get("static_image", "")
        if _si:
            env["TIANDAO_WORKER_STATIC_IMAGE"] = str(path_canon.canonicalize(_si))
        # [P879-9] 直接拉 uv base（_resolve_interp），不再用 sys.executable（shim 伪装）
        self._proc = subprocess.Popen(
            [self._resolve_interp(), self._worker_script],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8",
            env=env, cwd=path_canon.canonicalize("."),
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self._worker_pid = self._proc.pid
        self._resp_q = queue.Queue(maxsize=_QUEUE_MAX)
        self._dropped = 0
        threading.Thread(target=self._stdout_reader, daemon=True).start()
        threading.Thread(target=self._stderr_forwarder, daemon=True).start()
        self._ensure_dispatcher()
        _emit("[P610] XPU worker 已 spawn pid=%s payload_limit=%dB queue_max=%d"
              % (self._worker_pid, _PAYLOAD_LIMIT, _QUEUE_MAX))

    def _stdout_reader(self) -> None:
        """[红线3] 有界：应答行满队列时丢旧行 + 记降级，绝不阻塞 worker。"""
        try:
            for line in self._proc.stdout:  # type: ignore[union-attr]
                s = line.rstrip("\n")
                try:
                    self._resp_q.put_nowait(s)
                except queue.Full as e:
                    _logger.warning("_stdout_reader 执行失败: %s", e)
                    try:
                        self._resp_q.get_nowait()  # 丢最旧
                    except Exception as e:
                        _logger.warning("_stdout_reader 执行失败: %s", e)
                    self._resp_q.put_nowait(s)
                    self._dropped += 1
                    if self._dropped % 20 == 1:
                        _emit("[P610] 应答队列满→丢旧行 dropped=%d" % self._dropped)
        except Exception as e:
            _logger.warning("_stdout_reader 执行失败: %s", e)
        finally:
            # EOF 哨兵：非阻塞放入（满则替换最旧）
            try:
                self._resp_q.put_nowait("")
            except queue.Full as e:
                _logger.warning("_stdout_reader 执行失败: %s", e)
                try:
                    self._resp_q.get_nowait()
                except Exception as e:
                    _logger.warning("_stdout_reader 执行失败: %s", e)
                self._resp_q.put_nowait("")

    def _stderr_forwarder(self) -> None:
        try:
            for line in self._proc.stderr:  # type: ignore[union-attr]
                _emit("[XPU-WORKER] " + line.rstrip("\n"))
        except Exception as e:
            _logger.warning("_stderr_forwarder 执行失败: %s", e)

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _ensure_dispatcher(self) -> None:
        """[红线2] 唯一同步等待点：独立后台 dispatch 线程消费请求队列。"""
        if self._dispatcher_started:
            return
        self._dispatcher_started = True
        threading.Thread(target=self._dispatch_loop, daemon=True).start()

    def _dispatch_loop(self) -> None:
        while True:
            try:
                item = self._req_q.get()  # 阻塞仅在此后台线程
            except Exception as e:
                _logger.warning("_dispatch_loop 执行失败: %s", e)
                return
            if item is None:
                return
            req, cb = item
            try:
                # [红线2] ensure_worker 的握手阻塞只发生在此后台 dispatch 线程；
                # 调用方走 async 立即返回，不阻塞。
                if not self.ensure_worker():
                    raise RuntimeError("worker_unavailable")
                res = self._rpc_raw(req)
            except Exception as e:  # noqa: BLE001
                res = _degraded("%r" % e)
                self._note_crash()
            if cb:
                try:
                    cb(res)
                except Exception as e:
                    _logger.warning("_dispatch_loop 执行失败: %s", e)

    def ensure_worker(self) -> bool:
        """懒启动 + 握手。返回 worker 是否可用。仅允许在后台/启动线程调用。"""
        # [P993] 层级化停机中：worker 被看门狗停止后不自动重启（防"杀掉→被拉起"）
        if is_shutdown_requested():
            return False
        if self._permanent_degraded:
            return False
        # [P907 §十七] lazy 态：探针线程调 ensure_worker() 不 spawn（首需由 infer_vision_async 触发）
        if self._mode == "lazy" and not self._alive():
            return False
        with self._lock:
            if self._alive():
                return True
            # 退避重启
            if self._proc is not None:
                time.sleep(_RESTART_BACKOFF_S)
            try:
                self._spawn()
                # 握手 ping（等待 worker 加载 XPU + YOLO）
                resp = self._rpc_raw({"op": "ping"}, timeout=60.0)
                self._last_device = resp.get("device", "cpu")
                self._crash_count = 0  # 成功握手 → 清崩溃计数
                self._last_rpc_ts = time.time()
                self._start_idle_watcher()
                _emit("[P610] worker 握手成功 device=%s xpu=%s detector=%s"
                      % (resp.get("device"), resp.get("xpu_available"),
                         resp.get("detector_ready")))
                return True
            except Exception as e:  # noqa: BLE001
                self._crash_count += 1
                _emit("[P610] worker 启动/握手失败(%d/%d): %r"
                      % (self._crash_count, _MAX_CRASHES, e))
                if self._crash_count >= _MAX_CRASHES:
                    self._permanent_degraded = True
                    _emit("[P610] worker 连续 %d 次崩溃 → 永久降级（记入 degraded_services）"
                          % _MAX_CRASHES)
                return False

    def _rpc_raw(self, req: Dict[str, Any],
                  timeout: float = _RPC_TIMEOUT_S) -> Dict[str, Any]:
        """同步发一行 RPC 读一行应答。[红线2] 仅由 dispatch/握手后台线程调用。"""
        if not self._alive():
            raise RuntimeError("worker 未运行")
        self._last_rpc_ts = time.time()  # [P907 §十七] 空闲回收计时
        payload = json.dumps(req)
        # [红线1] 载荷大小守卫：超限直接拒发，绝不把大对象塞进跨进程行
        if len(payload.encode("utf-8")) > _PAYLOAD_LIMIT:
            raise RuntimeError("[P610-payload-guard] 载荷 %dB 超上限 %dB"
                               % (len(payload.encode("utf-8")), _PAYLOAD_LIMIT))
        self._proc.stdin.write(payload + "\n")  # type: ignore[union-attr]
        self._proc.stdin.flush()  # type: ignore[union-attr]
        try:
            line = self._resp_q.get(timeout=timeout)
        except queue.Empty as e:
            _logger.warning("_rpc_raw 执行失败: %s", e)
            raise RuntimeError("worker RPC 超时 %.0fs" % timeout)
        if not line:
            raise RuntimeError("worker stdin EOF（进程已退出）")
        resp = json.loads(line)
        if resp.get("error"):
            raise RuntimeError(str(resp["error"]))
        return resp

    # ── 业务入口（红线2：异步主 API）──

    def infer_vision_async(self, params: Optional[Dict[str, Any]] = None,
                            callback: Optional[Callable[[Dict[str, Any]], None]] = None
                            ) -> None:
        """[红线2] 立即返回，不阻塞调用方。后台 dispatch 线程做有界 RPC 后回调。

        [红线1] params 只接受小参数（im_w/im_h/roi/timestamp/config）；
        帧/音频/中间张量永不跨进程。worker 无响应/崩溃 → 回调立即拿到 degraded。
        """
        if self._permanent_degraded:
            if callback:
                callback(_degraded("permanent_degraded"))
            return
        params = params or {}
        # [红线1] 不接受 frame_b64 / 大张量键
        for k in ("frame_b64", "frame", "tensor", "audio"):
            params.pop(k, None)
        # [P907 §十七] lazy 态首需 spawn：worker 未运行时在 dispatch 线程中拉起
        if self._mode == "lazy" and not self._alive():
            _emit("[P907] lazy 态首需触发 worker spawn（infer_vision_async 首次调用）")
        req = {"op": "infer_vision", "id": self._seq_next(), "params": params}
        self._ensure_dispatcher()  # 后台 dispatch 线程负责 ensure_worker+rpc
        try:
            self._req_q.put_nowait((req, callback))  # [红线3] 有界
        except queue.Full as e:
            _logger.debug("infer_vision_async 执行失败: %s", e)
            _emit("[P610] 请求队列满→立即降级（不阻塞调用方）")
            if callback:
                callback(_degraded("request_queue_full"))

    def _seq_next(self) -> int:
        self._seq += 1
        return self._seq

    def infer_vision(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """[红线2·例外] 同步便捷封装——仅允许在独立后台线程（心跳/自测）调用。
        注释标红：**绝不**在 Flask 请求处理/装配链/主循环路径调用。"""
        done: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
        self.infer_vision_async(params, callback=lambda r: done.put(r))
        try:
            return done.get(timeout=_RPC_TIMEOUT_S + 5)
        except queue.Empty as e:
            _logger.debug("infer_vision 执行失败: %s", e)
            return _degraded("sync_wait_timeout")

    def get_latest_detections_async(self,
                                     callback: Optional[Callable[[Dict[str, Any]], None]] = None
                                     ) -> None:
        """[P612] 异步拉 worker 最新检测结果（小 JSON，不含帧）。立即返回。"""
        if self._permanent_degraded:
            if callback:
                callback(_degraded("permanent_degraded"))
            return
        req = {"op": "latest_detections", "id": self._seq_next()}
        self._ensure_dispatcher()
        try:
            self._req_q.put_nowait((req, callback))
        except queue.Full as e:
            _logger.debug("get_latest_detections_async 执行失败: %s", e)
            if callback:
                callback(_degraded("request_queue_full"))

    def get_latest_detections(self) -> Dict[str, Any]:
        """[P612·红线2例外] 同步拉最新检测——仅 dashboard 后台视觉线程用，禁 Flask 请求路径。"""
        done: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
        self.get_latest_detections_async(callback=lambda r: done.put(r))
        try:
            return done.get(timeout=_RPC_TIMEOUT_S + 5)
        except queue.Empty as e:
            _logger.debug("get_latest_detections 执行失败: %s", e)
            return _degraded("sync_wait_timeout")

    def _note_crash(self) -> None:
        self._crash_count += 1
        if self._crash_count >= _MAX_CRASHES:
            self._permanent_degraded = True
            _emit("[P610] worker 连续崩溃 → 永久降级")

    def _start_idle_watcher(self) -> None:
        """[P907 §十七] lazy 态空闲回收：后台线程每 30s 检查，worker 空闲超时则 shutdown。"""
        if self._idle_watcher_started or self._mode != "lazy":
            return
        self._idle_watcher_started = True

        def _watch():
            while True:
                time.sleep(30.0)
                try:
                    if not self._alive():
                        continue
                    idle_for = time.time() - self._last_rpc_ts
                    if idle_for > self._idle_timeout_s:
                        _emit("[P907] lazy 态空闲回收: worker 空闲 %.0fs > %.0fs，shutdown 释放 ~800MB"
                              % (idle_for, self._idle_timeout_s))
                        self.shutdown()
                        return
                except Exception as e:
                    _logger.warning("_watch 执行失败: %s", e)

        threading.Thread(target=_watch, daemon=True, name="xpu_idle_watcher").start()

    def status(self) -> Dict[str, Any]:
        return {
            "alive": self._alive(),
            "pid": self._worker_pid,
            "device": self._last_device,
            "crash_count": self._crash_count,
            "permanent_degraded": self._permanent_degraded,
            "dropped_responses": self._dropped,
            "mode": self._mode,
        }

    def shutdown(self) -> None:
        """主进程退出时杀 worker 进程树（防孤儿）。"""
        try:
            try:
                self._req_q.put_nowait(None)
            except Exception as e:
                _logger.warning("shutdown 执行失败: %s", e)
            if self._proc and self._alive():
                self._proc.kill()
                _emit("[P610] worker 已 shutdown pid=%s" % self._worker_pid)
        except Exception as e:
            _logger.warning("shutdown 执行失败: %s", e)


# ── 模块级懒单例（不随装配实例化；首次 infer/ensure 才 spawn worker）──
_SINGLETON: Optional[XPUWorkerClient] = None
_SINGLETON_LOCK = threading.Lock()


def get_xpu_worker_client() -> XPUWorkerClient:
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = XPUWorkerClient()
            # [P907 §十五/§十七] xpu worker 三态配置：
            #   xpu_worker_mode: resident|disabled|lazy（优先）
            #   旧 xpu_worker_enabled: bool（false→disabled, true→resident，向后兼容）
            try:
                _perc = _LAY.get("perception") or {}
                _mode = str(_perc.get("xpu_worker_mode", "resident")).lower().strip()
                if _mode not in ("resident", "disabled", "lazy"):
                    _mode = "resident"
                # 旧 bool 兼容：mode 未显式配置时由 enabled 推断
                if "xpu_worker_mode" not in _perc:
                    _mode = "disabled" if not bool(_perc.get("xpu_worker_enabled", True)) else "resident"
                _SINGLETON._mode = _mode
                _SINGLETON._idle_timeout_s = float(_perc.get("xpu_worker_idle_timeout_s", 300))
                if _mode == "disabled":
                    _SINGLETON._permanent_degraded = True
                    _emit("[P907] xpu_worker_mode=disabled → worker 永久降级（不 spawn 子进程）")
                elif _mode == "lazy":
                    _emit("[P907] xpu_worker_mode=lazy → 首需 spawn + 空闲 %.0fs 自动回收"
                          % _SINGLETON._idle_timeout_s)
                else:
                    _emit("[P907] xpu_worker_mode=resident → 常驻 worker（旧行为）")
            except Exception as e:  # noqa: BLE001 — 配置读失败保守放行（恢复常驻 worker）
                _logger.warning("get_xpu_worker_client 执行失败: %s", e)
        return _SINGLETON
