#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""[P610] XPU 推理 worker 子进程宿主（同 check_gpu_deps.py 子进程先例）。

设计要点（与主进程隔离）：
- 由主进程用 ``sys.executable scripts/xpu_inference_worker.py`` spawn；
  主进程解释器闸门已保证 sys.executable=.venv python，天然过闸门，不硬编码路径。
- 环境变量 ``TIANDAO_WORKER_ROLE=inference_xpu`` 标记角色。worker **不安装**主进程的
  native import 禁入闸 / torch.xpu 禁用补丁——它**需要** torch.xpu / ultralytics / cv2。
- stdio JSON-RPC（复用 mcp_hub._rpc 已验证的行协议）：stdin 一行请求，stdout 一行响应。
  协议最小集：{"op":"ping"} → {"ok","xpu_available","device"}；
              {"op":"infer_vision","frame_b64":...} → {"detections","latency_ms","device"}。
- worker 原生 abort（SYCL/XPU）只死自己，不拖垮主进程；主进程检测 stdio EOF 后退避重启。
- 结构化行日志带 ``[XPU-WORKER]`` 前缀，由主进程转发进 tiandao.log 作为 XPU 证据源。
"""
from __future__ import annotations

import os
import sys
import time
import json
import base64

# worker 角色闸门：非本角色直接退出（防误当主进程跑）
if os.environ.get("TIANDAO_WORKER_ROLE") != "inference_xpu":
    sys.stderr.write("[XPU-WORKER] 非 worker 角色，退出\n")
    sys.exit(2)

# 项目根 = scripts/ 的父目录；把 src 挂上 import 路径（worker 不经过 main.py early-gate）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))
# [P879-9] uv base 直链自注入 .venv site-packages（同 audio_worker.py _SITE 模式）：
# xpu_worker_client 现直接拉 pyvenv.cfg home（uv base），base 不含 .venv 包
# （torch 等全在 .venv\Lib\site-packages）——不注入则 import torch 崩溃。
# shim 转发路径（prefix=.venv）天然包含，此注入幂等无害。
_SITE = os.path.join(_ROOT, ".venv", "Lib", "site-packages")
if os.path.isdir(_SITE) and _SITE not in sys.path:
    sys.path.insert(0, _SITE)


import logging
_logger = logging.getLogger(__name__)
def _log(msg: str) -> None:
    """结构化行日志（主进程转发进 tiandao.log）。走 stderr 不污染 stdout RPC 流。"""
    try:
        sys.stderr.write("[XPU-WORKER] %s\n" % msg)
        sys.stderr.flush()
    except Exception as e:
        _logger.debug("_log 操作失败: %s", e)


def main() -> int:
    _log("worker 启动 pid=%d cwd=%s" % (os.getpid(), _ROOT))

    # ── XPU 证据：worker 进程内 torch.xpu 真实可用 ──
    xpu_ok = False
    device = "cpu"
    try:
        import torch  # noqa: WPS433 — worker 需要完整 torch（含 XPU 后端）
        xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        if xpu_ok:
            device = "xpu"
            try:
                _log("torch.xpu.is_available()=True device=%s" % torch.xpu.get_device_name(0))
            except Exception:
                _log("torch.xpu.is_available()=True (device name 读取失败)")
        else:
            _log("torch.xpu.is_available()=False → worker 退 CPU")
    except Exception as e:  # noqa: BLE001
        _log("torch 导入失败: %r" % e)

    # ── 懒加载 YOLO 检测器（best-effort；权重走现有 resolve，不硬编码）──
    detector = None
    try:
        from common.L5_0_core.path_canon import path_canon  # type: ignore
        yolo_dir = str(path_canon.canonicalize("data/models/yolo/weights"))
    except Exception:
        yolo_dir = os.path.join(_ROOT, "data", "models", "yolo", "weights")
    try:
        from common.L4_0_engines.vision.yolo.vision.chain import YOLODetectorBackend  # type: ignore
        model_path = ""
        for cand in ("yolov8n.pt",):
            p = os.path.join(yolo_dir, cand)
            if os.path.exists(p):
                model_path = p
                break
        detector = YOLODetectorBackend(
            model_path=model_path, confidence_thresh=0.25, nms_thresh=0.45,
            device=device,
        )
        detector.load_model()
        # [P610-就绪日志如实化] load_model 返回 True 不代表内部是 YOLO：权重缺失/加载失败
        # 时内部会降级 fallback_cv。按 get_statistics() 真实状态打印，区分 worker 请求
        # 设备标签与模型内部实际设备；读属性全程 try/except，绝不为日志抛异常中断 worker。
        try:
            _stats = detector.get_statistics() or {}
            _mt = _stats.get("model_type", getattr(detector, "_model_type", "none"))
            _ml = bool(_stats.get("model_loaded", getattr(detector, "_model_loaded", False)))
        except Exception:
            _mt = getattr(detector, "_model_type", "none")
            _ml = bool(getattr(detector, "_model_loaded", False))
        if _mt in ("ultralytics", "torch", "onnx"):
            try:  # ultralytics YOLO 包装器有 .device；取不到标 unknown
                _inner = getattr(detector._torch_model, "device", None)
                _inner = str(_inner) if _inner is not None else "unknown"
            except Exception:
                _inner = "unknown"
            _log("YOLO 检测器就绪 model_type=%s model_loaded=%s 请求设备=%s 内部设备=%s weights=%s"
                 % (_mt, _ml, device, _inner, model_path or "(无权重)"))
        else:
            _log("检测器降级(非YOLO) model_type=%s model_loaded=%s 请求设备=%s → cv_fallback 仅启发式检测"
                 % (_mt, _ml, device))
    except Exception as e:  # noqa: BLE001
        _log("YOLO 检测器加载失败(降级,仅 ping): %r" % e)
        detector = None

    # ── stdio JSON-RPC 主循环 ──
    # [P610 红线1] 纵深防御：worker 侧同样拒超限行（payload 上限与主进程同源 512KB）
    _payload_limit = int(os.environ.get("TIANDAO_WORKER_PAYLOAD_LIMIT_KB", "512")) * 1024
    _log("RPC 循环就绪，等待请求（行上限=%dB）" % _payload_limit)

    # [P612] 感知 worker：worker 内独占打开 DSHOW 摄像头 + YOLO 推理循环，
    # 只把最新检测结果（小 JSON）存内存，主进程拉取。帧永不跨进程。
    import threading as _th
    _latest = {"detections": [], "updated_at": None, "source": "none", "frames": 0}
    _latest_lock = _th.Lock()
    _cam_on = os.environ.get("TIANDAO_WORKER_CAMERA", "1") == "1"
    _yolo_on = os.environ.get("TIANDAO_WORKER_YOLO", "1") == "1"

    def _capture_loop():
        """worker 内独占摄像头（DSHOW 单一所有者=串行化天然实现，根治 0xc0000374）。

        [P612-fix 2026-11-10] 三修复对齐主进程 pool.py 语义：
        1. 设备选择校验：打开后 read 一帧验证非黑（std>=阈值），不合格继续试下一个 idx
        2. 黑帧只读告警：std 低于阈值时告警（前3次+每100次节流），不跳帧、不改阈值
        3. 自愈重开：连续黑帧/读失败超过阈值时 release+reopen（对齐 P490 _maybe_reopen_camera）
        """
        import cv2  # worker 需要 cv2
        import numpy as np

        # [P612-fix] 黑帧阈值与主进程 pool.py:837 同源
        _black_std_thresh = 6.0
        try:
            from common.L1_0_definitions.constants.path_constants import config_get as _cg
            _black_std_thresh = float(_cg('camera', 'black_frame_std', default=6.0))
        except Exception as e:
            _logger.debug("_capture_loop 操作失败: %s", e)

        # [2026-11-11] 稳定硬件 ID 绑定：候选 index 不再写死 (0,1,2)，
        # 而是按 device_manager.yaml 声明顺序、用 match 解析出真实 index，
        # 保证每个候选物理身份明确，主路优先、次路兜底且不会抓到虚拟/未知设备。
        def _resolve_candidate_indices():
            try:
                import yaml as _yaml
                from common.L1_0_definitions.config.camera_config import (
                    resolve_camera_index as _rci)
                _dm = os.path.join(_ROOT, "configs", "common", "hardware",
                                   "device_manager.yaml")
                with open(_dm, "r", encoding="utf-8") as _f:
                    _dcfg = _yaml.safe_load(_f) or {}
                out = []
                for _did, _dc in (_dcfg.get("devices") or {}).items():
                    if _dc.get("type") != "camera" or not _dc.get("match"):
                        continue
                    try:
                        _ix, _info = _rci(
                            match=_dc["match"],
                            fallback_index=_dc.get("device_index"),
                            on_mismatch=_dc.get("on_mismatch", "error"))
                        if _ix is not None and _ix not in out:
                            out.append(_ix)
                            _log("候选摄像头 %s → dshow index=%s (%s)"
                                 % (_did, _ix,
                                    _info["name"] if _info else "fallback"))
                    except Exception as _me:
                        _log("候选摄像头 %s 身份匹配失败，跳过: %r" % (_did, _me))
                if out:
                    return out
                _log("稳定 ID 未解析出任何候选，退回 (0,1,2) 兜底")
            except Exception as _e:
                _log("候选 index 解析异常，退回 (0,1,2): %r" % _e)
            return [0, 1, 2]

        _camera_candidate_indices = _resolve_candidate_indices()
        _log("本轮摄像头候选 index 顺序: %s" % _camera_candidate_indices)

        # [2026-11-10] 昼夜分时切换（与 pool 同源配置：camera.schedule，读 system.yaml）
        # worker 职责：夜间释放 dshow 句柄避免双 owner 冲突，上报检测暂停；
        # 不自行打开 RTSP（内存红线：不允许 pool 与 worker 各解一路 RTSP）。
        _schedule_enabled = False
        _day_start_str = "07:00"
        _day_end_str = "19:00"
        _schedule_patrol_s = 60.0
        _schedule_last_check = 0.0
        _current_window = "unknown"  # [2026-11-10] 初始化为占位，读配置后立即赋真实值，避免 None→day 假切换
        try:
            from common.L1_0_definitions.constants.path_constants import config_get as _cg2
            _sched = _cg2('camera', 'schedule', default={}) or {}
            _schedule_enabled = bool(_sched.get('enabled', False))
            if _schedule_enabled:
                _dw = _sched.get('day_window', {})
                _day_start_str = str(_dw.get('start', "07:00"))
                _day_end_str = str(_dw.get('end', "19:00"))
                _schedule_patrol_s = float(_sched.get('patrol_interval_s', 60.0))
                # [2026-11-10] 初始化时段为当前实际值，避免启动即触发"None→day"假切换导致双开
                import datetime as _dt_init
                _cur_min_init = _dt_init.datetime.now().hour * 60 + _dt_init.datetime.now().minute
                def _parse_init(s):
                    try:
                        h, m = s.split(":")
                        return int(h) * 60 + int(m)
                    except Exception:
                        return 7 * 60
                _ds_init = _parse_init(_day_start_str)
                _de_init = _parse_init(_day_end_str)
                if _ds_init <= _de_init:
                    _current_window = "day" if _ds_init <= _cur_min_init < _de_init else "night"
                else:
                    _current_window = "day" if _cur_min_init >= _ds_init or _cur_min_init < _de_init else "night"
                _schedule_last_check = time.time()
                _log("[schedule] worker 昼夜感知已启用: 白天=%s~%s patrol=%.0fs 当前时段=%s (夜间将释放dshow)"
                     % (_day_start_str, _day_end_str, _schedule_patrol_s, _current_window))
        except Exception as e:  # noqa: BLE001
            _log("[schedule] worker 读取切换配置失败（不感知时段）: %r" % e)
            _schedule_enabled = False

        def _get_time_window(now=None):
            """根据当前时间判断白天/夜间。"""
            import datetime as _dt
            if now is None:
                now = _dt.datetime.now()
            cur_minutes = now.hour * 60 + now.minute
            def _parse(s):
                try:
                    h, m = s.split(":")
                    return int(h) * 60 + int(m)
                except Exception:
                    return 7 * 60
            ds = _parse(_day_start_str)
            de = _parse(_day_end_str)
            if ds <= de:
                return "day" if ds <= cur_minutes < de else "night"
            else:
                return "day" if cur_minutes >= ds or cur_minutes < de else "night"

        # [P612-fix] 自愈重开间隔与连续失败阈值
        _reopen_interval_s = 180.0  # 对齐主进程 P490 默认
        _black_frame_streak_limit = 150  # 连续黑帧 ~10s（15fps）触发重开
        _last_reopen_time = time.time()  # [P612-fix] 初始化为当前时间，避免启动即触发周期重开
        _black_frame_streak = 0
        _black_warn_count = 0

        def _open_camera_with_validation():
            """打开 DSHOW 摄像头并验证首帧非黑。返回 (cap, src_name) 或 (None, 'none')。"""
            for idx in _camera_candidate_indices:
                try:
                    c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    if not c.isOpened():
                        try: c.release()
                        except Exception as e:
                            _logger.debug("_open_camera_with_validation 操作失败: %s", e)
                        continue
                    # 读 3 帧缓冲 + 1 测试帧（DSHOW 首帧常黑）
                    for _ in range(3):
                        c.read()
                    ok, test_frame = c.read()
                    if not ok or test_frame is None:
                        try: c.release()
                        except Exception as e:
                            _logger.debug("_open_camera_with_validation 操作失败: %s", e)
                        _log("DSHOW idx=%d 打开但 read 失败，试下一个" % idx)
                        continue
                    _tstd = float(test_frame.std()) if test_frame.size else 0.0
                    _tmean = float(test_frame.mean()) if test_frame.size else 0.0
                    if _tstd < _black_std_thresh:
                        _log("DSHOW idx=%d 首帧黑(std=%.1f<%.1f mean=%.1f) — 试下一个 idx"
                             % (idx, _tstd, _black_std_thresh, _tmean))
                        try: c.release()
                        except Exception as e:
                            _logger.debug("_open_camera_with_validation 操作失败: %s", e)
                        continue
                    src = "dshow%d" % idx
                    _log("摄像头已独占打开 DSHOW idx=%d (校验通过: std=%.1f mean=%.1f shape=%s)"
                         % (idx, _tstd, _tmean, test_frame.shape))
                    return c, src
                except Exception as e:  # noqa: BLE001
                    _log("DSHOW idx=%d 打开异常: %r" % e)
                    continue
            return None, "none"

        cap = None
        cam_src = "none"
        static_img_path = os.environ.get("TIANDAO_WORKER_STATIC_IMAGE", "")
        static_img = None
        if static_img_path and os.path.exists(static_img_path):
            # [P616] 受控场景：静态真实图片文件源（非合成帧），走真实 YOLO 检测
            static_img = cv2.imread(static_img_path)
            if static_img is not None:
                cam_src = "static:%s" % os.path.basename(static_img_path)
                _log("受控场景: 静态图片源 %s shape=%s" % (static_img_path, static_img.shape))
        if static_img is None:
            # [P612-fix] 带黑帧校验的设备选择
            cap, cam_src = _open_camera_with_validation()
            if cap is None:
                _log("无物理摄像头（所有 idx 首帧均黑或不可用）→ 虚拟帧回退（黑帧占位）")
                cam_src = "virtual"
        while True:
            # [2026-11-10] 昼夜时段巡检：夜间释放 dshow 避免双 owner，白天恢复
            if _schedule_enabled and static_img is None:
                _now_wall = time.time()
                if _now_wall - _schedule_last_check >= _schedule_patrol_s:
                    _schedule_last_check = _now_wall
                    _new_win = _get_time_window()
                    if _new_win != _current_window:
                        _old_win = _current_window
                        _current_window = _new_win
                        if _new_win == "night":
                            # 夜间：释放 dshow，上报检测暂停
                            if cap is not None:
                                try: cap.release()
                                except Exception as e:
                                    _logger.debug("_capture_loop 操作失败: %s", e)
                                cap = None
                            cam_src = "degraded:night"
                            # [2026-11-10] 夜间释放时重置重开计时与黑帧计数，避免白天恢复后立刻触发周期重开
                            _black_frame_streak = 0
                            _last_reopen_time = time.time()
                            _log("[schedule] 时段 %s→%s: 已释放 dshow 句柄，检测暂停（pool 侧切 RTSP 源）"
                                 % (_old_win, _new_win))
                        else:
                            # 白天：恢复 dshow 采集
                            # [2026-11-10] 若 cap 已开则复用，不重开；否则先释放旧句柄再开新，避免泄漏
                            if cap is not None and getattr(cap, "isOpened", lambda: False)():
                                cam_src = "dshow%d" % _camera_index
                                _black_frame_streak = 0
                                _log("[schedule] 时段 %s→%s: dshow 句柄已在开，复用不重开 source=%s"
                                     % (_old_win, _new_win, cam_src))
                            else:
                                if cap is not None:
                                    try: cap.release()
                                    except Exception as e:
                                        _logger.debug("_capture_loop 操作失败: %s", e)
                                    cap = None
                                cap, cam_src = _open_camera_with_validation()
                                if cap is not None:
                                    # [2026-11-10] 恢复成功后重置重开计时，避免同一巡检点立刻触发周期重开
                                    _last_reopen_time = time.time()
                                    _black_frame_streak = 0
                                    _log("[schedule] 时段 %s→%s: 已恢复 dshow 采集 source=%s"
                                         % (_old_win, _new_win, cam_src))
                                else:
                                    _log("[schedule] 时段 %s→%s: dshow 重开失败，保持降级"
                                         % (_old_win, _new_win))
            frame = static_img
            if frame is None and cap is not None and getattr(cap, "isOpened", lambda: False)():
                ok, frame = cap.read()
                if not ok or frame is None:
                    _black_frame_streak += 1
                    time.sleep(0.05)
                    # [P612-fix] read 失败连续超阈值 → 自愈重开
                    if _black_frame_streak >= _black_frame_streak_limit and static_img is None:
                        _log("[P612-selfheal] 连续 read 失败 %d 次 → 重开摄像头" % _black_frame_streak)
                        try: cap.release()
                        except Exception as e:
                            _logger.debug("_capture_loop 操作失败: %s", e)
                        cap = None
                        _black_frame_streak = 0
                    continue
            if frame is None:
                time.sleep(0.2)
                continue

            # [P612-fix] 黑帧检测（只告警，不跳帧）
            _fstd = float(frame.std()) if frame.size else 0.0
            _fmean = float(frame.mean()) if frame.size else 0.0
            _is_black = (0.0 <= _fstd < _black_std_thresh)
            if _is_black:
                _black_frame_streak += 1
                _black_warn_count += 1
                if _black_warn_count <= 3 or _black_warn_count % 100 == 0:
                    _log("[禁假] worker 帧疑似黑帧(std=%.1f<%.1f mean=%.1f) — 只告警不跳过（累计=%d）"
                         % (_fstd, _black_std_thresh, _fmean, _black_warn_count))
            else:
                if _black_frame_streak > 0:
                    _log("[P612-selfheal] 黑帧流恢复（连续黑帧=%d，std=%.1f）"
                         % (_black_frame_streak, _fstd))
                _black_frame_streak = 0

            # [P612-fix] 周期重开（对齐 P490：每 N 秒释放重开，防 DLL 累积）
            _now = time.time()
            if (static_img is None and cap is not None
                    and _now - _last_reopen_time >= _reopen_interval_s
                    and _black_frame_streak < _black_frame_streak_limit):
                _log("[P612-selfheal] 周期重开 DSHOW（对齐 P490，间隔=%.0fs）" % _reopen_interval_s)
                try: cap.release()
                except Exception as e:
                    _logger.debug("_capture_loop 操作失败: %s", e)
                new_cap, new_src = _open_camera_with_validation()
                if new_cap is not None:
                    cap = new_cap
                    cam_src = new_src
                    _last_reopen_time = _now
                    _black_frame_streak = 0
                    _log("[P612-selfheal] 周期重开成功 source=%s" % cam_src)
                else:
                    _log("[P612-selfheal] 周期重开失败（所有 idx 仍黑/不可用），保持旧 cap")
                    # 重开失败时不释放旧句柄（旧句柄至少还能出帧，即使是黑帧）
                    # 重新打开旧 cap（刚才已 release），按稳定身份候选
                    for idx in _camera_candidate_indices:
                        try:
                            c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                            if c.isOpened():
                                cap = c
                                cam_src = "dshow%d" % idx
                                break
                        except Exception as e:
                            _logger.debug("_capture_loop 操作失败: %s", e)
                    _last_reopen_time = _now  # 避免立即重试

            # [P612-fix] 连续黑帧超阈值 → 主动重开（设备恢复后能拿到新句柄）
            if (_black_frame_streak >= _black_frame_streak_limit
                    and static_img is None and cap is not None):
                _log("[P612-selfheal] 连续黑帧 %d 次 → 主动重开摄像头（设备可能已恢复）"
                     % _black_frame_streak)
                try: cap.release()
                except Exception as e:
                    _logger.debug("_capture_loop 操作失败: %s", e)
                new_cap, new_src = _open_camera_with_validation()
                if new_cap is not None:
                    cap = new_cap
                    cam_src = new_src
                    _black_frame_streak = 0
                    _log("[P612-selfheal] 黑帧后重开成功 source=%s" % cam_src)
                else:
                    # 重开失败，保留原状态，继续读黑帧（不产合成帧）
                    _log("[P612-selfheal] 黑帧后重开失败，继续当前句柄")
                    # 重新打开旧 cap，按稳定身份候选
                    for idx in _camera_candidate_indices:
                        try:
                            c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                            if c.isOpened():
                                cap = c
                                cam_src = "dshow%d" % idx
                                break
                        except Exception as e:
                            _logger.debug("_capture_loop 操作失败: %s", e)
                    _black_frame_streak = 0  # 重置避免死循环

            dets = []
            raw_count = 0
            if detector is not None and _yolo_on:
                try:
                    raw = detector.detect(frame)
                    raw_count = len(raw)
                    for d in raw:
                        try:
                            dets.append({"label": getattr(d, "label", ""),
                                         "conf": round(float(getattr(d, "confidence", 0.0)), 3),
                                         "box": [float(x) for x in getattr(d, "bbox", [])]})
                        except Exception:
                            continue
                except Exception as e:  # noqa: BLE001
                    _log("YOLO 推理失败: %r" % e)
            with _latest_lock:
                _latest["detections"] = dets
                _latest["updated_at"] = time.strftime("%H:%M:%S")
                _latest["source"] = cam_src
                _latest["frames"] += 1
                n = _latest["frames"]
            if n % 30 == 0:
                # [P612-diag] 帧级统计 + 检测器原始返回数（只加日志，不改判据/不跳帧）
                try:
                    _fmean2 = float(frame.mean())
                    _fstd2 = float(frame.std())
                    _fshape = "%dx%dx%d" % (frame.shape[1], frame.shape[0], frame.shape[2] if frame.ndim == 3 else 1)
                except Exception:
                    _fmean2 = _fstd2 = -1.0
                    _fshape = "?"
                _det_type = getattr(detector, "_model_type", "none") if detector else "no_detector"
                _log("[P612] 检测 %d 框 source=%s frames=%d | raw=%d mean=%.1f std=%.1f shape=%s det=%s streak=%d"
                     % (len(dets), cam_src, n, raw_count, _fmean2, _fstd2, _fshape, _det_type, _black_frame_streak))
            if static_img is not None:
                time.sleep(1.0)  # 静态图片慢速循环

    if _cam_on:
        _th.Thread(target=_capture_loop, daemon=True).start()

    for line in sys.stdin:
        line = (line or "").strip()
        if not line:
            continue
        # [红线1] 超限行直接拒，不解析不反序列化大对象
        if len(line.encode("utf-8")) > _payload_limit:
            sys.stdout.write(json.dumps(
                {"ok": False, "error": "[P610-payload-guard] 行超上限"}) + "\n")
            sys.stdout.flush()
            continue
        try:
            req = json.loads(line)
        except Exception:
            sys.stdout.write(json.dumps({"ok": False, "error": "bad json"}) + "\n")
            sys.stdout.flush()
            continue

        op = req.get("op", "")
        t0 = time.time()
        try:
            if op == "ping":
                resp = {"ok": True, "xpu_available": xpu_ok, "device": device,
                        "detector_ready": detector is not None}
            elif op == "infer_vision":
                # [红线1] 不接收 frame_b64/大张量；只用小参数（roi/config/timestamp），
                # 帧获取与预处理本应在 worker 内部完成。当前 enable_native=false 无真实帧
                # → 走空帧/测试路径返回降级占位，主进程不崩。
                p = req.get("params") or {}
                _log("infer_vision 小参数=%s device=%s" % (
                    {k: v for k, v in p.items() if k not in ("frame_b64",)}, device))
                if detector is None:
                    resp = {"ok": True, "detections": [], "latency_ms": 0.0,
                            "device": device, "degraded": True}
                else:
                    resp = {"ok": True, "detections": [],
                            "latency_ms": 0.0, "device": device,
                            "degraded": True}
            elif op == "latest_detections":
                # [P612] 主进程拉 worker 最新检测结果（小 JSON，不含帧）
                with _latest_lock:
                    resp = {"ok": True, "device": device,
                            "detections": list(_latest["detections"]),
                            "updated_at": _latest["updated_at"],
                            "source": _latest["source"],
                            "frames": _latest["frames"]}
            elif op == "transcribe":
                # [P625] STT worker：whisper 只在 worker 进程加载（主进程 blocklist 禁入）
                # 受控场景：env TIANDAO_WORKER_STT_AUDIO 注入真实音频文件
                p = req.get("params") or {}
                audio_path = p.get("audio_path") or os.environ.get("TIANDAO_WORKER_STT_AUDIO", "")
                import whisper as _whisper  # 原生只在 worker
                _stt = globals().get("_stt_model")
                if _stt is None:
                    _stt = _whisper.load_model("base")
                    globals()["_stt_model"] = _stt
                if not audio_path or not os.path.exists(audio_path):
                    # [P655] 物理麦克风录音：无受控音频文件时从默认输入设备录 N 秒→whisper
                    try:
                        import sounddevice as _sd, numpy as _np
                        sr = 16000; dur = float(os.environ.get("TIANDAO_PHYS_MIC_SEC", "3"))
                        rec = _sd.rec(int(sr * dur), samplerate=sr, channels=1, dtype="float32")
                        _sd.wait()
                        rec = _np.array(rec, dtype="float32").flatten()
                        r = _stt.transcribe(rec, language="zh")
                        txt = (r.get("text") or "").strip()
                        resp = {"ok": True, "text": txt, "tokens": len(txt), "chars": len(txt),
                                "device": device, "source": "physical_mic"}
                    except Exception as _me:  # noqa: BLE001
                        resp = {"ok": True, "text": "", "chars": 0, "degraded": True,
                                "reason": "mic_record_failed: %r" % _me}
                else:
                    r = _stt.transcribe(audio_path, language="zh")
                    txt = (r.get("text") or "").strip()
                    resp = {"ok": True, "text": txt,
                            "tokens": len(txt), "chars": len(txt),
                            "device": device, "source": "static_file"}
            else:
                resp = {"ok": False, "error": "unknown op: %s" % op}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": "%r" % e}

        try:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception:
            break  # stdout 断 → 退出，主进程检测 EOF 重启

    _log("stdin EOF，worker 退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
