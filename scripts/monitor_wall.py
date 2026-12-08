# -*- coding: utf-8 -*-
"""P279-2 常驻多视角监控：三摄拼接墙 + 多麦电平，刷新监控画面与共享帧缓存。

用法（应用入口，非独立模块）：
    python scripts/monitor_wall.py --interval 2 --duration 10
    --interval 刷新间隔秒（默认 2）  --duration 运行秒数（默认 0=持续至 Ctrl+C）
    --save-dir 缓存目录（默认 data/training_cache/monitor）

共享缓存（训练/推理可读）：latest.npz = {image(3,64,64)归一化, wall 图,
mic_rms, ts}。真实传感器为优先级；任一摄失败降级可用摄/合成灰帧。
"""
import argparse
import os
import time

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _grab_frames(cam_idxs):
    """多摄同开取帧 → 缩放 96x72 RGB float32 列表"""
    frames = []
    for _i in cam_idxs:
        try:
            _c = cv2.VideoCapture(_i, cv2.CAP_DSHOW)
            if not _c.isOpened():
                continue
            _ok, _f = _c.read()
            _c.release()
            if _ok and _f is not None:
                frames.append(cv2.resize(_f, (96, 72)))
        except Exception:
            continue
    return frames


def _mic_rms():
    """多麦电平（任一输入设备 0.4s RMS；失败 None）"""
    try:
        import sounddevice as _sd
        _w = _sd.rec(int(0.4 * 16000), samplerate=16000, channels=1,
                     dtype="float32")
        _sd.wait()
        _w = np.asarray(_w).reshape(-1)
        return float(np.sqrt(np.mean(_w ** 2))) if _w.size else None
    except Exception:
        return None


def _build_wall(frames, rms, ts, labels):
    """三宫格监控墙 + 标题条 + 音频电平条"""
    if len(frames) == 0:
        frames = [np.full((72, 96, 3), 32, dtype=np.uint8)]
    if len(frames) == 1:
        wall = frames[0]
    elif len(frames) == 2:
        wall = np.hstack([frames[0], frames[1]])
    else:
        wall = np.hstack(frames[:3])
    if wall.shape[1] < 400:
        wall = cv2.resize(wall, (960, 300))
    h, w = wall.shape[:2]
    bar = np.full((40, w, 3), 14, dtype=np.uint8)
    txt = "P279 Monitor  %s  |  %s" % (ts, " | ".join(labels[:3]))
    cv2.putText(bar, txt, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (230, 230, 230), 1, cv2.LINE_AA)
    if rms is not None:
        lvl = min(int((rms / 0.08) * w), w)
        cv2.rectangle(bar, (10, 6), (10 + lvl, 22), (0, 190, 0), -1)
        cv2.putText(bar, "MIC=%.4f" % rms, (10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return np.vstack([bar, wall])


_main_scope = type("_Scope", (), {})()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--save-dir", default=None)
    args = ap.parse_args()

    save_dir = args.save_dir or os.path.join(
        PROJECT_ROOT, "data", "training_cache", "monitor")
    os.makedirs(save_dir, exist_ok=True)
    cam_idxs = [0, 1, 2]
    labels = ["Cam0", "Cam1", "Cam2"]
    t_end = time.time() + args.duration if args.duration > 0 else None
    frames_written = 0
    print("[P279] 常驻监控启动 interval=%.1fs duration=%s save=%s"
          % (args.interval, args.duration or "持续", save_dir), flush=True)
    try:
        while t_end is None or time.time() < t_end:
            t0 = time.time()
            frames = _grab_frames(cam_idxs)
            rms = _mic_rms()
            ts = time.strftime("%H:%M:%S")
            wall = _build_wall(frames, rms, ts, labels)
            # 训练/推理共享缓存（真实优先：独立多视角帧 + 音频电平 + 时间戳）
            # [P280] image = (N,3,64,64) 独立视角帧堆叠（与 batch
            # multi_view 契约一致），供 MultiViewFusionEncoder 融合消费
            # [P282] frames (T,N,3,64,64) 多帧环形缓冲 + ts_arr：供
            # 世界模型真实时序学习（相邻帧 = 真实下一时刻）
            train_img = None
            if len(frames) >= 2:
                _views = []
                for _f in frames[:3]:
                    _v = cv2.resize(_f, (64, 64))
                    _v = cv2.cvtColor(_v, cv2.COLOR_BGR2RGB)
                    _views.append(np.asarray(
                        _v, dtype=np.float32).transpose(2, 0, 1) / 255.0)
                train_img = np.stack(_views)  # (N,3,64,64)
            _buf = getattr(_main_scope, "_monitor_buf", None)
            if _buf is None:
                _buf = {"frames": [], "ts": []}
                _main_scope._monitor_buf = _buf
            if train_img is not None:
                _buf["frames"].append(train_img)
                _buf["ts"].append(time.time())
                if len(_buf["frames"]) > 8:
                    _buf["frames"] = _buf["frames"][-8:]
                    _buf["ts"] = _buf["ts"][-8:]
            _frames_arr = np.stack(_buf["frames"]) if _buf["frames"] else None
            _ts_arr = np.array(_buf["ts"]) if _buf["ts"] else None
            np.savez(os.path.join(save_dir, "latest.npz"),
                     image=train_img, frames=_frames_arr, ts_arr=_ts_arr,
                     wall=wall, mic_rms=rms, ts=time.time(),
                     cam_idxs=np.array(cam_idxs))
            cv2.imwrite(os.path.join(save_dir, "monitor_wall.png"), wall)
            frames_written += 1
            print("[P279] frame=%d wall=%s cams=%d mic=%.4f ts=%s"
                  % (frames_written, wall.shape, len(frames),
                     rms if rms is not None else -1, ts), flush=True)
            _spent = time.time() - t0
            if _spent < args.interval:
                time.sleep(args.interval - _spent)
    except KeyboardInterrupt:
        print("[P279] 用户中断", flush=True)
    print("[P279] 常驻监控结束 frames_written=%d" % frames_written, flush=True)


if __name__ == "__main__":
    main()
