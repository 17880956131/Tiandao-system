# -*- coding: utf-8 -*-
"""视觉输入/输出 — 图像加载、保存、相机捕获、虚拟屏幕"""

import logging
import multiprocessing as mp
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger("Vision.IO")


def load_image(path: str, color_mode: str = "bgr") -> Optional[np.ndarray]:
    try:
        import cv2
        if not Path(path).exists():
            logger.warning("图像不存在: %s", path)
            return None
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning("图像解码失败: %s", path)
            return None
        if color_mode == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except ImportError:
        logger.error("cv2 不可用，回退到 PIL")
        try:
            from PIL import Image
            img = Image.open(path)
            arr = np.array(img.convert("RGB"))
            if color_mode == "bgr":
                arr = arr[:, :, ::-1]
            return arr
        except Exception as e:
            logger.error("图像加载失败: %s — %s", path, str(e)[:80])
            return None


def save_image(path: str, img: np.ndarray) -> bool:
    try:
        import cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(path), img)
    except ImportError:
        try:
            from PIL import Image
            arr = img[:, :, ::-1] if img.shape[-1] == 3 else img
            Image.fromarray(arr).save(path)
            return True
        except Exception as e:
            logger.error("图像保存失败: %s — %s", path, str(e)[:80])
            return False


# ═══════════════════════════════════════════════════════════
# 屏幕捕获：dxcam 主用(GPU) + mss 自动回退，统一返回 RGB ndarray
# [2026-11-07] 独立 worker 进程隔离 dxcam COM/堆崩溃；故障计数切 mss；定时探测恢复
# ═══════════════════════════════════════════════════════════
_SCREEN_CFG = {
    "backends": ["dxcam", "mss"],
    "fps_limit": 30,
    "fail_threshold": 3,
    "recovery_probe_sec": 15,
    "worker_timeout_ms": 500,
}

def _load_screen_cfg():
    """经 config_router 读 vision.screen_capture，失败用默认值。"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        c = load_yaml_config("vision")
        sc = (c or {}).get("screen_capture") or {}
        for k in _SCREEN_CFG:
            if k in sc:
                _SCREEN_CFG[k] = sc[k]
    except Exception as e:
        logger.debug("_load_screen_cfg 操作失败: %s", e)
    return _SCREEN_CFG


def _dxcam_worker(out_q, ctrl_q, region, fps):
    """Windows spawn worker：独立进程内跑 dxcam，主进程经队列取帧。
    只 import dxcam/numpy，不引入项目重模块。
    region: dxcam 约定 (left,top,right,bottom) 绝对坐标；None=全屏。"""
    import sys
    try:
        import dxcam
        cam = dxcam.create(output_color="RGB")
        cam.start(region=region) if region else cam.start()
        interval = 1.0 / max(fps, 1)
        while True:
            try:
                cmd = ctrl_q.get_nowait()
                if cmd == "stop":
                    break
            except Exception as e:
                logger.debug("_dxcam_worker 操作失败: %s", e)
            f = cam.get_latest_frame()
            out_q.put(f if f is not None else None)
            time.sleep(interval)
        cam.stop()
    except Exception as e:
        out_q.put(("__worker_error__", str(e)[:120]))
        sys.exit(1)


def _mss_region_to_dxcam(region):
    """mss (left,top,width,height) -> dxcam (left,top,right,bottom)。None 透传。"""
    if not region:
        return None
    l, t, w, h = region
    return (l, t, l + w, t + h)


class _ScreenCapture:
    """双后端屏捕单例。dxcam worker 进程 + mss 进程内回退。"""

    def __init__(self):
        self.cfg = _load_screen_cfg()
        self._mode = self.cfg["backends"][0]
        self._proc = None
        self._out_q = None
        self._ctrl_q = None
        self._fail = 0
        self._last_recovery_try = 0.0
        self._region = None  # 当前 worker 用的 mss 口径 region
        self._lock = threading.Lock()

    def _start_dxcam(self, region=None):
        try:
            ctx = mp.get_context("spawn")
            self._out_q = ctx.Queue(maxsize=4)
            self._ctrl_q = ctx.Queue()
            dxcam_region = _mss_region_to_dxcam(region)
            self._proc = ctx.Process(
                target=_dxcam_worker,
                args=(self._out_q, self._ctrl_q, dxcam_region, self.cfg["fps_limit"]),
                daemon=True)
            self._proc.start()
            self._region = region
            time.sleep(0.6)  # 等 worker 建 dxcam
            return self._proc.is_alive()
        except Exception as e:
            logger.warning("dxcam worker 启动失败: %s", str(e)[:80])
            return False

    def _stop_dxcam(self):
        try:
            if self._ctrl_q is not None:
                self._ctrl_q.put("stop")
        except Exception as e:
            logger.debug("_stop_dxcam 操作失败: %s", e)
        try:
            if self._proc is not None and self._proc.is_alive():
                self._proc.join(timeout=1.0)
        except Exception as e:
            logger.debug("_stop_dxcam 操作失败: %s", e)
        self._proc = None
        # 清空旧队列
        self._out_q = None

    def _grab_dxcam(self):
        # 首次使用启动 worker；worker 死了不在这里自动重启（交给恢复探测），
        # 让连续 None 触发 fail_threshold -> 切 mss。
        if self._proc is None:
            return None
        if not self._proc.is_alive():
            return None
        try:
            f = self._out_q.get(timeout=self.cfg["worker_timeout_ms"] / 1000.0)
            if isinstance(f, tuple) and f and f[0] == "__worker_error__":
                return None
            return f  # RGB ndarray 或 None
        except Exception:
            return None

    def _grab_mss(self, region=None):
        """mss 回退：显式 BGRA->RGB（修历史 R/B 对调）。"""
        try:
            import cv2
            import mss
            with mss.mss() as sct:
                mon = sct.monitors[0]
                if region:
                    mon = {"top": region[1], "left": region[0],
                           "width": region[2], "height": region[3]}
                frame = np.array(sct.grab(mon))
                return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        except Exception as e:
            logger.debug("_grab_mss 操作失败: %s", e)
        try:
            from PIL import ImageGrab
            return np.array(ImageGrab.grab())  # PIL 返回 RGB
        except Exception:
            return None

    def grab(self, region=None):
        with self._lock:
            # region 变化且 worker 在跑：停旧 worker，下一次按新 region 启动
            if region != self._region and self._proc is not None:
                self._stop_dxcam()
            if self._mode == "dxcam":
                # 首次或 region 变更后启动 worker，带预热重试
                if self._proc is None:
                    f = None
                    if self._start_dxcam(region):
                        for _ in range(10):
                            f = self._grab_dxcam()
                            if f is not None:
                                break
                            time.sleep(0.3)
                else:
                    f = self._grab_dxcam()
                if f is None:
                    self._fail += 1
                    if self._fail >= self.cfg["fail_threshold"]:
                        logger.warning("dxcam 连续失败 %d 帧，切 mss 回退", self._fail)
                        self._stop_dxcam()
                        self._mode = "mss"
                        self._fail = 0
                        self._last_recovery_try = time.time()
                        return self._grab_mss(region)
                else:
                    self._fail = 0
                return f
            else:
                # mss 回退分支：定时探测 dxcam 恢复
                now = time.time()
                if now - self._last_recovery_try > self.cfg["recovery_probe_sec"]:
                    self._last_recovery_try = now
                    if self._start_dxcam(region):
                        for _ in range(10):
                            f2 = self._grab_dxcam()
                            if f2 is not None:
                                logger.info("dxcam 恢复探测成功，切回 dxcam")
                                self._mode = "dxcam"
                                self._fail = 0
                                return f2
                            time.sleep(0.3)
                        self._stop_dxcam()
                return self._grab_mss(region)


_SINGLETON: Optional[_ScreenCapture] = None


def _get_screen():
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = _ScreenCapture()
    return _SINGLETON


def capture_screen(region: Optional[Tuple[int, int, int, int]] = None
                   ) -> Optional[np.ndarray]:
    """抓取屏幕，统一返回 RGB 三通道 ndarray。
    dxcam(GPU) 主用，连续失败自动切 mss，定时探测恢复 dxcam。
    region: (left, top, width, height)。"""
    try:
        return _get_screen().grab(region)
    except Exception as e:
        logger.warning("屏幕捕获失败: %s", str(e)[:80])
        return None


def load_image_batch(paths: list, color_mode: str = "rgb",
                      target_size: Optional[Tuple[int, int]] = None
                      ) -> np.ndarray:
    batch = []
    for p in paths:
        img = load_image(p, color_mode)
        if img is not None:
            if target_size:
                img = resize(img, target_size)
            batch.append(img)
    if not batch:
        return np.zeros((0, 0, 0), dtype=np.float32)
    max_h = max(img.shape[0] for img in batch)
    max_w = max(img.shape[1] for img in batch)
    padded = np.zeros((len(batch), max_h, max_w, 3), dtype=np.float32)
    for i, img in enumerate(batch):
        padded[i, :img.shape[0], :img.shape[1], :] = img
    return padded


def resize(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    try:
        import cv2
        return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    except ImportError:
        if img.shape[:2] == size:
            return img
        return np.array(Image.fromarray(
            img.astype(np.uint8)).resize((size[1], size[0])))


def to_bgr(img: np.ndarray) -> np.ndarray:
    if len(img.shape) < 3 or img.shape[-1] == 1:
        return img
    try:
        import cv2
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except ImportError:
        return img[:, :, ::-1] if img.shape[-1] == 3 else img


try:
    from PIL import Image
except ImportError:
    Image = None
