# -*- coding: utf-8 -*-
"""FfmpegCamera — 经 ffmpeg(DirectShow) 的真实摄像头取帧。

[P1052 相机诊断批] 真正根因（实测，非 OpenCV 后端/索引问题）：
当前 python 宿主进程运行在 **低完整性（MIC RID=4096，Low）**，而 USB 视频
设备内核对象的安全描述符不向低完整性进程授予写/访问权，因此：
  - 进程内 OpenCV 的 MSMF/DSHOW 对索引/设备名/@device_pnp 全部无法激活；
  - 本进程派生的 ffmpeg 子进程继承低完整性，DirectShow BindToObject 同样失败；
  - 中完整性（Medium，RID=8192）进程派生的 ffmpeg 可枚举并真实取帧，
    证明硬件/驱动/隐私/占用均健康。

低完整性进程无法自行创建更高完整性进程，故在低完整性宿主内本模块不能取帧；
需在中完整性的交互式终端运行（见 capture_frames 的前置校验）。本模块提供：
  - 配置驱动：configs/services/data/ffmpeg_camera.yaml，经 config_router 加载
  - 落盘路径经 path_canon.canonicalize 规范化（canonical 数据集）
  - load_frames_from_dir：读取由中完整性进程落盘的真实帧供下游消费
  - 无 torch 持有、无可训练参数、无优化器、无 backward → 数据管线组件，非训练孤岛

真实数据，禁 randn/合成/缓存回放。
"""
from __future__ import annotations

import ctypes
import logging
import shutil
import subprocess
import time
from ctypes import wintypes
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger("FfmpegCamera")

# 完整性级别 RID（Mandatory Label S-1-16-<rid>）
MIC_LOW = 4096
MIC_MEDIUM = 8192
MIC_HIGH = 12288


def current_integrity_rid() -> int:
    """读取当前进程的完整性级别 RID（仅 Windows）。"""
    k = ctypes.windll.kernel32
    adv = ctypes.windll.advapi32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    adv.OpenProcessToken.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.OpenProcessToken.restype = wintypes.BOOL
    adv.GetTokenInformation.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    adv.GetTokenInformation.restype = wintypes.BOOL
    adv.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    adv.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
    adv.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
    adv.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]

    token = wintypes.HANDLE()
    if not adv.OpenProcessToken(k.GetCurrentProcess(), 0x8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    buf = (ctypes.c_ubyte * 256)()
    returned = wintypes.DWORD()
    if not adv.GetTokenInformation(token, 25, buf, 256, ctypes.byref(returned)):
        raise ctypes.WinError(ctypes.get_last_error())
    # TOKEN_MANDATORY_LABEL 包裹一个 SID_AND_ATTRIBUTES，PSID 位于偏移 0
    psid = ctypes.cast(ctypes.addressof(buf),
                       ctypes.POINTER(ctypes.c_void_p))[0]
    pcnt = adv.GetSidSubAuthorityCount(psid)
    pdw = adv.GetSidSubAuthority(psid,
                                 wintypes.DWORD(pcnt.contents.value - 1))
    return int(pdw.contents.value)


def _load_config() -> dict:
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        return load_yaml_config("ffmpeg_camera") or {}
    except Exception as e:  # noqa: BLE001 — 配置不可读走默认，不阻断
        logger.warning("ffmpeg_camera 配置加载失败，走默认值: %s", e)
        return {}


def _read_exact(stream, size: int) -> Optional[bytes]:
    """从管道读满 size 字节；流提前结束返回 None。"""
    chunks: List[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    if remaining:
        return None
    return b"".join(chunks)


class FfmpegCamera:
    """经 ffmpeg dshow 取真实摄像头帧。"""

    def __init__(self, device: Optional[str] = None,
                 ffmpeg_path: Optional[str] = None,
                 width: Optional[int] = None,
                 height: Optional[int] = None,
                 timeout_s: Optional[float] = None):
        cfg = _load_config()
        cam = cfg.get("camera", {}) or {}
        dset = cfg.get("dataset", {}) or {}

        self.device = device or cam.get("device", "UGREEN Camera 1080P")
        self.width = int(width if width is not None else cam.get("width", 320))
        self.height = int(height if height is not None else cam.get("height", 240))
        self.timeout_s = float(
            timeout_s if timeout_s is not None else cam.get("timeout_s", 15))
        self.ffmpeg_path = (
            ffmpeg_path or cam.get("ffmpeg_path") or self._detect_ffmpeg())

        self.logical_name = dset.get("logical_name", "camera_capture")
        self.dataset_root = dset.get("root", "data/datasets/camera_capture")

    @staticmethod
    def _detect_ffmpeg() -> str:
        # 仅 PATH 探测，不硬编码绝对路径；自定义路径走配置 camera.ffmpeg_path
        return shutil.which("ffmpeg") or "ffmpeg"

    def _build_command(self, count: int) -> List[str]:
        return [
            self.ffmpeg_path, "-hide_banner", "-loglevel", "error",
            "-f", "dshow", "-i", "video=" + self.device,
            "-vf", "scale=%d:%d" % (self.width, self.height),
            "-frames:v", str(count),
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]

    def _attempt_capture(self, count: int):
        """单次 ffmpeg 取帧尝试，返回 (frames, stderr)。"""
        proc = subprocess.Popen(
            self._build_command(count),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_size = self.width * self.height * 3
        frames: List[np.ndarray] = []
        for _ in range(count):
            buf = _read_exact(proc.stdout, frame_size)
            if buf is None:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(
                self.height, self.width, 3)
            frames.append(arr.copy())
        try:
            proc.wait(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
        stderr = proc.stderr.read().decode("utf-8", "ignore")
        return frames, stderr

    def capture_frames(self, count: int = 1, retries: int = 3) -> List[np.ndarray]:
        """抓 count 帧真实画面，返回 BGR uint8 (H,W,3) 列表。

        前置：宿主须为中完整性及以上；低完整性进程对相机设备 ACCESS_DENIED，
        且无法自行创建更高完整性进程，故直接给出可执行错误而非空转重试。
        USB/DirectShow 在中完整性下偶发 BindToObject 失败，做有限重试（退避）。
        """
        rid = current_integrity_rid()
        if rid < MIC_MEDIUM:
            raise PermissionError(
                "当前进程完整性 RID=%d（Low），相机内核对象拒绝低完整性访问。"
                "请在中完整性（Medium）的交互式终端运行本取帧，或由中完整性进程"
                "先将真实帧落盘后再用 load_frames_from_dir 消费；低完整性进程无法"
                "自行提权。" % rid)
        if not Path(self.ffmpeg_path).exists():
            raise FileNotFoundError(
                "ffmpeg 不存在: %s" % self.ffmpeg_path)
        last_err = ""
        for attempt in range(max(1, retries)):
            frames, stderr = self._attempt_capture(count)
            if frames:
                if stderr:
                    logger.debug("ffmpeg stderr: %s", stderr[:200])
                return frames
            last_err = stderr
            logger.warning(
                "ffmpeg 取帧第 %d 次失败: %s", attempt + 1, stderr[:160])
            time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("ffmpeg 取帧失败（重试 %d 次）: %s" %
                           (retries, last_err[:300]))

    def capture_frame(self) -> np.ndarray:
        return self.capture_frames(1)[0]

    def load_frames_from_dir(self, directory: Optional[str] = None,
                             pattern: str = "*.png") -> List[np.ndarray]:
        """读取由中完整性进程落盘的真实帧（BGR uint8 (H,W,3)）。

        低完整性进程可读取位于低完整性标签树内的真实帧；这是消费真实相机数据、
        而非合成/回放的合法路径。目录经 path_canon.canonicalize 规范化。
        """
        import cv2

        from common.L5_0_core.path_canon import path_canon
        rel = directory or path_canon.canonicalize(self.dataset_root)
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        src_dir = Path(PROJECT_ROOT) / rel
        if not src_dir.exists():
            raise FileNotFoundError("真实帧目录不存在: %s" % src_dir)
        frames: List[np.ndarray] = []
        for target in sorted(src_dir.glob(pattern)):
            frame = cv2.imread(str(target), cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
        if not frames:
            raise RuntimeError("目录未读到真实帧: %s" % src_dir)
        logger.info("从磁盘读取真实帧 %d 张 ← %s", len(frames), src_dir)
        return frames

    def save_dataset(self, frames: List[np.ndarray],
                     tag: Optional[str] = None) -> List[Path]:
        """落 canonical 数据集（路径经 path_canon.canonicalize），返回写入路径。"""
        import cv2

        from common.L5_0_core.path_canon import path_canon
        rel = path_canon.canonicalize(self.dataset_root)
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        out_dir = Path(PROJECT_ROOT) / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        prefix = tag or self.logical_name
        written: List[Path] = []
        for i, frame in enumerate(frames):
            target = out_dir / "%s_%s_%03d.png" % (prefix, stamp, i)
            ok = cv2.imwrite(str(target), frame)
            if ok:
                written.append(target)
        logger.info("真实帧落盘 %d 张 → %s", len(written), out_dir)
        return written

    def push_to_buffer(self, frames: List[np.ndarray],
                       buffer=None) -> int:
        """真实帧注入全脑数据缓冲（provenance=real_external），返回写入条数。"""
        import torch

        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
            PROV_REAL, get_shared_data_buffer,
        )
        # 显式 None 判断：缓冲类定义了 __len__，空缓冲为假，不能用真值判断，
        # 否则会误回退到共享缓冲
        data_buffer = (buffer if buffer is not None
                       else get_shared_data_buffer())
        written = 0
        for frame in frames:
            chw = np.transpose(frame, (2, 0, 1)).astype(np.float32) / 255.0
            sample = {"images": torch.from_numpy(chw), "provenance": PROV_REAL}
            written += int(data_buffer.add(sample))
        return written


_camera: Optional[FfmpegCamera] = None


def get_ffmpeg_camera() -> FfmpegCamera:
    """共享 FfmpegCamera 单例。"""
    global _camera
    if _camera is None:
        _camera = FfmpegCamera()
    return _camera
