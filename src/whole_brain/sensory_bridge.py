# -*- coding: utf-8 -*-
"""
实时传感器采集桥接 — 为全脑pipeline提供真实硬件数据

懒加载单例：
  - 摄像头: 首次调用时打开cv2.VideoCapture，保持常开，每次read一帧
  - 麦克风: 首次调用时启动sounddevice后台录音流，环形缓冲最近1秒音频
  - 如果硬件不可用，静默返回None，不阻塞pipeline

设计原则：
  - 零依赖降级：没有cv2/sounddevice也不报错
  - 非阻塞：采集失败时快速返回None
  - 单例复用：不重复打开设备
  - 可关闭：pipeline不需要时不占用设备
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional, Dict, Any

import numpy as np

_logger = logging.getLogger("sensory_bridge")

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_CONFIG_PATH = os.path.join(
    _PROJECT_ROOT, "configs", "model", "sensory", "sensory_bridge.yaml")
# [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _CONFIG_PATH = _get_cfg("sensory_bridge", required=False) or _DEFAULT_CONFIG_PATH
except Exception:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    """读取 sensory_bridge.yaml（L8：缺失/异常 → 空 dict，audio_input=auto 零回归）"""
    try:
        import yaml
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg if isinstance(cfg, dict) else {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.debug("sensory_bridge 配置加载失败(回退默认): %s", e)
        return {}


class _SensorBridge:
    """实时传感器桥接（懒加载单例）

    [P118] 模型不直接碰硬件，通过本桥接（系统层）访问：
      - list_hardware(): 查询可用硬件清单
      - get_camera_frame(camera_id): 获取指定摄像头帧
      - get_microphone_audio(): 获取麦克风音频
      - play_audio(): 通过扬声器播放音频（硬件级TTS闭环）
    """

    _instance: Optional["_SensorBridge"] = None
    _lock = threading.Lock()

    def __init__(self):
        # 多摄像头支持（P118）
        self._cam_caps: Dict[int, Any] = {}  # camera_id -> VideoCapture
        self._cam_ok: Dict[int, bool] = {}
        self._cam_init_attempted: Dict[int, bool] = {}
        self._cam_count: Optional[int] = None  # 枚举到的摄像头数量

        self._audio_stream = None
        self._audio_buffer = np.zeros(16000, dtype=np.float32)  # 1秒@16kHz环形缓冲
        self._audio_write_pos = 0
        self._audio_sr = 16000
        self._audio_ok = False
        self._audio_init_attempted = False
        self._audio_lock = threading.Lock()
        self._audio_device_name: Optional[str] = None   # 实际选中的输入设备名
        self._audio_device_idx: Optional[int] = None    # 实际选中的输入设备索引
        self._audio_devices: list = []                  # 枚举到的输入设备快照

        # 扬声器输出（P118）
        self._speaker_ok = False
        self._speaker_init_attempted = False
        self._speaker_device_name: Optional[str] = None

    @classmethod
    def get_instance(cls) -> "_SensorBridge":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── 摄像头（多摄像头支持 P118）──

    def _enumerate_cameras(self) -> int:
        """枚举可用摄像头数量（尝试打开索引0-9，能打开的计数）

        [P490 加固] 原实现 cv2.VideoCapture(0-9) 循环枚举：摄像头索引不可用时
        内部 obsensor/ffmpeg DLL 加载失败会触发进程级崩溃（KERNELBASE
        0xc06d007f——Python try/except 无法捕获，实测服务端启动即退）。
        改为：Windows 用 PnP 设备计数（不调 cv2，无 DLL 风险）；非 Windows
        用子进程试开隔离（崩溃只杀子进程）。
        """
        if self._cam_count is not None:
            return self._cam_count
        try:
            import subprocess
            import sys
            if sys.platform == "win32":
                _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：powershell 子进程不弹控制台窗
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-PnpDevice -Class Camera -Status OK | Measure-Object | Select -Expand Count"],
                    capture_output=True, text=True, timeout=10, creationflags=_cf)
                n = int((r.stdout or "0").strip() or "0")
                self._cam_count = max(0, min(n, 10))
                _logger.info("枚举到 %d 个可用摄像头（PnP 预检）", self._cam_count)
                return self._cam_count
            probe = ("import cv2,sys;cap=cv2.VideoCapture(0);"
                     "sys.exit(0 if (cap is not None and cap.isOpened()) else 1)")
            r = subprocess.run([sys.executable, "-c", probe],
                               capture_output=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._cam_count = 1 if r.returncode == 0 else 0
            return self._cam_count
        except Exception:
            self._cam_count = 0
            return 0

    def _init_camera(self, camera_id: int = 0) -> bool:
        """懒加载初始化指定摄像头（P118：多摄像头）"""
        if camera_id in self._cam_init_attempted and self._cam_init_attempted[camera_id]:
            return self._cam_ok.get(camera_id, False)
        self._cam_init_attempted[camera_id] = True
        try:
            import cv2
            for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
                try:
                    cap = cv2.VideoCapture(camera_id, backend)
                    if cap is not None and cap.isOpened():
                        for _ in range(2):
                            cap.read()
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            self._cam_caps[camera_id] = cap
                            self._cam_ok[camera_id] = True
                            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                            _logger.info("摄像头[%d]已接入: %dx%d (backend=%s)",
                                         camera_id, w, h,
                                         "DirectShow" if backend == cv2.CAP_DSHOW else "default")
                            return True
                        cap.release()
                except Exception:
                    continue
            _logger.warning("摄像头[%d]不可用（所有后端均失败）", camera_id)
        except ImportError:
            _logger.warning("cv2未安装，视觉输入不可用")
        except Exception as e:
            _logger.warning("摄像头[%d]初始化异常: %s", camera_id, e)
        self._cam_ok[camera_id] = False
        return False

    def get_camera_frame(self, camera_id: int = 0) -> Optional[np.ndarray]:
        """获取一帧真实摄像头图像（BGR格式），失败返回None

        Args:
            camera_id: 摄像头索引（0=默认，1/2=额外摄像头）
        """
        if not self._init_camera(camera_id):
            return None
        try:
            cap = self._cam_caps.get(camera_id)
            if cap is None:
                return None
            ret, frame = cap.read()
            if ret and frame is not None:
                return frame
        except Exception as e:
            _logger.debug("摄像头[%d]read失败: %s", camera_id, e)
        return None

    # ── 麦克风 ──

    def _init_microphone(self) -> bool:
        """懒加载初始化麦克风（后台持续录音）

        2026-08-20 基础设施：枚举全部输入设备（含蓝牙耳机），
        配置驱动选择（audio_input: auto=默认设备 / "设备名子串"=模糊匹配），
        找不到指定设备时 L8 回退默认设备（零回归）。设备名来自本地 sounddevice，零联网。
        """
        if self._audio_init_attempted:
            return self._audio_ok
        self._audio_init_attempted = True
        try:
            import sounddevice as sd

            # 选择采样率16kHz，单声道
            sr = 16000
            channels = 1
            block_size = 400  # 25ms @ 16kHz

            def _audio_callback(indata, frames, time_info, status):
                if status:
                    pass  # 忽略xruns等非致命状态
                try:
                    chunk = indata[:, 0] if indata.ndim > 1 else indata.flatten()
                    if chunk.size == 0:
                        return
                    # 重采样到16kHz（如果设备不是16kHz）
                    if sr != self._audio_sr:
                        # 简单线性重采样
                        ratio = self._audio_sr / sr
                        new_len = int(len(chunk) * ratio)
                        indices = np.linspace(0, len(chunk) - 1, new_len)
                        chunk = np.interp(indices, np.arange(len(chunk)), chunk).astype(np.float32)
                    with self._audio_lock:
                        buf_len = len(self._audio_buffer)
                        write_len = min(len(chunk), buf_len)
                        if write_len < len(chunk):
                            chunk = chunk[-write_len:]
                        end = self._audio_write_pos + write_len
                        if end <= buf_len:
                            self._audio_buffer[self._audio_write_pos:end] = chunk
                        else:
                            first = buf_len - self._audio_write_pos
                            self._audio_buffer[self._audio_write_pos:] = chunk[:first]
                            self._audio_buffer[:end - buf_len] = chunk[first:]
                        self._audio_write_pos = end % buf_len
                except Exception as e:
                    _logger.debug("音频回调写入异常: %s", e)

            # [2026-08-20 基础设施] 输入设备枚举 + 配置选择（蓝牙耳机听力设备接入）
            dev_idx: Optional[int] = None
            dev_name: Optional[str] = None
            try:
                all_devs = sd.query_devices()
                inputs = [
                    (i, d.get("name", "")) for i, d in enumerate(all_devs)
                    if int(d.get("max_input_channels", 0) or 0) > 0
                ]
                self._audio_devices = [{"index": i, "name": n} for i, n in inputs]
                cfg = _load_config()
                want = (cfg.get("audio_input") or "auto")
                if want and str(want).strip().lower() != "auto":
                    key = str(want).strip().lower()
                    for i, n in inputs:
                        if key in str(n).lower():
                            dev_idx, dev_name = i, n
                            break
                    if dev_idx is None:
                        _logger.warning(
                            "配置指定输入设备 %r 未找到（枚举 %d 个输入设备），回退默认设备",
                            want, len(inputs))
            except Exception as e:  # noqa: BLE001 — L8 枚举失败回退默认
                _logger.debug("输入设备枚举失败(回退默认): %s", e)
                self._audio_devices = []

            self._audio_device_idx = dev_idx
            self._audio_device_name = dev_name
            kwargs = dict(samplerate=sr, channels=channels, dtype='float32',
                          blocksize=block_size, callback=_audio_callback)
            if dev_idx is not None:
                kwargs["device"] = dev_idx
            self._audio_stream = sd.InputStream(**kwargs)
            self._audio_stream.start()
            self._audio_ok = True
            if dev_name is not None:
                _logger.info("听力设备(输入): %s (idx=%s) @%dHz", dev_name, dev_idx, sr)
            else:
                dev = sd.query_devices(None, 'input')
                self._audio_device_name = dev['name'] if dev else "default"
                _logger.info("麦克风已接入(默认): %s @%dHz", self._audio_device_name, sr)
            # 等待100ms积累初始数据
            time.sleep(0.1)
            return True
        except ImportError:
            _logger.warning("sounddevice未安装，音频输入不可用")
        except Exception as e:
            _logger.warning("麦克风初始化异常: %s", e)
        self._audio_ok = False
        return False

    def get_activation_report(self) -> Dict[str, Any]:
        """[L13] 传感器激活报告（摄像头 + 音频输入设备状态）"""
        return {
            "camera": {
                "ok": self._cam_ok,
                "initialized": self._cam_init_attempted,
            },
            "microphone": {
                "ok": self._audio_ok,
                "initialized": self._audio_init_attempted,
                "device": self._audio_device_name,
                "device_index": self._audio_device_idx,
                "input_devices": self._audio_devices,
            },
        }

    def get_microphone_audio(self, duration_sec: float = 0.5) -> Optional[np.ndarray]:
        """获取最近duration_sec秒的麦克风音频（float32, 16kHz, 单声道）"""
        if not self._init_microphone():
            return None
        try:
            n_samples = int(duration_sec * self._audio_sr)
            with self._audio_lock:
                buf_len = len(self._audio_buffer)
                n = min(n_samples, buf_len)
                start = (self._audio_write_pos - n) % buf_len
                if start + n <= buf_len:
                    chunk = self._audio_buffer[start:start + n].copy()
                else:
                    chunk = np.concatenate([
                        self._audio_buffer[start:],
                        self._audio_buffer[:n - (buf_len - start)]
                    ]).copy()
            return chunk
        except Exception as e:
            _logger.debug("麦克风read失败: %s", e)
        return None

    # ── 扬声器输出（P118：硬件级TTS闭环）──

    def _init_speaker(self) -> bool:
        """懒加载初始化扬声器（查询输出设备，不独占）"""
        if self._speaker_init_attempted:
            return self._speaker_ok
        self._speaker_init_attempted = True
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            outputs = [
                (i, d.get("name", "")) for i, d in enumerate(devices)
                if int(d.get("max_output_channels", 0) or 0) > 0
            ]
            if outputs:
                default = sd.query_devices(None, 'output')
                self._speaker_device_name = default.get('name') if default else outputs[0][1]
                self._speaker_ok = True
                _logger.info("扬声器已接入: %s (共 %d 个输出设备)",
                             self._speaker_device_name, len(outputs))
                return True
        except ImportError:
            _logger.warning("sounddevice未安装，扬声器输出不可用")
        except Exception as e:
            _logger.warning("扬声器初始化异常: %s", e)
        self._speaker_ok = False
        return False

    def play_audio(self, audio: np.ndarray, sample_rate: int = 16000,
                   blocking: bool = True) -> bool:
        """通过扬声器播放音频（硬件级TTS闭环）

        Args:
            audio: float32音频数组（单声道）
            sample_rate: 采样率
            blocking: 是否阻塞等待播放完成

        Returns:
            True=播放成功，False=失败
        """
        if not self._init_speaker():
            return False
        try:
            import sounddevice as sd
            audio = np.asarray(audio, dtype=np.float32)
            if audio.ndim > 1:
                audio = audio.flatten()
            # 归一化防止爆音
            peak = np.abs(audio).max()
            if peak > 1.0:
                audio = audio / peak
            sd.play(audio, samplerate=sample_rate)
            if blocking:
                sd.wait()
            return True
        except Exception as e:
            _logger.warning("扬声器播放失败: %s", e)
            return False

    # ── 硬件清单查询（P118：模型通过系统层查询可用硬件）──

    def list_hardware(self) -> Dict[str, Any]:
        """查询可用硬件清单（模型不直接碰硬件，通过本接口查询）

        Returns:
            {
                'cameras': {'count': N, 'devices': [{id, width, height}]},
                'microphones': {'count': N, 'devices': [{index, name}], 'active': name},
                'speakers': {'count': N, 'active': name},
                'touch': {'available': bool},  # 触控（占位）
            }
        """
        result = {
            'cameras': {'count': 0, 'devices': []},
            'microphones': {'count': 0, 'devices': [], 'active': None},
            'speakers': {'count': 0, 'active': None},
            'touch': {'available': False},
        }

        # 摄像头
        try:
            n_cams = self._enumerate_cameras()
            result['cameras']['count'] = n_cams
            for i in range(n_cams):
                if self._init_camera(i):
                    cap = self._cam_caps.get(i)
                    if cap is not None:
                        result['cameras']['devices'].append({
                            'id': i,
                            'width': int(cap.get(3) or 0),
                            'height': int(cap.get(4) or 0),
                        })
        except Exception as e:
            _logger.debug("list_hardware 操作失败: %s", e)

        # 麦克风
        try:
            import sounddevice as sd
            all_devs = sd.query_devices()
            inputs = [
                {'index': i, 'name': d.get('name', '')}
                for i, d in enumerate(all_devs)
                if int(d.get('max_input_channels', 0) or 0) > 0
            ]
            result['microphones']['count'] = len(inputs)
            result['microphones']['devices'] = inputs
            if self._audio_ok:
                result['microphones']['active'] = self._audio_device_name
        except Exception as e:
            _logger.debug("list_hardware 操作失败: %s", e)

        # 扬声器
        try:
            import sounddevice as sd
            all_devs = sd.query_devices()
            outputs = [d for d in all_devs if int(d.get('max_output_channels', 0) or 0) > 0]
            result['speakers']['count'] = len(outputs)
            if self._speaker_ok:
                result['speakers']['active'] = self._speaker_device_name
        except Exception as e:
            _logger.debug("list_hardware 操作失败: %s", e)

        # 触控（Windows触控检测，占位）
        try:
            import ctypes
            # GetSystemMetrics(95) = SM_DIGITIZER，返回触控支持
            digitizer = ctypes.windll.user32.GetSystemMetrics(95)
            result['touch']['available'] = bool(digitizer & 0x1)  # NID_INTEGRATED_TOUCH
        except Exception as e:
            _logger.debug("list_hardware 操作失败: %s", e)

        return result

    # ── 释放资源 ──

    def shutdown(self):
        """释放硬件资源"""
        # 释放所有摄像头
        for cam_id, cap in list(self._cam_caps.items()):
            try:
                cap.release()
            except Exception as e:
                _logger.debug("camera[%d] release error: %s", cam_id, e)
        self._cam_caps.clear()
        self._cam_ok.clear()
        self._cam_init_attempted.clear()
        self._cam_count = None

        if self._audio_stream is not None:
            try:
                self._audio_stream.stop()
                self._audio_stream.close()
            except Exception as e:
                _logger.debug("音频流释放异常: %s", e)
            self._audio_stream = None
            self._audio_ok = False
            self._audio_init_attempted = False
        _SensorBridge._instance = None


# 便捷全局访问
def get_real_sensory(modality: str, camera_id: int = 0) -> Optional[np.ndarray]:
    """获取指定模态的真实硬件数据

    Args:
        modality: "vision" 返回BGR图像帧(np.ndarray uint8 HWC)，
                  "audio"  返回最近0.5秒音频(float32 16kHz)，
                  其他模态返回None
        camera_id: 摄像头索引（vision模态时有效）

    Returns:
        数据ndarray或None（硬件不可用时）
    """
    bridge = _SensorBridge.get_instance()
    if modality == "vision":
        return bridge.get_camera_frame(camera_id=camera_id)
    elif modality == "audio":
        return bridge.get_microphone_audio()
    return None


def list_hardware() -> Dict[str, Any]:
    """[P118] 查询可用硬件清单（模型通过系统层查询，不直接碰硬件）"""
    return _SensorBridge.get_instance().list_hardware()


def play_audio(audio: np.ndarray, sample_rate: int = 16000,
               blocking: bool = True) -> bool:
    """[P118] 通过扬声器播放音频（硬件级TTS闭环）"""
    return _SensorBridge.get_instance().play_audio(
        audio, sample_rate=sample_rate, blocking=blocking)


def auto_fill_sensory_gaps(state: Dict[str, Any],
                           modalities=("vision", "audio")) -> Dict[str, str]:
    """自动填充state中缺失的感官模态数据（从真实硬件采集）

    对于state中不存在的模态键，尝试从真实摄像头/麦克风采集数据。
    不覆盖已有数据。

    Returns:
        {"vision": "real"|"unavailable", "audio": ...}
    """
    result = {}
    for mod in modalities:
        if mod in state and state[mod] is not None:
            result[mod] = "provided"
            continue
        data = get_real_sensory(mod)
        if data is not None:
            state[mod] = data
            result[mod] = "real"
        else:
            result[mod] = "unavailable"
    return result


def shutdown_sensors():
    """关闭传感器并释放资源"""
    if _SensorBridge._instance is not None:
        _SensorBridge._instance.shutdown()
