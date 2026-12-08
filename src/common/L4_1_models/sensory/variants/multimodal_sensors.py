# -*- coding: utf-8 -*-
"""
多模态感知采集层 - 麦克风(听觉) + 触摸板(触觉) + 扬声器(输出)
复用已有 CameraCapture (camera_capture.py) 提供摄像头能力

设计原则: 每个传感器都是薄包装，不引入重量级依赖。
所有硬件相关依赖都是可选的(optional imports)。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger

import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

from .camera_capture import CameraCapture
import logging
_logger = logging.getLogger(__name__)

HAS_PYAUDIO = False
try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError as e:
    _logger.debug("multimodal_sensors 执行失败: %s", e)

HAS_SOUNDDEVICE = False
try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError as e:
    _logger.debug("multimodal_sensors 执行失败: %s", e)

HAS_PYNPUT = False
try:
    from pynput import mouse
    HAS_PYNPUT = True
except ImportError as e:
    _logger.debug("multimodal_sensors 执行失败: %s", e)

HAS_PYTTSX3 = False
try:
    import pyttsx3
    HAS_PYTTSX3 = True
except ImportError as e:
    _logger.debug("multimodal_sensors 执行失败: %s", e)


class MicrophoneSensor(BaseModule):
    """麦克风传感器 - 实时音频采集

    依赖: sounddevice (可选，回退到 pyaudio)
    """

    def __init__(self, sample_rate: int = 16000, chunk_duration: float = 0.1):
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration)
        self.is_recording = False
        self._stream = None
        self._buffer: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._backend = "sounddevice" if HAS_SOUNDDEVICE else ("pyaudio" if HAS_PYAUDIO else "none")

    def start(self):
        """开始录音"""
        self.is_recording = True

        if self._backend == "sounddevice":
            def _callback(indata, _frames, _time_info, status):
                if not status and self.is_recording:
                    with self._lock:
                        self._buffer.append(indata.copy().flatten())

            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1,
                callback=_callback, blocksize=self.chunk_size
            )
            self._stream.start()

        elif self._backend == "pyaudio":
            self._stream = pyaudio.PyAudio().open(
                format=pyaudio.paFloat32, channels=1,
                rate=self.sample_rate, input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=lambda in_data, _fc, _ti, _st: (
                    self._buffer.append(
                        np.frombuffer(in_data, dtype=np.float32)
                    ), pyaudio.paContinue
                ) if self.is_recording else (None, pyaudio.paComplete)
            )
        else:
            print("[Microphone] sounddevice/pyaudio 均未安装，音频采集不可用")

    def read(self, duration: float = 1.0) -> Optional[np.ndarray]:
        """读取指定时长音频"""
        if not self.is_recording:
            return None

        deadline = time.time() + duration
        while time.time() < deadline and len(self._buffer) < 5:
            time.sleep(0.01)

        with self._lock:
            if self._buffer:
                data = np.concatenate(self._buffer)
                self._buffer.clear()
                return data.astype(np.float32)
        return None

    def extract_features(self, audio_data: np.ndarray) -> np.ndarray:
        """提取基础音频特征（不依赖 librosa）"""
        if audio_data is None or len(audio_data) < 10:
            return np.array([0.0, 0.0], dtype=np.float32)

        energy = float(np.mean(audio_data ** 2))
        signs = np.sign(audio_data)
        zero_crossing = float(np.sum(np.abs(np.diff(signs))) / len(audio_data))
        return np.array([energy, zero_crossing], dtype=np.float32)

    def stop(self):
        self.is_recording = False
        if self._stream:
            try:
                if hasattr(self._stream, 'stop'):
                    self._stream.stop()
                if hasattr(self._stream, 'close'):
                    self._stream.close()
            except Exception as e:
                _logger.debug("stop 执行失败: %s", e)
                import traceback; import logging
                get_logger("multimodal_sensors").debug('skip: %s', traceback.format_exc()[-120:])
            self._stream = None


class TouchpadSensor(BaseModule):
    """触摸板传感器 - 鼠标/触控板位置 + 简单手势识别

    依赖: pynput (可选，回退到 pyautogui)
    """

    def __init__(self):
        self.touch_position: Tuple[int, int] = (0, 0)
        self.is_pressed = False
        self._history: List[Tuple[int, int, float]] = []
        self._listener = None
        self._backend = "pynput" if HAS_PYNPUT else "pyautogui"

    def start(self):
        if self._backend == "pynput":
            def _on_move(x, y):
                self.touch_position = (x, y)
                self._history.append((x, y, time.time()))
                if len(self._history) > 100:
                    self._history.pop(0)

            def _on_click(x, y, button, pressed):
                self.is_pressed = pressed
                self.touch_position = (x, y)

            self._listener = mouse.Listener(on_move=_on_move, on_click=_on_click)
            self._listener.start()
        else:
            try:
                import pyautogui
                self._pyautogui = pyautogui
            except ImportError as e:
                _logger.debug("start 执行失败: %s", e)

    def get_position(self) -> Tuple[int, int]:
        if self._backend == "pyautogui":
            try:
                pos = self._pyautogui.position()
                return (pos.x, pos.y)
            except Exception as e:
                _logger.warning("get_position 执行失败: %s", e)
                return (0, 0)
        return self.touch_position

    def get_gesture(self) -> str:
        """识别简单手势: swipe_left/right/up/down, tap, none"""
        recent = self._history[-20:]
        if len(recent) < 5:
            return "tap" if self.is_pressed else "none"

        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        dx = xs[-1] - xs[0]
        dy = ys[-1] - ys[0]

        threshold = 50
        if abs(dx) > abs(dy) and abs(dx) > threshold:
            return "swipe_right" if dx > 0 else "swipe_left"
        if abs(dy) > threshold:
            return "swipe_down" if dy > 0 else "swipe_up"
        return "tap" if self.is_pressed else "none"

    def stop(self):
        if self._listener:
            try:
                self._listener.stop()
            except Exception as e:
                _logger.debug("stop 执行失败: %s", e)
                import traceback; import logging
                get_logger("multimodal_sensors").debug('skip: %s', traceback.format_exc()[-120:])
            self._listener = None


class SpeakerOutput(BaseModule):
    """扬声器输出 - 文字转语音 + 音频播放

    依赖: pyttsx3 (可选) + sounddevice (可选)
    """

    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
        self._tts_engine = None

    def _get_tts(self):
        if self._tts_engine is None and HAS_PYTTSX3:
            try:
                self._tts_engine = pyttsx3.init()
            except Exception as e:
                _logger.debug("_get_tts 执行失败: %s", e)
                import traceback; import logging
                get_logger("multimodal_sensors").debug('skip: %s', traceback.format_exc()[-120:])
        return self._tts_engine

    def speak(self, text: str):
        """文字转语音播报"""
        engine = self._get_tts()
        if engine:
            try:
                engine.say(text)
                engine.runAndWait()
                return
            except Exception as e:
                _logger.debug("speak 执行失败: %s", e)
                import traceback; import logging
                get_logger("multimodal_sensors").debug('skip: %s', traceback.format_exc()[-120:])
        print(f"[语音] {text}")

    def play_audio(self, audio_data: np.ndarray):
        """播放音频波形"""
        if HAS_SOUNDDEVICE:
            try:
                sd.play(audio_data.astype(np.float32), self.sample_rate)
            except Exception as e:
                _logger.warning("play_audio 执行失败: %s", e)
                print("[Speaker] 音频播放失败")


class MultimodalSensorHub(BaseModule):
    """多模态感知中心——统一管理所有传感器

    特点:
      - 一个 start_all() 启动全部传感器
      - 一个 poll() 返回统一的 SensoryData
      - 一个 stop_all() 关闭全部传感器
      - 任何传感器不可用时自动降级，不影响其他传感器
    """

    def __init__(self, camera_id: int = 0, use_microphone: bool = True,
                 use_touchpad: bool = True, open_dshow_camera: bool = True):
        self.camera = CameraCapture(camera_id)
        self.microphone = MicrophoneSensor() if use_microphone else None
        self.touchpad = TouchpadSensor() if use_touchpad else None
        self.speaker = SpeakerOutput()
        self._cam_ok = False
        # [P502-v10i 原因级] dshow 摄像头由 UnifiedHardwarePool 独占持有并推
        # UnifiedSensorPool camera/rgb。open_dshow_camera=False 时本 hub 不二次 open
        # 同一 index（DSHOW 独占冲突/0xC0000374 治理），相机帧直接复用池帧
        # （CameraCapture.capture_frame 已 pool-first）。默认 True 保持既有调用方行为。
        self._open_dshow_camera = open_dshow_camera

    def start_all(self):
        """启动全部传感器"""
        if self._open_dshow_camera:
            self._cam_ok = self.camera.initialize()
            if not self._cam_ok:
                print("[SensorHub] 摄像头初始化失败")
        else:
            # 复用池帧模式：不打开 dshow，CameraCapture.capture_frame 从
            # UnifiedSensorPool camera/rgb 取帧（UnifiedHardwarePool 为唯一 dshow 持有者）。
            self._cam_ok = False

        if self.microphone:
            self.microphone.start()
        if self.touchpad:
            self.touchpad.start()

    def poll(self, audio_duration: float = 0.5) -> SensoryData:
        """采集一帧多模态数据"""
        data = SensoryData(timestamp=time.time())

        if self._cam_ok:
            data.visual = self.camera.capture_frame()

        if self.microphone and self.microphone.is_recording:
            data.audio = self.microphone.read(duration=audio_duration)

        if self.touchpad:
            data.touch = self.touchpad.get_position()
            data.touch_gesture = self.touchpad.get_gesture()

        return data

    def say(self, text: str):
        """语音播报"""
        self.speaker.speak(text)

    def stop_all(self):
        """关闭全部传感器"""
        if self._cam_ok:
            self.camera.release()
        if self.microphone:
            self.microphone.stop()
        if self.touchpad:
            self.touchpad.stop()

    def get_status(self) -> Dict[str, Any]:
        return {
            "camera_ok": self._cam_ok,
            "microphone_ok": self.microphone is not None and self.microphone.is_recording,
            "touchpad_ok": self.touchpad is not None,
            "camera_info": self.camera.get_camera_info() if self._cam_ok else {},
        }


__all__ = [
    "MicrophoneSensor",
    "TouchpadSensor",
    "SpeakerOutput",
    "MultimodalSensorHub",
]
