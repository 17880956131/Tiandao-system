# -*- coding: utf-8 -*-
"""
音频接口 - HAL层（L0_0_adapters/hardware/audio.py）

实现实际的录音和播放功能，使用sounddevice库。
支持流式音频采集、播放、设备枚举。

架构：
    操作系统内核（音频设备） → HAL(audio.py) → 持续感知引擎 → 全脑模型
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# 延迟导入sounddevice（避免无音频设备环境导入失败）
_sd = None


def _get_sd():
    """延迟导入sounddevice"""
    global _sd
    if _sd is None:
        try:
            import sounddevice as sd
            _sd = sd
        except ImportError:
            logger.warning("sounddevice未安装，音频功能不可用")
            _sd = False
    return _sd if _sd is not False else None


class AudioInterface:
    """音频接口（HAL层）

    统一的音频访问接口，支持录音、播放、流式采集。
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = 'float32',
        block_size: int = 1024,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.block_size = block_size

        self.is_recording = False
        self.is_playing = False
        self._recording_stream = None
        self._playback_stream = None
        self._recorded_data: List[np.ndarray] = []
        self._callback: Optional[Callable] = None

        self._input_device = None
        self._output_device = None
        self._auto_detect_devices()

        logger.info(
            "音频接口初始化: %dHz, %d声道, dtype=%s",
            sample_rate, channels, dtype,
        )

    def _auto_detect_devices(self):
        """自动检测输入输出设备"""
        sd = _get_sd()
        if sd is None:
            self._input_device = None
            self._output_device = None
            return

        try:
            devices = sd.query_devices()
            default_input = sd.default.device[0]
            default_output = sd.default.device[1]

            if default_input is not None and default_input >= 0:
                self._input_device = int(default_input)
                logger.info("检测到输入设备: %s", devices[default_input]['name'])
            if default_output is not None and default_output >= 0:
                self._output_device = int(default_output)
                logger.info("检测到输出设备: %s", devices[default_output]['name'])
        except Exception as e:
            logger.warning("自动检测音频设备失败: %s", e)
            self._input_device = None
            self._output_device = None

    def start_recording(
        self,
        duration: Optional[float] = None,
        callback: Optional[Callable] = None,
    ) -> bool:
        """开始录音

        Args:
            duration: 录音时长（秒），None表示持续录音直到stop
            callback: 音频块回调函数 callback(audio_block, frames, time_info)

        Returns:
            bool: 是否成功开始
        """
        sd = _get_sd()
        if sd is None:
            logger.error("sounddevice不可用，无法录音")
            return False

        if self.is_recording:
            logger.warning("已经在录音中")
            return False

        try:
            self._recorded_data = []
            self._callback = callback

            def audio_callback(indata, frames, time_info, status):
                if status:
                    logger.debug("录音状态: %s", status)
                audio_block = indata.copy()
                self._recorded_data.append(audio_block)
                if self._callback is not None:
                    try:
                        self._callback(audio_block, frames, time_info)
                    except Exception as e:
                        logger.debug("音频回调异常: %s", e)

            self._recording_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                blocksize=self.block_size,
                device=self._input_device,
                callback=audio_callback,
            )
            self._recording_stream.start()
            self.is_recording = True
            logger.info("开始录音: %dHz, %d声道", self.sample_rate, self.channels)

            # 如果指定了时长，启动定时器自动停止
            if duration is not None:
                import threading
                timer = threading.Timer(duration, self.stop_recording)
                timer.daemon = True
                timer.start()

            return True
        except Exception as e:
            logger.error("开始录音失败: %s", e)
            self.is_recording = False
            return False

    def stop_recording(self) -> Optional[np.ndarray]:
        """停止录音

        Returns:
            Optional[np.ndarray]: 录音数据（形状: [samples, channels]）
        """
        if not self.is_recording:
            return None

        try:
            if self._recording_stream is not None:
                self._recording_stream.stop()
                self._recording_stream.close()
                self._recording_stream = None

            self.is_recording = False

            if self._recorded_data:
                audio_data = np.concatenate(self._recorded_data, axis=0)
                logger.info("停止录音: %.2f秒, %d样本",
                            len(audio_data) / self.sample_rate, len(audio_data))
                return audio_data
            return None
        except Exception as e:
            logger.error("停止录音失败: %s", e)
            self.is_recording = False
            return None

    def record(self, duration: float) -> Optional[np.ndarray]:
        """录制指定时长的音频（阻塞式）

        Args:
            duration: 录音时长（秒）

        Returns:
            Optional[np.ndarray]: 录音数据
        """
        sd = _get_sd()
        if sd is None:
            logger.error("sounddevice不可用，无法录音")
            return None

        try:
            logger.info("录制%.2f秒音频...", duration)
            audio_data = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                device=self._input_device,
            )
            # 超时看门：部分 PortAudio 设备在损坏/不兼容时 sd.wait() 会永久挂起，
            # 这里主动轮询隐式流状态，超过 duration+2s 仍活跃即判定无响应，
            # 停止流并返回 None（调用方按录音失败降级，不拖死感知 tick）。
            import time
            try:
                stream = sd.get_stream()
            except Exception:  # noqa: BLE001
                stream = None
            if stream is not None:
                deadline = time.perf_counter() + float(duration) + 2.0
                while time.perf_counter() < deadline:
                    try:
                        if getattr(stream, "stopped", False) or not getattr(stream, "active", True):
                            break
                    except Exception:  # noqa: BLE001
                        break
                    sd.sleep(100)
                try:
                    if getattr(stream, "active", False):
                        stream.stop(ignore_errors=True)
                        logger.warning(
                            "录音超过 %.1fs 未结束，设备疑似无响应，已停止并返回 None",
                            float(duration) + 2.0)
                        return None
                except Exception:  # noqa: BLE001
                    pass
            sd.wait(ignore_errors=True)
            logger.info("录制完成: %d样本", len(audio_data))
            return audio_data
        except Exception as e:
            logger.error("录制失败: %s", e)
            return None

    def start_playback(
        self,
        audio_data: np.ndarray,
        loop: bool = False,
    ) -> bool:
        """开始播放音频

        Args:
            audio_data: 音频数据（形状: [samples, channels]）
            loop: 是否循环播放

        Returns:
            bool: 是否成功开始
        """
        sd = _get_sd()
        if sd is None:
            logger.error("sounddevice不可用，无法播放")
            return False

        if self.is_playing:
            self.stop_playback()

        try:
            self._playback_stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                blocksize=self.block_size,
                device=self._output_device,
            )
            self._playback_stream.start()
            self._playback_stream.write(audio_data)
            self.is_playing = True
            logger.info("开始播放: %.2f秒", len(audio_data) / self.sample_rate)
            return True
        except Exception as e:
            logger.error("开始播放失败: %s", e)
            self.is_playing = False
            return False

    def stop_playback(self):
        """停止播放"""
        if not self.is_playing:
            return

        try:
            if self._playback_stream is not None:
                self._playback_stream.stop()
                self._playback_stream.close()
                self._playback_stream = None
            self.is_playing = False
            logger.info("停止播放")
        except Exception as e:
            logger.error("停止播放失败: %s", e)
            self.is_playing = False

    def play(self, audio_data: np.ndarray) -> bool:
        """播放音频（阻塞式）

        Args:
            audio_data: 音频数据

        Returns:
            bool: 是否成功
        """
        sd = _get_sd()
        if sd is None:
            logger.error("sounddevice不可用，无法播放")
            return False

        try:
            sd.play(audio_data, samplerate=self.sample_rate, device=self._output_device)
            sd.wait()
            return True
        except Exception as e:
            logger.error("播放失败: %s", e)
            return False

    def get_recording_status(self) -> Dict[str, Any]:
        """获取录音状态"""
        duration = 0.0
        if self._recorded_data:
            total_samples = sum(len(block) for block in self._recorded_data)
            duration = total_samples / self.sample_rate

        return {
            'is_recording': self.is_recording,
            'sample_rate': self.sample_rate,
            'channels': self.channels,
            'recorded_duration': duration,
            'input_device': self._input_device,
        }

    def get_playback_status(self) -> Dict[str, Any]:
        """获取播放状态"""
        return {
            'is_playing': self.is_playing,
            'sample_rate': self.sample_rate,
            'channels': self.channels,
            'output_device': self._output_device,
        }

    def set_sample_rate(self, rate: int):
        """设置采样率"""
        if self.is_recording or self.is_playing:
            logger.warning("正在录音/播放中，无法修改采样率")
            return
        self.sample_rate = rate
        logger.info("采样率设置为: %d", rate)

    def set_channels(self, channels: int):
        """设置声道数"""
        if self.is_recording or self.is_playing:
            logger.warning("正在录音/播放中，无法修改声道数")
            return
        self.channels = channels
        logger.info("声道数设置为: %d", channels)

    @staticmethod
    def list_devices() -> List[Dict[str, Any]]:
        """列出所有音频设备

        Returns:
            List[Dict]: 设备列表
        """
        sd = _get_sd()
        if sd is None:
            return []

        try:
            devices = sd.query_devices()
            result = []
            for i, dev in enumerate(devices):
                result.append({
                    'index': i,
                    'name': dev['name'],
                    'input_channels': dev['max_input_channels'],
                    'output_channels': dev['max_output_channels'],
                    'default_samplerate': dev['default_samplerate'],
                    'is_default_input': (sd.default.device[0] == i),
                    'is_default_output': (sd.default.device[1] == i),
                })
            return result
        except Exception as e:
            logger.error("列出音频设备失败: %s", e)
            return []

    def get_status(self) -> Dict[str, Any]:
        """获取综合状态"""
        return {
            'available': _get_sd() is not None,
            'recording': self.get_recording_status(),
            'playback': self.get_playback_status(),
        }

    def release(self):
        """释放音频资源"""
        self.stop_recording()
        self.stop_playback()
        logger.info("音频接口已释放")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def create_audio_interface(
    sample_rate: int = 16000,
    channels: int = 1,
) -> AudioInterface:
    """创建音频接口实例（工厂函数）"""
    return AudioInterface(sample_rate=sample_rate, channels=channels)


__all__ = ['AudioInterface', 'create_audio_interface']
