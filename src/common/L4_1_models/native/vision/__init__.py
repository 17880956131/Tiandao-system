"""Native Vision 加速 — 视觉帧编码器 (ctypes 桥接)

封装 frame_encoder.dll 提供的 FrameExtractor C++ 类。
参考 Colibri C 层视觉处理设计：零拷贝帧提取、共享内存队列。

优雅降级：DLL 不可用时 NATIVE_VISION_AVAILABLE=False，调用方应回退到 Python 实现。
"""
from __future__ import annotations

import ctypes
import logging
from typing import Optional

from .. import load_native_dll, DLL_EXT

logger = logging.getLogger("TiandaoNative.Vision")

_dll = load_native_dll(f"frame_encoder{DLL_EXT}")

# 是否可用（DLL 加载成功）
NATIVE_VISION_AVAILABLE: bool = _dll is not None

if NATIVE_VISION_AVAILABLE:
    # 设置函数签名
    _dll.frame_extractor_create.argtypes = [ctypes.c_int]
    _dll.frame_extractor_create.restype = ctypes.c_void_p

    _dll.frame_extractor_destroy.argtypes = [ctypes.c_void_p]
    _dll.frame_extractor_destroy.restype = None

    _dll.frame_extractor_write.argtypes = [
        ctypes.c_void_p,  # extractor
        ctypes.POINTER(ctypes.c_uint8),  # data
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # w, h, c
    ]
    _dll.frame_extractor_write.restype = ctypes.c_int

    _dll.frame_extractor_read_oldest.argtypes = [
        ctypes.c_void_p,  # extractor
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),  # out_data
        ctypes.POINTER(ctypes.c_int),  # out_width
        ctypes.POINTER(ctypes.c_int),  # out_height
        ctypes.POINTER(ctypes.c_int),  # out_channels
        ctypes.POINTER(ctypes.c_uint64),  # out_timestamp
    ]
    _dll.frame_extractor_read_oldest.restype = ctypes.c_int

    _dll.frame_extractor_drop_oldest.argtypes = [ctypes.c_void_p]
    _dll.frame_extractor_drop_oldest.restype = None

    _dll.frame_extractor_count.argtypes = [ctypes.c_void_p]
    _dll.frame_extractor_count.restype = ctypes.c_int


class FrameExtractor:
    """C++ 帧提取器的 Python 包装（生产者-消费者模式帧队列）

    仅在 NATIVE_VISION_AVAILABLE=True 时可用。
    不可用时实例化将抛出 RuntimeError。
    """

    def __init__(self, buffer_size: int = 1000):
        if not NATIVE_VISION_AVAILABLE:
            raise RuntimeError(
                "Native vision DLL 不可用，请运行 build_native.ps1 或使用 Python 回退实现"
            )
        self._handle = _dll.frame_extractor_create(buffer_size)
        if not self._handle:
            raise RuntimeError("frame_extractor_create 返回空句柄")
        self._closed = False

    def write(self, data: bytes, width: int, height: int, channels: int) -> bool:
        """写入一帧（内部深拷贝）

        Args:
            data: 原始像素数据 (bytes)
            width/height/channels: 帧尺寸

        Returns:
            True=成功, False=缓冲区满
        """
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        return bool(_dll.frame_extractor_write(
            self._handle, buf, width, height, channels
        ))

    def read_oldest(self) -> Optional[dict]:
        """读取最旧帧的元数据

        Returns:
            dict 包含 data(bytes), width, height, channels, timestamp
            或 None（队列为空）
        """
        out_data = ctypes.POINTER(ctypes.c_uint8)()
        out_w = ctypes.c_int()
        out_h = ctypes.c_int()
        out_c = ctypes.c_int()
        out_ts = ctypes.c_uint64()

        ok = _dll.frame_extractor_read_oldest(
            self._handle,
            ctypes.byref(out_data),
            ctypes.byref(out_w),
            ctypes.byref(out_h),
            ctypes.byref(out_c),
            ctypes.byref(out_ts),
        )
        if not ok:
            return None

        size = out_w.value * out_h.value * out_c.value
        raw = ctypes.string_at(out_data, size)
        return {
            "data": raw,
            "width": out_w.value,
            "height": out_h.value,
            "channels": out_c.value,
            "timestamp": out_ts.value,
        }

    def drop_oldest(self) -> None:
        """丢弃最旧帧"""
        _dll.frame_extractor_drop_oldest(self._handle)

    @property
    def count(self) -> int:
        """当前缓冲区帧数"""
        return _dll.frame_extractor_count(self._handle)

    def close(self) -> None:
        """释放 native 资源"""
        if not self._closed and self._handle:
            _dll.frame_extractor_destroy(self._handle)
            self._handle = None
            self._closed = True

    def __del__(self):
        self.close()
