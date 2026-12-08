"""Native Memory 加速 — 向量检索引擎 (ctypes 桥接)

封装 vector_search.dll 提供的 VectorIndex C++ 类。
参考 Scritty MemoryService 设计：高性能向量相似度搜索。

支持距离类型：欧氏距离、余弦相似度、内积。

优雅降级：DLL 不可用时 NATIVE_MEMORY_AVAILABLE=False，调用方应回退到 Python 实现。
"""
from __future__ import annotations

import ctypes
import logging
from typing import List, Tuple

import numpy as np

from .. import load_native_dll, DLL_EXT

logger = logging.getLogger("TiandaoNative.Memory")

# 距离类型常量（与 C 侧 TD_DIST_* 对齐）
DIST_EUCLIDEAN = 0
DIST_COSINE = 1
DIST_INNER_PRODUCT = 2

_dll = load_native_dll(f"vector_search{DLL_EXT}")

# 是否可用
NATIVE_MEMORY_AVAILABLE: bool = _dll is not None

if NATIVE_MEMORY_AVAILABLE:
    _dll.vector_index_create.argtypes = [ctypes.c_int, ctypes.c_int]
    _dll.vector_index_create.restype = ctypes.c_void_p

    _dll.vector_index_destroy.argtypes = [ctypes.c_void_p]
    _dll.vector_index_destroy.restype = None

    _dll.vector_index_add.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    _dll.vector_index_add.restype = ctypes.c_int

    _dll.vector_index_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    _dll.vector_index_search.restype = ctypes.c_int

    _dll.vector_index_size.argtypes = [ctypes.c_void_p]
    _dll.vector_index_size.restype = ctypes.c_int

    _dll.vector_index_dimension.argtypes = [ctypes.c_void_p]
    _dll.vector_index_dimension.restype = ctypes.c_int


class VectorIndex:
    """C++ 向量索引的 Python 包装

    仅在 NATIVE_MEMORY_AVAILABLE=True 时可用。
    """

    def __init__(self, dim: int, dist_type: int = DIST_COSINE):
        if not NATIVE_MEMORY_AVAILABLE:
            raise RuntimeError(
                "Native memory DLL 不可用，请运行 build_native.ps1 或使用 Python 回退实现"
            )
        self._handle = _dll.vector_index_create(dim, dist_type)
        if not self._handle:
            raise RuntimeError("vector_index_create 返回空句柄")
        self._closed = False
        self._dim = dim

    def add(self, vec: np.ndarray, vec_id: int) -> bool:
        """添加一个向量到索引

        Args:
            vec: float32 数组，长度必须等于 dim
            vec_id: 向量 ID

        Returns:
            True=成功, False=维度不匹配
        """
        if vec.shape[0] != self._dim:
            return False
        arr = np.ascontiguousarray(vec, dtype=np.float32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        return bool(_dll.vector_index_add(self._handle, ptr, vec_id))

    def search(self, query: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        """搜索 Top-K 最近邻

        Args:
            query: float32 查询向量
            k: 返回数量

        Returns:
            [(id, distance), ...] 列表，按距离升序
        """
        arr = np.ascontiguousarray(query, dtype=np.float32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        out_ids = (ctypes.c_int * k)()
        out_dists = (ctypes.c_float * k)()

        n = _dll.vector_index_search(
            self._handle, ptr, k, out_ids, out_dists
        )
        return [(out_ids[i], out_dists[i]) for i in range(n)]

    @property
    def size(self) -> int:
        return _dll.vector_index_size(self._handle)

    @property
    def dimension(self) -> int:
        return _dll.vector_index_dimension(self._handle)

    def close(self) -> None:
        if not self._closed and self._handle:
            _dll.vector_index_destroy(self._handle)
            self._handle = None
            self._closed = True

    def __del__(self):
        self.close()
