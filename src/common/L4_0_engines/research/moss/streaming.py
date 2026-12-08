# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.research.moss_streaming_types import StreamChunk
r"""MOSS-TTS 流式调度器 + 输出估算 + 分块分词器

下沉到 L4_0_engines/research/moss/ 以消除 L4→L5 反向依赖。
原位置: L5_0_core/moss/streaming.py
"""

import logging
import time
import threading
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_l = logging.getLogger(__name__)


class StreamingScheduler(BaseModule):

    CHUNK_SIZE = 40
    OVERLAP_SIZE = 4
    HOLDBACK_TOKENS = 3

    def __init__(self, chunk_size: int = None,
                 overlap_size: int = None):
        self._chunk_size = chunk_size or self.CHUNK_SIZE
        self._overlap = overlap_size or self.OVERLAP_SIZE
        self._buffer: deque = deque()
        self._output_buffer: List[np.ndarray] = []
        self._step = 0
        self._prefilled = False
        self._finished = False
        self._lock = threading.Lock()
        self._callback: Optional[Callable] = None

    def set_callback(self, cb: Callable):
        self._callback = cb

    def prefill(self, prefix_data: List[Any]) -> List[StreamChunk]:
        with self._lock:
            self._buffer.extend(prefix_data[-self._chunk_size:])
            self._prefilled = True
            chunks = []
            while len(self._buffer) >= self._chunk_size:
                chunk_data = [self._buffer.popleft() for _ in range(self._chunk_size)]
                chunk = StreamChunk(
                    data=np.array(chunk_data) if isinstance(chunk_data[0], (int, float)) else chunk_data,
                    index=self._step,
                )
                chunks.append(chunk)
                self._step += 1
            return chunks

    def step(self, token: Any) -> Optional[StreamChunk]:
        with self._lock:
            self._buffer.append(token)

            if len(self._buffer) >= self._chunk_size:
                chunk_data = [self._buffer.popleft() for _ in range(self._chunk_size)]
                chunk = StreamChunk(
                    data=np.array(chunk_data) if isinstance(chunk_data[0], (int, float)) else chunk_data,
                    index=self._step,
                )
                self._step += 1

                if self._callback:
                    try:
                        self._callback(chunk)
                    except Exception as e:
                        _l.debug("TAG-MP-1: %s", e)

                return chunk
            return None

    def finish(self) -> List[StreamChunk]:
        with self._lock:
            self._finished = True
            chunks = []

            while self._buffer:
                remaining = list(self._buffer)
                padding = [0] * (self._chunk_size - len(remaining))
                chunk_data = remaining + padding
                chunk = StreamChunk(
                    data=np.array(chunk_data),
                    index=self._step,
                    is_last=(len(self._buffer) <= self._chunk_size),
                )
                chunks.append(chunk)
                self._step += 1
                self._buffer.clear()

            return chunks

    def apply_crossfade(self, prev_chunk: np.ndarray,
                        curr_chunk: np.ndarray) -> np.ndarray:
        if self._overlap <= 0:
            return curr_chunk

        overlap_len = min(self._overlap, len(prev_chunk), len(curr_chunk))
        if overlap_len == 0:
            return curr_chunk

        fade_out = np.linspace(1, 0, overlap_len)
        fade_in = np.linspace(0, 1, overlap_len)

        result = np.copy(curr_chunk)
        result[:overlap_len] = (
            prev_chunk[-overlap_len:] * fade_out +
            curr_chunk[:overlap_len] * fade_in
        )

        return result

    def reset(self):
        with self._lock:
            self._buffer.clear()
            self._output_buffer.clear()
            self._step = 0
            self._prefilled = False
            self._finished = False

    @property
    def has_pending(self) -> bool:
        return len(self._buffer) > 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "chunk_size": self._chunk_size,
            "overlap": self._overlap,
            "step": self._step,
            "buffer_size": len(self._buffer),
            "prefilled": self._prefilled,
            "finished": self._finished,
        }


class OutputSizer(BaseModule):

    ZH_TOKENS_PER_CHAR = 3.098
    EN_TOKENS_PER_CHAR = 0.867
    DEFAULT_TOKENS_PER_CHAR = 1.5

    def __init__(self):
        self._lang_ratio = 1.0
        self._history: deque = deque(maxlen=20)

    def detect_language(self, text: str) -> str:
        zh_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff'
                       or '\u3400' <= c <= '\u4dbf')
        en_chars = sum(1 for c in text if c.isascii() and c.isalpha())

        if zh_chars > en_chars * 3:
            return "zh"
        return "en"

    def estimate_tokens(self, text: str) -> int:
        lang = self.detect_language(text)
        char_count = len(text)

        if lang == "zh":
            tokens = int(char_count * self.ZH_TOKENS_PER_CHAR)
        elif lang == "en":
            tokens = int(char_count * self.EN_TOKENS_PER_CHAR)
        else:
            tokens = int(char_count * self.DEFAULT_TOKENS_PER_CHAR)

        self._history.append({"text_len": char_count, "est_tokens": tokens, "lang": lang})
        return max(1, tokens)

    def estimate_duration_range(self, text: str) -> Dict[str, int]:
        base = self.estimate_tokens(text)
        return {
            "min": max(1, int(base * 0.5)),
            "target": base,
            "max": int(base * 1.5),
        }

    def get_recent_ratios(self) -> float:
        if not self._history:
            return self.DEFAULT_TOKENS_PER_CHAR
        ratios = [h["est_tokens"] / max(1, h["text_len"]) for h in self._history]
        return float(np.mean(ratios))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "zh_ratio": self.ZH_TOKENS_PER_CHAR,
            "en_ratio": self.EN_TOKENS_PER_CHAR,
            "recent_ratio": round(self.get_recent_ratios(), 2),
            "samples": len(self._history),
        }


class ChunkTokenizer(BaseModule):

    HOLD_BACK = 3
    MIN_CHUNK_CHARS = 8
    SENTENCE_BOUNDARIES = {'。', '！', '？', '.', '!', '?', '\n', '；', ';'}

    def __init__(self, hold_back: int = None,
                 min_chunk: int = None):
        self._hold_back = hold_back or self.HOLD_BACK
        self._min_chunk = min_chunk or self.MIN_CHUNK_CHARS
        self._full_text = ""
        self._sent_tokens = 0
        self._buffer: List[str] = []
        self._chunk_count = 0

    def push_delta(self, delta_text: str) -> Optional[List[str]]:
        self._full_text += delta_text
        self._buffer = list(self._full_text)

        chunks = []
        for i in range(len(self._buffer) - 1, -1, -1):
            if self._buffer[i] in self.SENTENCE_BOUNDARIES:
                end = i + 1
                if end >= self._min_chunk:
                    chunk = "".join(self._buffer[:end])
                    self._buffer = self._buffer[end:]
                    chunks.append(chunk)
                    self._chunk_count += 1
                    break

        return chunks if chunks else None

    def get_pending_before_holdback(self) -> Optional[str]:
        if len(self._buffer) <= self._hold_back:
            return None
        sent = "".join(self._buffer[:-self._hold_back])
        self._buffer = self._buffer[-self._hold_back:]
        return sent

    def flush(self) -> str:
        remaining = "".join(self._buffer)
        self._buffer.clear()
        return remaining

    def reset(self):
        self._full_text = ""
        self._sent_tokens = 0
        self._buffer.clear()
        self._chunk_count = 0

    @property
    def pending_length(self) -> int:
        return len(self._buffer)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "hold_back": self._hold_back,
            "min_chunk": self._min_chunk,
            "total_text_len": len(self._full_text),
            "chunks": self._chunk_count,
            "pending": self.pending_length,
        }


__all__ = ["StreamChunk", "StreamingScheduler", "OutputSizer", "ChunkTokenizer"]
