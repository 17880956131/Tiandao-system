# -*- coding: utf-8 -*-
"""SegmentASR — 服务层分段转写提供方（离线 faster-whisper，保留 {start,end,text}）。

定位（第二层服务层，不动模型内部）:
  - 与 local_stt_bridge / RealASR 的文本-only 路径区分：本提供方面向离线批处理，
    显式保留 faster-whisper 分段时间戳，供字幕对齐与文本-音频配对语料使用。
  - 模型懒加载（规则W）：首次 transcribe 才构造 WhisperModel；整批结束 release()
    释放句柄并 gc，不在服务进程长期驻留权重。
  - 离线优先：主模型指向本地 ctranslate2 快照目录（config model_dir），强制
    HF_HUB_OFFLINE=1，杜绝 Hub 联网超时；主目录缺失才按档位名兜底（L8 降级）。

L8 自护：任何加载/转写异常不抛出，返回带 error 字段的结果 dict，segments 为空。
"""
from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("media_corpus.asr")


class SegmentASR:
    """本地 faster-whisper 分段转写（CPU int8，懒加载，可释放）。"""

    def __init__(self, model_dir: str, fallback_model_size: str = "tiny",
                 device: str = "cpu", compute_type: str = "int8",
                 language: str = "zh", beam_size: int = 1,
                 vad_filter: bool = True) -> None:
        self.model_dir = model_dir
        self.fallback_model_size = fallback_model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = int(beam_size)
        self.vad_filter = bool(vad_filter)
        self._model: Optional[Any] = None
        self._engine_tag = ""
        self._available = False

    # ── 模型懒加载 ────────────────────────────────────────────────
    def _resolve_local_dir(self) -> Optional[Path]:
        """把配置相对路径锚定为本地目录；含 model.bin 才视为有效快照。"""
        try:
            from common.L5_0_core.path_canon import path_canon
            from common.L1_0_definitions.constants import path_constants
            norm = path_canon.canonicalize(self.model_dir)
            local = path_constants.resolve(norm)
            if local.is_dir() and (local / "model.bin").is_file():
                return local
        except Exception as e:  # noqa: BLE001 — L8 路径解析失败走兜底
            logger.warning("ASR 本地目录解析失败: %s", e)
        return None

    def _ensure_model(self) -> bool:
        """首次调用加载模型；已加载直接返回 True。失败返回 False（不抛）。"""
        if self._model is not None:
            return True
        try:
            # 强制离线：禁止转写期间访问 HuggingFace Hub（国际网默认不通）
            os.environ["HF_HUB_OFFLINE"] = "1"
            from faster_whisper import WhisperModel

            local = self._resolve_local_dir()
            if local is not None:
                self._model = WhisperModel(
                    str(local), device=self.device,
                    compute_type=self.compute_type)
                self._engine_tag = (
                    f"faster_whisper:{local.name}:{self.compute_type}")
                logger.info("ASR 本地快照加载: %s", local)
            else:
                # 兜底：按档位名（离线缺权重时此路径会失败，由调用方降级）
                self._model = WhisperModel(
                    self.fallback_model_size, device=self.device,
                    compute_type=self.compute_type)
                self._engine_tag = (
                    f"faster_whisper:{self.fallback_model_size}:"
                    f"{self.compute_type}")
            self._available = True
            return True
        except Exception as e:  # noqa: BLE001 — L8 加载失败不崩
            logger.warning("ASR 模型加载失败: %s", str(e)[:160])
            self._model = None
            self._available = False
            return False

    # ── 转写 ─────────────────────────────────────────────────────
    def transcribe(self, audio_path: str) -> Dict[str, Any]:
        """音频文件 → {text, segments, language, duration, asr_engine, error}。

        segments: [{"start": float, "end": float, "text": str}, ...]
        失败/不可用: text="", segments=[], error=原因。
        """
        out: Dict[str, Any] = {
            "text": "", "segments": [], "language": self.language,
            "duration": 0.0, "asr_engine": "", "error": None,
        }
        if not self._ensure_model():
            out["error"] = "ASR 模型不可用"
            return out
        try:
            segments, info = self._model.transcribe(
                str(audio_path), language=self.language,
                beam_size=self.beam_size, vad_filter=self.vad_filter)
            seg_list = []
            for seg in segments:
                text = (seg.text or "").strip()
                if text:
                    seg_list.append({
                        "start": round(float(seg.start), 3),
                        "end": round(float(seg.end), 3),
                        "text": text,
                    })
            out["segments"] = seg_list
            out["text"] = "".join(s["text"] for s in seg_list).strip()
            out["language"] = getattr(info, "language", self.language) or self.language
            out["duration"] = round(
                float(getattr(info, "duration", 0.0) or 0.0), 3)
            out["asr_engine"] = self._engine_tag
        except Exception as e:  # noqa: BLE001 — L8 转写失败降级
            logger.warning("ASR 转写失败: %s", str(e)[:160])
            out["error"] = str(e)[:200]
        return out

    # ── 释放（规则W）─────────────────────────────────────────────
    def release(self) -> None:
        """释放模型句柄并回收内存；整批结束后调用，不留驻权重。"""
        self._model = None
        self._available = False
        self._engine_tag = ""
        gc.collect()

    @property
    def available(self) -> bool:
        return self._available


__all__ = ["SegmentASR"]
