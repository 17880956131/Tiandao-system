# -*- coding: utf-8 -*-
"""
视频→多模态批次装载器（Video → Multimodal Batch Loader）

背景（用户 2026-08-25 全模态信息还原）：
  全脑模型最好的训练数据是视频文件——本身同时含图像/音频/视频/文字。
  此前全脑训练只让语言区真吃到监督（文本→下一 token，loss 61.10→1.81），
  视觉/听觉/生成/想象区收不到真实感知任务（目标退化为拉向 0.5 输出）。
  本模块把视频解复用为**同步**的感知批次：
    视觉帧序列（cv2） + 音频轨道（ffmpeg 解码 16k 单声道） + 语音转写文本（faster-whisper），
  按时间窗对齐，产出与 SensorDataBridge.collect_batch() / RealtimeTrainingData.perception_batch()
  一致的批次字典（vision/audio/touch/text + _source + _simulated + _has_physical + _metadata）。

信息还原（用户定义的全模态目的）：
  真实世界 X(视频) → 感知编码 → 潜空间 → 世界模型 → 解码 → X̂，追求 X̂≈X。
  本装载器只负责"真实 X → 同步多模态批次"，重建/对齐 loss 由训练侧消费。

L8 优雅降级：
  - 视频读取失败（cv2 开不了 cap）→ 返回空批次（None），不 crash。
  - 音频解码失败（ffmpeg 缺失/无音轨）→ audio=None，仍保留视觉/文本。
  - ASR 不可用/失败 → text 用可读占位（含时间戳），保证文本区仍可教。
  - 全部降级后仍标注 _simulated / _source 三态（用户硬约束：不静默混合）。

接入方式：
  loader = VideoMultimodalLoader(video_path, window_sec=1.0)
  for batch in loader.iter_batches():
      # batch 可直接喂 training_engine._compute_whole_brain_loss 所取的
      # RealtimeTrainingData.get_instance().next_batch() 的同构字典
      ...
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.brand import get_logger

logger = get_logger("video_multimodal")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_SAMPLE_RATE = 16000
_IMAGE_NORM_MAX = 255.0  # 视觉帧以原始 uint8 [0,255] 交付（下游 preprocess_image 会 /255）

# 常见 ffmpeg 可执行名（windows/mac/linux）
_FFMPEG_CANDIDATES = (
    "ffmpeg", "avconv",
    os.path.join(_PROJECT_ROOT, "tools", "ffmpeg", "ffmpeg.exe"),
    os.path.join(_PROJECT_ROOT, "tools", "ffmpeg", "bin", "ffmpeg.exe"),
)


def _locate_ffmpeg() -> Optional[str]:
    """定位 ffmpeg 可执行（PATH + 项目内工具目录），找不到 None → 音频降级"""
    for cand in _FFMPEG_CANDIDATES:
        if cand.startswith("ffmpeg") and not os.path.isabs(cand):
            found = shutil.which(cand)
            if found:
                return found
        elif os.path.isfile(cand):
            return cand
    return None


class VideoMultimodalLoader:
    """视频 → 同步多模态训练批次（时间窗对齐）

    每个窗口（window_sec 秒）产出 1 批：
      vision:   该窗口采样代表性帧（BGR uint8 HWC [0,255]）
      audio:    该窗口音频波形（float32 单声道 16k [-1,1]）
      touch:    None（视频无触觉；保留键位与批次约定一致）
      text:     该窗口 ASR 转写文本（窗口级失败 → 整片级文本兜底）
      标注：    _source=physical _simulated=False _has_physical=True
    """

    def __init__(self, video_path: str,
                 sample_rate: int = _DEFAULT_SAMPLE_RATE,
                 window_sec: float = 1.0,
                 vision_size: Tuple[int, int] = (224, 224),
                 frame_stride: Optional[int] = None,
                 use_audio: bool = True,
                 use_asr: bool = True,
                 max_windows: Optional[int] = None,
                 asr_mode: str = "window") -> None:
        """
        Args:
            video_path: 视频文件绝对路径
            sample_rate: 音频解码采样率
            window_sec: 时间窗长度（秒）；窗口 = 帧/音频/文本对齐的粒度
            vision_size: 视觉帧 resize 目标 (H, W)
            frame_stride: 抽帧间隔（None=每帧）；用于降频节省内存
            use_audio: 是否解音频轨道
            use_asr: 是否跑语音转写
            max_windows: 最多吐出的窗口数（None=全程）；冒烟限流用
            asr_mode: "window"=每窗转写 / "full"=整片一次性转写并复用
        """
        self.video_path = video_path
        self.sample_rate = int(sample_rate)
        self.window_sec = max(0.5, float(window_sec))
        self.vision_size = vision_size
        self.frame_stride = frame_stride
        self.use_audio = bool(use_audio)
        self.use_asr = bool(use_asr)
        self.max_windows = max_windows
        self.asr_mode = asr_mode
        self._ffmpeg = _locate_ffmpeg()
        self._meta: Dict[str, Any] = {}
        self._frames: List[np.ndarray] = []        # 原始帧列表（BGR HWC uint8）
        self._fps: float = 0.0
        self._audio: Optional[np.ndarray] = None   # 完整音频波形 float32 mono 16k
        self._full_text: Optional[str] = None      # 整片 ASR（window 失败兜底）
        self._loaded = self._load()

    # ────────────────────────────────────────────────
    # 加载
    # ────────────────────────────────────────────────
    def _load(self) -> bool:
        """读视频元数据 + 抽帧 + 抽音轨 + 整片 ASR。L8：任一步失败不阻塞其余。"""
        if not os.path.isfile(self.video_path):
            logger.warning("视频不存在(降级空装载): %s", self.video_path)
            return False
        probe = self.probe()
        self._meta = probe
        self._fps = float(probe.get("fps") or 0.0)
        if probe.get("has_video", True):
            self._frames = self._read_frames()
        if self.use_audio:
            self._audio = self._read_audio()
        if self.use_asr and probe.get("has_audio", False):
            self._full_text = self._transcribe(self._audio)
        return True

    def probe(self) -> Dict[str, Any]:
        """探测视频属性（帧率/分辨率/时长/音轨）。L8：失败返回计数为 0 的 meta。"""
        caps: Dict[str, Any] = {
            "fps": 0.0, "width": 0, "height": 0,
            "duration_sec": 0.0, "n_frames": 0,
            "has_video": bool(self._frames) or True, "has_audio": self.use_audio,
        }
        try:
            import cv2
            cap = cv2.VideoCapture(self.video_path)
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                dur = n / fps if fps > 0 else 0.0
                caps.update({
                    "fps": fps, "width": w, "height": h,
                    "duration_sec": dur, "n_frames": n, "has_video": n > 0,
                })
                cap.release()
            else:
                caps["has_video"] = False
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("视频探测失败(降级): %s — %s", type(e).__name__, str(e)[:80])
        # 音频存在性由 ffmpeg 探测（cv2 不算音轨）
        if self.use_audio and self._ffmpeg:
            caps["has_audio"] = True
        return caps

    def _read_frames(self) -> List[np.ndarray]:
        """cv2 抽帧 → 帧列表（BGR HWC uint8 [0,255]）。L8：失败 → []"""
        frames: List[np.ndarray] = []
        try:
            import cv2
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                return frames
            idx = 0
            stride = max(1, int(self.frame_stride or 0)) or 1
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % stride == 0:
                    if frame is not None:
                        if frame.ndim == 3 and frame.shape[2] == 4:
                            frame = frame[..., :3]
                        if frame.shape[:2] != self.vision_size:
                            frame = cv2.resize(frame, self.vision_size[::-1])
                        frames.append(np.ascontiguousarray(frame, dtype=np.uint8))
                idx += 1
            cap.release()
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("视频抽帧失败(降级): %s — %s", type(e).__name__, str(e)[:80])
        return frames

    def _read_audio(self) -> Optional[np.ndarray]:
        """ffmpeg 解音轨 → float32 mono 16k [-1,1]。L8：无 ffmpeg/无音轨/异常 → None"""
        if not self._ffmpeg:
            return None
        cmd = [
            self._ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", self.video_path, "-vn",
            "-ac", "1", "-ar", str(self.sample_rate),
            "-f", "f32le", "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=120)
            if proc.returncode != 0 or not proc.stdout:
                return None
            arr = np.frombuffer(proc.stdout, dtype=np.float32)
            if arr.size == 0:
                return None
            peak = float(np.abs(arr).max()) if arr.size else 0.0
            if peak > 1.0:
                arr = arr / peak
            return arr.astype(np.float32)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("音频解码失败(降级 None): %s — %s", type(e).__name__, str(e)[:80])
            return None

    def _transcribe(self, audio: Optional[np.ndarray]) -> Optional[str]:
        """本地 ASR（复用 local_stt_bridge）。L8：不可用/空 → None"""
        if audio is None or audio.size == 0:
            return None
        try:
            # 复用现有 STT 桥（avoid 重造轮子）；批量多帧 → 无门禁 faster 路径
            from common.L4_0_engines.cognitive.local_stt_bridge import faster_transcribe
            return faster_transcribe(audio, self.sample_rate)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("ASR 转写失败(降级 None): %s", str(e)[:80])
            return None

    # ────────────────────────────────────────────────
    # 时间窗对齐
    # ────────────────────────────────────────────────
    def _window_frames(self, t0: float, t1: float) -> List[np.ndarray]:
        """[t0, t1) 秒内的帧索引切片"""
        if self._fps <= 0:
            return []
        i0 = int(round(t0 * self._fps))
        i1 = int(round(t1 * self._fps))
        return self._frames[max(0, i0):max(0, i1)]

    def _window_audio(self, t0: float, t1: float) -> Optional[np.ndarray]:
        """[t0, t1) 秒内的音频波形切片"""
        if self._audio is None or self._audio.size == 0:
            return None
        s0 = int(t0 * self.sample_rate)
        s1 = int(t1 * self.sample_rate)
        return self._audio[max(0, s0):max(0, s1)]

    def _window_text(self, t0: float, t1: float) -> str:
        """窗口级 ASR（asr_mode=window）；失败/全片模式 → 整片文本兜底"""
        if self.asr_mode == "window" and self.use_asr:
            audio = self._window_audio(t0, t1)
            if audio is not None and audio.size > self.sample_rate // 4:
                t = self._transcribe(audio)
                if t:
                    return t
        if self._full_text:
            return self._full_text
        return f"[视频窗 {t0:.1f}s-{t1:.1f}s]"

    @staticmethod
    def _is_placeholder_text(text: Optional[str]) -> bool:
        """检测 ASR 占位文本（[视频窗 ...]，无真实语义→降权，L10 不静默当真实文本喂）"""
        if not text:
            return True
        t = str(text).strip()
        if not t:
            return True
        return t.startswith("[视频窗")

    @staticmethod
    def _window_weights(audio: Optional[np.ndarray], vision: Optional[np.ndarray],
                        text: Optional[str]) -> Dict[str, float]:
        """每模态训练权重（质检降权；全缺失→0.0 供下游剔除）

        视频批质检门禁：
          - vision 缺失 → 视觉通道降权 ×0.3（无可教视觉内容，L8 保留批不静默丢弃）
          - audio 缺失或近静音(peak<0.001 沿 local_stt_bridge 能量门) → 音频通道降权 ×0.3
          - text 为占位/空 [视频窗...] → 文本通道降权 ×0.3（无真实语义）
        touch 视频无触觉恒为 1.0（占位，保持与 SensorDataBridge 约定一致）。
        """
        def _audio_ok(a: Optional[np.ndarray]) -> float:
            if a is None or a.size == 0:
                return 0.3
            try:
                peak = float(np.abs(a).max())
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_audio_ok 执行失败: %s", e)
                return 0.3
            return 1.0 if peak >= 0.001 else 0.3

        return {
            "vision": 1.0 if vision is not None else 0.3,
            "audio": _audio_ok(audio),
            "touch": 1.0,
            "text": 0.3 if VideoMultimodalLoader._is_placeholder_text(text) else 1.0,
        }

    def collect_window(self, idx: int) -> Dict[str, Any]:
        """取第 idx 个窗口 → SensorDataBridge 兼容批次字典"""
        t0 = idx * self.window_sec
        t1 = (idx + 1) * self.window_sec
        frames = self._window_frames(t0, t1)
        vision = None
        if frames:
            # 窗口内代表性帧：取中间帧（保留运动信息，单帧维度稳定）
            mid = frames[len(frames) // 2]
            vision = np.ascontiguousarray(mid)
        audio = self._window_audio(t0, t1)
        text = self._window_text(t0, t1)
        weights = self._window_weights(audio, vision, text)
        quality_low = any(v < 1.0 for v in weights.values())
        return {
            "vision": vision,
            "audio": audio,
            "touch": None,
            "text": text,
            "_source": "physical",
            "_simulated": False,
            "_has_physical": True,
            "_kind": "video",
            "_weights": {k: round(v, 4) for k, v in weights.items()},
            "_quality_low": quality_low,
            "_metadata": {
                "video_path": self.video_path,
                "window_sec": self.window_sec,
                "t0": round(t0, 3),
                "t1": round(t1, 3),
                "fps": self._fps,
                "n_frames_in_window": len(frames),
                "audio_samples": int(audio.size) if audio is not None else 0,
                "is_placeholder_text": self._is_placeholder_text(text),
                "frame_weights": {k: round(v, 4) for k, v in weights.items()},
                "timestamp": time.time(),
            },
        }

    def iter_batches(self) -> Iterator[Dict[str, Any]]:
        """按时间窗产出批次（对齐好的多模态字典）"""
        dur = float(self._meta.get("duration_sec") or 0.0) or (
            len(self._frames) / self._fps if self._fps > 0 else 0.0)
        if dur <= 0 and not self._frames:
            logger.warning("视频无可用时间轴(空迭代): %s", self.video_path)
            return
        total = int(np.ceil(dur / self.window_sec)) if dur > 0 else 1
        if self.max_windows is not None:
            total = min(total, self.max_windows)
        for i in range(total):
            batch = self.collect_window(i)
            if batch.get("vision") is None and batch.get("audio") is None:
                continue
            yield batch

    # ────────────────────────────────────────────────
    # 统计
    # ────────────────────────────────────────────────
    def summary(self) -> Dict[str, Any]:
        meta = dict(self._meta)
        meta.update({
            "video_path": self.video_path,
            "sample_rate": self.sample_rate,
            "window_sec": self.window_sec,
            "n_frames": len(self._frames),
            "has_audio_signal": bool(self._audio is not None and self._audio.size > 0),
            "asr_mode": self.asr_mode,
            "full_text_present": bool(self._full_text),
            "ffmpeg": self._ffmpeg,
        })
        return meta


def build_batch_from_video(video_path: str, **kwargs) -> Iterator[Dict[str, Any]]:
    """便捷函数：视频 → 同步多模态批次迭代器"""
    loader = VideoMultimodalLoader(video_path, **kwargs)
    return loader.iter_batches()


if __name__ == "__main__":
    # CLI 冒烟：python -m common.L4_0_engines.cognitive.video_multimodal_loader <video> [--sec 1]
    import argparse
    import sys

    p = argparse.ArgumentParser(description="视频→多模态批次装载器冒烟")
    p.add_argument("video", help="视频文件路径")
    p.add_argument("--sec", type=float, default=1.0, help="窗口长度(秒)")
    p.add_argument("--max", type=int, default=5, help="最多输出窗口数")
    p.add_argument("--no-asr", action="store_true", help="关闭 ASR")
    args = p.parse_args()
    ld = VideoMultimodalLoader(args.video, window_sec=args.sec,
                               max_windows=args.max, use_asr=not args.no_asr)
    print("加载摘要:", ld.summary())
    for bi, b in enumerate(ld.iter_batches()):
        v = b.get("vision")
        a = b.get("audio")
        print(f"[{bi}] vision={None if v is None else v.shape} "
              f"audio={None if a is None else (a.shape, float(np.abs(a).max() if a.size else 0.0))} "
              f"text={repr(b.get('text'))[:60]} source={b.get('_source')}")
    sys.exit(0)
