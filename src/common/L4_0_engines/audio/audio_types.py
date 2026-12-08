# -*- coding: utf-8 -*-
"""
统一音频语音引擎 - 类型定义

包含音频引擎的状态枚举、配置类、事件类等类型定义。
从 unified_audio_engine.py 中分离，遵循单文件不超过1000行的规则。

[2026-09-03 创建] P167 统一音频语音引擎专项
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np


class AudioState(Enum):
    """音频引擎状态"""
    IDLE = "idle"              # 空闲，等待用户说话
    LISTENING = "listening"    # 正在录音（听别人说话）
    PROCESSING = "processing"  # 正在STT识别和模型推理
    SPEAKING = "speaking"      # 正在播放TTS语音（同时录音听自己的声音）
    SELF_CHECK = "self_check"  # 自我检查（STT识别自己说的话，与原始文本对比）
    ERROR = "error"            # 错误状态


@dataclass
class AudioEngineConfig:
    """音频引擎配置"""
    # 录音配置
    sample_rate: int = 16000
    channels: int = 1
    dtype: str = "float32"
    block_size: int = 1024  # 每次读取的帧数

    # VAD配置
    vad_energy_threshold: float = 0.01  # 语音活动能量阈值
    vad_silence_duration: float = 1.0    # 静音超时（秒），超过则认为语音结束
    vad_min_speech_duration: float = 0.3  # 最短语音时长（秒），过短则忽略
    vad_max_speech_duration: float = 30.0  # 最长语音时长（秒），超过强制结束

    # STT配置
    stt_backend: str = "faster_whisper"  # STT后端：faster_whisper / whisper / none
    stt_model_size: str = "base"          # STT模型大小（small/medium/large 需下载）
    stt_language: str = "zh"               # STT语言
    # [P426] ASR 主路增强（配置化，避免硬编码）
    stt_beam_size: int = 5                 # beam search 宽度（越大越准越慢）
    stt_vad_filter: bool = False           # faster-whisper VAD 过滤静音段（提升短句/噪音场景准确率）
    stt_condition_on_previous_text: bool = False  # 是否以上文为条件（流式多轮建议 False，防错误累积）

    # [P439 O3/O4] STT 文本字音规范化（pinyin.py 场景消歧/带调标注；默认关，零侵入主文本）
    stt_pinyin_normalize: bool = False  # 是否对 STT 文本做字音规范化（旁路事件，不改主文本）
    stt_scene: str = "chat"             # 场景名：chat/office/study，供多音字/缩写消歧

    # TTS配置
    tts_backend: str = "edge_tts"  # TTS后端：edge_tts / pyttsx3 / none
    tts_voice: str = "zh-CN-XiaoxiaoNeural"  # TTS语音
    tts_rate: str = "+0%"           # TTS语速
    tts_volume: str = "+0%"         # TTS音量

    # 缓存配置
    tts_cache_dir: str = ""  # TTS缓存目录，为空则不缓存

    # 自我检查配置（说的时候听自己的声音，纠错闭环）
    self_check_enabled: bool = True  # 是否启用自我检查
    self_check_similarity_threshold: float = 0.6  # 相似度阈值
    self_check_max_retries: int = 1  # 说错后的最大重试次数
    self_check_listen_delay: float = 0.1  # 播放开始后延迟多久开始录音（秒）

    # STT GPU加速配置
    stt_device: str = "auto"  # STT设备: auto/cpu/cuda
    stt_compute_type: str = "auto"  # STT计算类型
    stt_cpu_threads: int = 4  # STT CPU线程数

    # 流式TTS播放配置
    tts_streaming_enabled: bool = True  # 是否启用流式TTS播放
    tts_streaming_chunk_size: int = 50  # 流式播放时每段文本的字符数
    tts_streaming_overlap: int = 5  # 分段时的重叠字符数

    # 调试配置
    debug: bool = False
    save_recordings: bool = False  # 是否保存录音文件（调试用）
    recordings_dir: str = ""       # 录音保存目录


@dataclass
class AudioEvent:
    """音频事件"""
    event_type: str  # 事件类型
    state: Optional[AudioState] = None
    text: Optional[str] = None
    audio_data: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
