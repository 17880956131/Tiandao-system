# -*- coding: utf-8 -*-
"""媒体语料子模块（第二层 系统↔模型服务层）

包含:
  - asr_provider.py — SegmentASR（服务层直连 faster-whisper，保留分段时间戳，懒加载/释放）
  - collector.py    — MediaCollector（local_file / ytdlp 可替换采集档位，离线优先）
  - pipeline.py     — MediaCorpusPipeline（采集→转写→清洗/去重→三件套落盘，懒加载单例）

本层为离线数据管线服务：不继承训练组件基类、不持优化器、不进统一计算图；
配置经 config_router 读取，数据路径经 path_canon/path_constants 锚定。
"""
from .asr_provider import SegmentASR
from .collector import MediaCollector
from .pipeline import (
    MediaCorpusPipeline,
    get_media_pipeline,
    register_media_service,
)

__all__ = [
    "SegmentASR",
    "MediaCollector",
    "MediaCorpusPipeline",
    "get_media_pipeline",
    "register_media_service",
]
