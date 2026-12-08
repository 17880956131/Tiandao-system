# -*- coding: utf-8 -*-
"""感知层 — 视觉编码、摄像头捕获、多模态感知、开放词汇检测、音频模型

v2.0: 新增配置驱动变体工厂，消除硬编码 import
"""

# ── 变体工厂 (v2.0 配置驱动) ──
from .factory import (
    get_sensory_factory,
    create_sensor,
    get_sensor_class,
    list_sensory_variants,
)

__all__ = [
    # 变体工厂
    'get_sensory_factory',
    'create_sensor',
    'get_sensor_class',
    'list_sensory_variants',
    # 组件
    "VisionEncoder",
    "CameraCapture", "create_camera_capture",
    "SensoryData", "MicrophoneSensor", "TouchpadSensor", "SpeakerOutput", "MultimodalSensorHub",
    "OVDDetectionResult", "OVDDetector",
    "AudioEncoder", "AudioDecoder", "VoiceEmbeddingManager", "TextConditioner",
    "AudioLMModel", "StreamingAudioGenerator",
    "create_audio_lm_model", "create_streaming_generator",
]

_module_map = {
    "VisionEncoder": "vision_encoder",
    "CameraCapture": "variants.camera_capture",
    "create_camera_capture": "variants.camera_capture",
    "SensoryData": "variants.multimodal_sensors",
    "MicrophoneSensor": "variants.multimodal_sensors",
    "TouchpadSensor": "variants.multimodal_sensors",
    "SpeakerOutput": "variants.multimodal_sensors",
    "MultimodalSensorHub": "variants.multimodal_sensors",
    "OVDDetectionResult": "variants.ovd_detector",
    "OVDDetector": "variants.ovd_detector",
    "AudioEncoder": "variants.audio_models",
    "AudioDecoder": "variants.audio_models",
    "VoiceEmbeddingManager": "variants.audio_models",
    "TextConditioner": "variants.audio_models",
    "AudioLMModel": "variants.audio_models",
    "StreamingAudioGenerator": "variants.audio_models",
    "create_audio_lm_model": "variants.audio_models",
    "create_streaming_generator": "variants.audio_models",
}


def __getattr__(name):
    import importlib
    if name in _module_map:
        mod = importlib.import_module(f".{_module_map[name]}", __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
