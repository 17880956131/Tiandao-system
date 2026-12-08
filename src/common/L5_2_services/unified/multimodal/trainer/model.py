"""统一多模态训练器 - 模型加载相关

包含模型加载函数:
  - load_vision_encoder_fn
  - load_audio_encoder_fn
"""
import logging
from common.L1_0_definitions.brand import get_logger

_logger = get_logger("unified_multimodal_trainer")


def load_vision_encoder_fn(trainer):
    """加载视觉编码器到 trainer 实例"""
    try:
        from common.L4_1_models.sensory.vision_encoder import VisionEncoder
        ve = VisionEncoder(model_type='lightweight', device=trainer.device)
        ve.initialize()
        trainer._vision_encoder = ve
        _logger.info("[Unified] VisionEncoder 加载完成")
    except Exception as e:
        _logger.warning("[Unified] VisionEncoder 失败: %s", e)


def load_audio_encoder_fn(trainer):
    """加载语音编码器和decoder到 trainer 实例"""
    try:
        from common.L4_1_models.sensory import get_sensor_class
        AudioEncoder = get_sensor_class("audio_encoder")
        AudioDecoder = get_sensor_class("audio_decoder")
        trainer._audio_encoder = AudioEncoder(80, 512, 256).to(trainer.device)
        trainer._audio_decoder = AudioDecoder(256, 512, 80).to(trainer.device)
        _logger.info("[Unified] AudioEncoder+Decoder 加载完成")
    except Exception as e:
        _logger.warning("[Unified] AudioEncoder 失败: %s", e)


__all__ = [
    "load_vision_encoder_fn",
    "load_audio_encoder_fn",
]
