# -*- coding: utf-8 -*-
"""
多模态解码器统一工厂 — 配置驱动创建

架构定位: L5 服务层（解码器出厂统一入口）
功能: 通过名字动态创建各模态解码器实例，禁止散落的硬编码 import

使用模式:
    # ❌ 禁止: 硬编码具体解码器
    from common.L4_1_models.sensory.variants.audio_models import AudioDecoder
    dec = AudioDecoder(input_dim=256)

    # ✅ 正确: 工厂驱动
    from common.L5_2_services.multimodal import create_decoder
    dec = create_decoder("audio", input_dim=256)

注册来源:
    1. 显式注册 6 个模态解码器（text/visual/audio/video/image/multimodal）
    2. cognitive_matrix_assembly.yaml 中 tags 含 "decoder_variants" 的组件（可选补充）

设计原则（对齐 VariantFactoryBase）:
    1. 调用方只 import 工厂，不 import 具体解码器
    2. 类对象以字符串路径懒加载，避免循环导入
    3. 新增解码器只需在 _DECODER_REGISTRY 注册一次（零散落 import）
"""
from __future__ import annotations

from typing import Dict, Any, Tuple

from common.L3_0_base.base.variant_factory import VariantFactoryBase

_DECODER_REGISTRY: Dict[str, Tuple[str, str]] = {
    "text": ("common.L5_2_services.multimodal.decoder", "TextDecoder"),
    "visual": ("common.L5_2_services.multimodal.decoder", "VisualDecoder"),
    "video": ("common.L5_2_services.multimodal.decoder", "VideoDecoder"),
    "multimodal": ("common.L5_2_services.multimodal.decoder", "MultiModalDecoder"),
    "audio": ("common.L4_1_models.sensory.variants.audio_models", "AudioDecoder"),
    "image": ("common.L4_1_models.multimodal.image_decoder", "ImageDecoder"),
}


class DecoderFactory(VariantFactoryBase):
    """解码器统一工厂

    显式注册各模态解码器，避免依赖 variants/ 子包自动扫描
    （multimodal 包下无 variants/ 子包）。
    """

    def _discover_variants(self) -> None:
        for name, (class_path, class_name) in _DECODER_REGISTRY.items():
            self.register(name=name, class_path=class_path, class_name=class_name)
        self.load_from_assembly("decoder_variants")


_factory = None


def get_decoder_factory() -> DecoderFactory:
    global _factory
    if _factory is None:
        _factory = DecoderFactory()
    return _factory


def create_decoder(variant_name: str, **kwargs) -> Any:
    """按名字创建解码器实例（覆盖 default_config）"""
    return get_decoder_factory().create(variant_name, **kwargs)


def get_decoder_class(variant_name: str):
    """获取解码器类（不实例化）"""
    return get_decoder_factory().get_class(variant_name)


def list_decoder_variants() -> Dict[str, Dict[str, Any]]:
    """列出所有已注册的解码器变体"""
    return get_decoder_factory().list_variants()


__all__ = [
    "DecoderFactory",
    "get_decoder_factory",
    "create_decoder",
    "get_decoder_class",
    "list_decoder_variants",
]
