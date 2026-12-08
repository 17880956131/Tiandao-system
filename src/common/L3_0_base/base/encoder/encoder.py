# -*- coding: utf-8 -*-
"""编码器基类 — 统一视觉/音频/文本/脉冲/语义/多模态编码器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 40+ 编码器实现的共同接口
  - 子类方向用配置区分: visual/audio/text/spike/semantic/multimodal
  - 与现有 BaseVisionEncoder / UnifiedModalEncoder / OmniModalEncoder 协同:
      * 本基类提供"模块级"抽象（输入维度/输出维度/模态标识）
      * 现有编码器可作为本基类的子类，复用维度校验与 forward 桥接
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule

# 合法模态白名单（用于校验 input modality）
_VALID_MODALITIES = (
    "generic",
    "visual",
    "audio",
    "text",
    "spike",
    "semantic",
    "multimodal",
)


class BaseEncoderL329(BaseModule):
    """编码器基类

    所有具体编码器（视觉/音频/文本/脉冲/语义/多模态）应继承此类，
    并实现抽象方法 `encode`。不同方向的差异通过 `modality` 配置区分，
    禁止为每种模态创建独立基类（规则 J）。

    用法:
        class VisualEncoder(BaseEncoder):
            def __init__(self, input_dim, output_dim):
                super().__init__(input_dim, output_dim, modality="visual")

            def encode(self, data):
                # 具体编码逻辑
                return features
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        modality: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须为正整数, 当前: {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim 必须为正整数, 当前: {output_dim}")
        if modality not in _VALID_MODALITIES:
            raise ValueError(
                f"未知模态: {modality}, 合法值: {_VALID_MODALITIES}"
            )
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.modality = modality
        # 缓存上一次编码结果（便于调试/可视化）
        self._last_encoding: Optional["torch.Tensor"] = None

    def encode(self, data: Any) -> "torch.Tensor":
        """编码入口 — 子类必须实现

        Args:
            data: 原始输入（图像张量/音频波形/文本 token 序列等）

        Returns:
            torch.Tensor: 编码后的特征张量, 最后一维 = output_dim
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 encode()"
        )

    def get_encoding_dim(self) -> int:
        """返回编码输出维度"""
        return self.output_dim

    def get_input_modality(self) -> str:
        """返回输入模态标识"""
        return self.modality

    def forward(self, data: Any) -> "torch.Tensor":
        """forward 调用 encode, 兼容 nn.Module 风格调用"""
        result = self.encode(data)
        self._last_encoding = result
        return result


from common.L3_0_base.base.encoder.vision.encoder.base import BaseVisionEncoder  # noqa: E402

VisualEncoder = BaseVisionEncoder
BaseEncoder = BaseEncoderL329  # P1 fix: alias for backward compatibility

__all__ = ["BaseEncoder", "VisualEncoder"]
