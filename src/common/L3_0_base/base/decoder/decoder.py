# -*- coding: utf-8 -*-
"""解码器基类 — 统一文本/视觉/音频/视频/图像/多模态等解码器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 10+ 解码器实现的共同接口
  - 与 BaseEncoder 协同形成编解码对

v2.7.0 增强（统一所有模态解码器）：
  - decoder_type / output_modality 白名单校验（对齐 BaseEncoder）
  - decode/forward 支持 *args/**kwargs（对齐真实解码器调用签名）
  - 输出归一化 normalize_decoder_output → (output, loss) 规范对
  - 指标合并 get_metrics()（BaseModule 统计 ∪ 解码器指标），不再遮蔽基类
  - DecoderContractMixin：让 nn.Module 优先的解码器复用同一契约

契约:
    BaseEncoder: 输入 → 特征（有损压缩）
    BaseDecoder: 特征 → 输出（重建/生成），返回 (output, loss)

注册位置（三处，规则 J）:
    1. common.L3_0_base.__init__._SYMBOL_MAP / __all__
    2. common.L3_0_base.base.__init__
    3. configs/systems/architecture/foundation_baseclasses.yaml
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from common.L3_0_base.base.module.module import BaseModule


# 合法解码器类型白名单 — 与 BaseEncoder._VALID_MODALITIES 对齐，禁止命名逃逸
_VALID_DECODER_TYPES = (
    "generic",
    "text",
    "visual",
    "audio",
    "video",
    "image",
    "multimodal",
    "action",
    "concept",
    "semantic",
    "spike",
)


def normalize_decoder_output(result: Any) -> Tuple[Any, Optional[Any]]:
    """把任意解码器返回值归一化为 (output, loss) 规范对。

    规则 J 统一契约:
        - 返回 (output, loss) 二元组 → 原样透传
        - 返回 dict（多模态聚合，含 total_loss/loss）→ (dict, loss)
        - 其它（裸张量/文本/None 等）→ (result, None)
    """
    if isinstance(result, tuple):
        if len(result) == 2:
            return result[0], result[1]
        if len(result) == 1:
            return result[0], None
    if isinstance(result, dict):
        loss = result.get("total_loss", result.get("loss"))
        return result, loss
    return result, None


class DecoderContractMixin:
    """解码器统一契约混入 — 供 nn.Module 优先的解码器复用

    不改变原有 `forward` 语义：只在宿主上补齐统一契约所需的最小接口
    （decoder_type/output_modality、decode()、get_metrics()、输出归一化），
    对既有 nn.Module 解码器是零行为改动的加装。

    用法:
        class TextDecoder(nn.Module, DecoderContractMixin):
            def __init__(self, ...):
                nn.Module.__init__(self)
                self._init_decoder_contract("text", "text")

    说明:
        - decode() 默认委托 forward()，并以 (output, loss) 规范对返回
        - 宿主若同时继承 BaseModule（如 ImageDecoder），指标会自动合并
    """

    decoder_type: str = "generic"
    output_modality: Optional[str] = None

    def _init_decoder_contract(
        self,
        decoder_type: str = "generic",
        output_modality: Optional[str] = None,
    ) -> "DecoderContractMixin":
        """初始化统一解码器契约字段（子类 __init__ 中调用一次）"""
        if not decoder_type or not isinstance(decoder_type, str):
            raise ValueError(
                f"decoder_type 必须为非空字符串, 当前: {decoder_type}"
            )
        if decoder_type not in _VALID_DECODER_TYPES:
            raise ValueError(
                f"未知解码器类型: {decoder_type}, 合法值: {_VALID_DECODER_TYPES}"
            )
        self.decoder_type = decoder_type
        self.output_modality = output_modality or decoder_type
        self._decoder_metrics: Dict[str, Any] = {}
        self._last_output: Any = None
        self._last_loss: Any = None
        return self

    def get_decoder_type(self) -> str:
        """返回解码器类型标识"""
        return getattr(self, "decoder_type", "generic")

    def get_output_modality(self) -> str:
        """返回输出模态标识"""
        return getattr(self, "output_modality", None) or self.get_decoder_type()

    def get_last_output(self) -> Any:
        """返回最近一次解码的输出"""
        return getattr(self, "_last_output", None)

    def get_last_loss(self) -> Any:
        """返回最近一次解码的损失"""
        return getattr(self, "_last_loss", None)

    def normalize_output(self, result: Any) -> Tuple[Any, Optional[Any]]:
        """归一化解码输出为 (output, loss) 规范对"""
        return normalize_decoder_output(result)

    def decode(self, *args, **kwargs) -> Tuple[Any, Optional[Any]]:
        """统一解码入口 — 默认委托宿主 forward() 并归一化输出"""
        result = self.forward(*args, **kwargs)  # type: ignore[misc]
        output, loss = normalize_decoder_output(result)
        self._last_output = output
        self._last_loss = loss
        return output, loss

    def get_metrics(self) -> Dict[str, Any]:
        """合并 BaseModule 统计（若宿主是 BaseModule）与解码器指标"""
        base: Dict[str, Any] = {}
        if isinstance(self, BaseModule):
            try:
                base = dict(BaseModule.get_metrics(self))
            except Exception:
                base = {}
        base["decoder_type"] = self.get_decoder_type()
        base["output_modality"] = self.get_output_modality()
        base.update(getattr(self, "_decoder_metrics", None) or {})
        return base


class BaseDecoder(BaseModule):
    """解码器基类

    所有具体解码器（文本生成/视觉重建/音频合成/视频生成/多模态解码等）
    应继承此类，并实现抽象方法 `decode`。不同方向的差异通过 `decoder_type`
    与 `output_modality` 配置区分，禁止为每种解码类型创建独立基类（规则 J）。

    与 BaseEncoder 的协同:
        - BaseEncoder: 输入→特征（有损压缩）
        - BaseDecoder: 特征→输出（重建/生成）

    用法:
        class TextDecoder(BaseDecoder):
            def __init__(self):
                super().__init__(decoder_type="text", output_modality="text")

            def decode(self, features, target=None):
                # 具体解码逻辑
                return logits, loss
    """

    def __init__(
        self,
        decoder_type: str = "generic",
        output_modality: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        # 复用混入的契约初始化（不改变 MRO，仅借用其实现做校验与字段装配）
        DecoderContractMixin._init_decoder_contract(
            self, decoder_type=decoder_type, output_modality=output_modality
        )

    def decode(self, *args, **kwargs) -> Any:
        """解码入口 — 子类必须实现

        Args:
            *args / **kwargs: 编码特征（张量/隐状态/概念向量等）与目标监督

        Returns:
            解码输出；推荐返回 (output, loss) 规范对，
            以便 forward/统一工厂按同一契约处理。

        Note:
            子类应在 decode 内部把指标写入 self._decoder_metrics,
            以便 get_metrics() 能返回正确结果。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 decode()"
        )

    def get_decoder_type(self) -> str:
        """返回解码器类型标识"""
        return self.decoder_type

    def get_output_modality(self) -> str:
        """返回输出模态标识"""
        return self.output_modality or self.decoder_type

    def get_last_output(self) -> Any:
        """返回最近一次解码的输出"""
        return self._last_output

    def get_last_loss(self) -> Any:
        """返回最近一次解码的损失"""
        return self._last_loss

    def normalize_output(self, result: Any) -> Tuple[Any, Optional[Any]]:
        """归一化解码输出为 (output, loss) 规范对"""
        return normalize_decoder_output(result)

    def get_metrics(self) -> Dict[str, Any]:
        """返回模块统计 ∪ 解码器指标（不再遮蔽 BaseModule.get_metrics）"""
        base = dict(super().get_metrics())
        base["decoder_type"] = self.get_decoder_type()
        base["output_modality"] = self.get_output_modality()
        base.update(self._decoder_metrics or {})
        return base

    def forward(self, *args, **kwargs) -> Any:
        """forward 调用 decode, 兼容 nn.Module 风格调用

        返回统一契约结果：有 loss 时返回 (output, loss)，否则返回 output。
        最近一次结果缓存于 get_last_output()/get_last_loss()。
        """
        result = self.decode(*args, **kwargs)
        output, loss = normalize_decoder_output(result)
        self._last_output = output
        self._last_loss = loss
        return output if loss is None else (output, loss)


__all__ = ["BaseDecoder", "DecoderContractMixin", "normalize_decoder_output"]
