# -*- coding: utf-8 -*-
"""GPT 模型配置 — 从 checkpoint 反序列化时使用

由 engines.modeling.models.neural.gpt 在 load(path) 时调用
GPTConfig.from_dict(checkpoint["config"]) 恢复配置。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class GPTConfig:
    """GPT 模型配置"""

    vocab_size: int = 50257
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    max_length: int = 1024
    dropout: float = 0.1

    def to_dict(self) -> dict:
        """转为可序列化字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        """从字典恢复配置。忽略未知字段，缺失字段使用默认值。"""
        if not isinstance(data, dict):
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


__all__ = ["GPTConfig"]
