# -*- coding: utf-8 -*-
"""注意力机制基类 — 统一多头/稀疏/因果/窗口等注意力接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一 30+ 注意力机制实现的共同接口
  - 现有 BaseSparseAttention 可作为本基类的子类之一:
      * BaseSparseAttention 保留掩码生成的静态方法
      * 继承本基类后补充 attend() 实现即可成为完整注意力模块
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseAttention(BaseModule):
    """注意力机制基类

    所有具体注意力机制（多头/稀疏/线性/窗口/因果等）应继承此类，
    并实现抽象方法 `attend`。不同方向的差异通过 __init__ 参数区分，
    禁止为每种注意力创建独立基类（规则 J）。

    用法:
        class MultiHeadAttention(BaseAttention):
            def __init__(self):
                super().__init__(num_heads=8, head_dim=64)

            def attend(self, query, key, value):
                # 具体注意力计算
                self._attention_weights = weights  # 缓存权重
                return output
    """

    def __init__(
        self,
        num_heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.0,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if num_heads <= 0:
            raise ValueError(f"num_heads 必须为正整数, 当前: {num_heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim 必须为正整数, 当前: {head_dim}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout 必须在 [0, 1) 范围内, 当前: {dropout}")
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.dropout = float(dropout)
        # 缓存上一次注意力权重（便于可视化/调试）
        self._attention_weights: Optional["torch.Tensor"] = None

    def attend(self, query: Any, key: Any, value: Any) -> "torch.Tensor":
        """注意力计算 — 子类必须实现

        Args:
            query: 查询张量 [..., q_len, head_dim]
            key:   键张量   [..., k_len, head_dim]
            value: 值张量   [..., v_len, head_dim]

        Returns:
            torch.Tensor: 注意力输出 [..., q_len, head_dim]

        Note:
            子类应在 attend 内部把注意力权重矩阵赋值给 self._attention_weights,
            以便 get_attention_weights() 能返回正确结果。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 attend()"
        )

    def get_attention_weights(self) -> Optional["torch.Tensor"]:
        """返回上一次 attend 计算的注意力权重矩阵

        若尚未调用过 attend, 返回 None。
        """
        return self._attention_weights

    def get_num_heads(self) -> int:
        """返回注意力头数"""
        return self.num_heads

    def forward(
        self, query: Any, key: Any, value: Any
    ) -> "torch.Tensor":
        """forward 调用 attend, 兼容 nn.Module 风格调用"""
        return self.attend(query, key, value)


__all__ = ["BaseAttention"]
