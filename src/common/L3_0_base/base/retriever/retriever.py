# -*- coding: utf-8 -*-
"""检索器基类 — 统一知识检索/向量检索/混合检索等检索器接口

v2.6.0 新增（规则 J：基类共享与概念合并）：
  - 统一检索器实现的共同接口
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L3_0_base.base.module.module import BaseModule


class BaseRetriever(BaseModule):
    """检索器基类

    所有具体检索器（知识检索/向量检索/混合检索/语义检索等）应继承此类，
    并实现抽象方法 `retrieve`。不同方向的差异通过 `retriever_type` 配置区分，
    禁止为每种检索类型创建独立基类（规则 J）。

    用法:
        class VectorRetriever(BaseRetriever):
            def __init__(self):
                super().__init__(retriever_type="vector")

            def retrieve(self, query, top_k=10):
                # 具体检索逻辑
                return results
    """

    def __init__(
        self,
        retriever_type: str = "generic",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, config=config)
        if not retriever_type or not isinstance(retriever_type, str):
            raise ValueError(
                f"retriever_type 必须为非空字符串, 当前: {retriever_type}"
            )
        self.retriever_type = retriever_type
        # 检索指标
        self._metrics: Dict[str, Any] = {}

    def retrieve(self, query: Any, top_k: int = 10) -> List[Dict[str, Any]]:
        """检索入口 — 子类必须实现

        Args:
            query: 查询（可以是文本/向量/结构化查询）
            top_k: 返回结果数量

        Returns:
            检索结果列表，每项包含 `content`, `score`, `metadata` 等字段
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现 retrieve()"
        )

    def get_retriever_type(self) -> str:
        """返回检索器类型标识"""
        return self.retriever_type

    def get_metrics(self) -> Dict[str, Any]:
        """返回最近一次检索的指标快照"""
        return dict(self._metrics)

    def forward(self, query: Any, top_k: int = 10) -> List[Dict[str, Any]]:
        """forward 调用 retrieve, 兼容 nn.Module 风格调用"""
        return self.retrieve(query, top_k)


__all__ = ["BaseRetriever"]