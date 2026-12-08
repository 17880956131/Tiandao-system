# -*- coding: utf-8 -*-
"""
Connector 基类

所有连接算子的抽象骨架。
算子只做纯变换，不持有状态，不绑定具体组件。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseConnector(ABC):
    """连接算子基类：connect(src_out, **args) -> dst_in"""

    name: str = ""

    @abstractmethod
    def connect(self, src_out: Any, **args) -> Any:
        """执行连接变换

        Args:
            src_out: 源组件输出
            **args: 变换参数（维度、权重、阈值等）

        Returns:
            变换后的输入，可直接喂给目标组件
        """
        ...


class PassthroughConnector(BaseConnector):
    """直通算子：不做任何变换"""

    name = "passthrough"

    def connect(self, src_out: Any, **args) -> Any:
        return src_out
