# -*- coding: utf-8 -*-
"""
延迟绑定 Mixin - 统一外部依赖注入接口

为需要延迟绑定外部依赖的模块提供统一的批量绑定能力。
子类在 __init__ 中声明 _bindings 字典定义可绑定的依赖，
然后通过 bind() 方法批量绑定，或通过 get_binding() 获取。

用法:
    class MyModule(BaseModule, BindMixin):
        def __init__(self):
            super().__init__()
            self._bindings = {"flow": None, "safety": None}

    obj = MyModule()
    obj.bind(flow=my_flow, safety=my_safety)
    assert obj.get_binding("flow") is my_flow
"""

from typing import Any, Dict, Optional


class BindMixin:
    """延迟绑定 Mixin - 统一外部依赖注入接口"""

    def bind(self, **kwargs) -> None:
        """批量绑定外部依赖

        子类可在 __init__ 中声明 _bindings 字典来定义可绑定的依赖:
            self._bindings = {"flow": None, "safety": None}

        用法:
            obj.bind(flow=my_flow, safety=my_safety)
        """
        if not hasattr(self, '_bindings'):
            return
        for key, value in kwargs.items():
            if key in self._bindings:
                self._bindings[key] = value

    def get_binding(self, key: str) -> Optional[Any]:
        """获取已绑定的依赖"""
        if not hasattr(self, '_bindings'):
            return None
        return self._bindings.get(key)
