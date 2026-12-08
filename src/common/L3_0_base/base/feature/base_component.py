# -*- coding: utf-8 -*-
"""
BaseComponent - 功能组件基类

所有功能组件的基础抽象，定义输入输出规格、执行步骤和参数接口。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from ..module.module import BaseModule


@dataclass
class IOSpec:
    name: str
    dtype: str = "any"
    required: bool = True
    default: Any = None
    description: str = ""


@dataclass
class ComponentSpec:
    inputs: List[IOSpec] = field(default_factory=list)
    outputs: List[IOSpec] = field(default_factory=list)


class BaseComponent(BaseModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name, config)
        self._input_spec: List[IOSpec] = []
        self._output_spec: List[IOSpec] = []
        self._wired_inputs: Dict[str, BaseComponent] = {}
        self._wired_outputs: Dict[str, List[BaseComponent]] = {}

    @property
    def input_spec(self) -> List[IOSpec]:
        return list(self._input_spec)

    @property
    def output_spec(self) -> List[IOSpec]:
        return list(self._output_spec)

    def _define_input(self, name: str, dtype: str = "any",
                      required: bool = True, default: Any = None,
                      description: str = "") -> None:
        spec = IOSpec(name=name, dtype=dtype, required=required,
                      default=default, description=description)
        self._input_spec.append(spec)

    def _define_output(self, name: str, dtype: str = "any",
                       description: str = "") -> None:
        spec = IOSpec(name=name, dtype=dtype, description=description)
        self._output_spec.append(spec)

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        self._ensure_initialized() if hasattr(self, '_ensure_initialized') else None
        return self._step(inputs)

    def _step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def wire(self, target: BaseComponent,
             source_output: str = "output",
             target_input: str = "input") -> None:
        if source_output not in self._wired_outputs:
            self._wired_outputs[source_output] = []
        self._wired_outputs[source_output].append(target)
        target._wired_inputs[target_input] = self
        self._on_wire(target, source_output, target_input)

    def _on_wire(self, target: BaseComponent,
                 source_output: str, target_input: str) -> None:
        pass

    def get_wired_inputs(self) -> Dict[str, BaseComponent]:
        return dict(self._wired_inputs)

    def get_wired_outputs(self) -> Dict[str, List[BaseComponent]]:
        return {k: list(v) for k, v in self._wired_outputs.items()}

    def get_trainable_params(self) -> Dict[str, Any]:
        return {}

    def set_trainable_params(self, params: Dict[str, Any]) -> None:
        pass
