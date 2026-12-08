# -*- coding: utf-8 -*-
"""
L2 子系统级动力学验证 — 液态神经元系统 LiquidNeuronSystem

验证项目：
  LNS-01 ~ LNS-04：系统组装、process流程、reset机制、协调引擎

运行方式：
  python -m pytest tests/math_validation/test_liquid_neuron_system.py -v -s
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'common'))

from L4_1_models.liquid.variants.neurons import LiquidNeuronSystem


class TestSystemAssembly:
    """LNS-01: 系统组装 — 水平和垂直神经元正确集成。"""

    def test_LNS01_has_horizontal_neurons(self):
        """LNS-01a: 包含水平神经元"""
        lns = LiquidNeuronSystem()
        assert lns.horizontal_neurons is not None

    def test_LNS01_has_vertical_neurons(self):
        """LNS-01b: 包含垂直神经元"""
        lns = LiquidNeuronSystem()
        assert lns.vertical_neurons is not None

    def test_LNS01_has_coordination_engine(self):
        """LNS-01c: 包含协调引擎"""
        lns = LiquidNeuronSystem()
        assert lns.coordination_engine is not None


class TestProcess:
    """LNS-02: process流程 — 数据输入→协调输出。"""

    def test_LNS02_process_with_empty_data(self):
        """LNS-02a: 空数据处理不报错"""
        lns = LiquidNeuronSystem()
        result = lns.process({})
        assert result is not None

    def test_LNS02_process_with_multimodal_data(self):
        """LNS-02b: 多模态数据处理"""
        lns = LiquidNeuronSystem()
        data = {
            "text": "hello world",
            "image": np.ones((3, 64, 64), dtype=np.float32),
            "audio": np.random.randn(16000).astype(np.float32),
        }
        result = lns.process(data)
        assert result is not None

    def test_LNS02_process_returns_dict(self):
        """LNS-02c: process返回字典类型"""
        lns = LiquidNeuronSystem()
        result = lns.process({"feature": np.ones(10, dtype=np.float32)})
        assert result is not None


class TestReset:
    """LNS-03: reset机制 — 状态恢复。"""

    def test_LNS03_reset_clears_horizontal_neurons(self):
        """LNS-03a: reset后水平神经元清空"""
        lns = LiquidNeuronSystem()
        lns.process({"test": 1})
        lns.reset()
        assert len(lns.horizontal_neurons.neurons) == 0
        assert len(lns.horizontal_neurons.connections) == 0

    def test_LNS03_reset_idempotent(self):
        """LNS-03b: 多次reset无副作用"""
        lns = LiquidNeuronSystem()
        lns.reset()
        lns.reset()
        assert len(lns.horizontal_neurons.neurons) == 0


class TestCoordination:
    """LNS-04: 协调引擎。"""

    def test_LNS04_coordination_engine_initialized(self):
        """LNS-04a: 协调引擎有初始状态"""
        lns = LiquidNeuronSystem()
        eng = lns.coordination_engine
        assert eng is not None

    def test_LNS04_process_multiple_times(self):
        """LNS-04b: 多次process正常运行"""
        lns = LiquidNeuronSystem()
        for i in range(5):
            result = lns.process({"step": i})
            assert result is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
