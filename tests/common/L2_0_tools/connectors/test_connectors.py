# -*- coding: utf-8 -*-
"""connectors 通用算子单元测试 — P0-B

覆盖:
  - encode_instances: 编码算子(encode/forward/异常回退)
  - fuse_mean / fuse_weighted: 融合算子(均值/加权)
  - invoke_component / invoke_chain: 调用算子(单次/链式)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 确保 src 在路径中
SRC = Path(__file__).resolve().parents[4] / "src"
sys.path.insert(0, str(SRC))

from common.L2_0_tools.connectors.ops.encode import encode_instances  # noqa: E402
from common.L2_0_tools.connectors.ops.fuse import fuse_mean, fuse_weighted  # noqa: E402
from common.L2_0_tools.connectors.ops.invoke import invoke_component, invoke_chain  # noqa: E402


# ═══════════════════════════════════════════════════════════
#  encode_instances
# ═══════════════════════════════════════════════════════════


class TestEncodeInstances:
    """encode_instances 编码算子"""

    def test_empty_instances_returns_empty(self):
        """空实例字典应返回空结果"""
        result = encode_instances({}, state={}, dim=64)
        assert result["encoded"] == {}
        assert result["encoded_count"] == 0

    def test_instance_with_encode_method(self):
        """有 encode 方法的实例应被调用"""
        class MockEncoder:
            def encode(self, x):
                import numpy as np
                return np.ones(32, dtype=np.float32)

        instances = {"enc1": MockEncoder()}
        state = {"enc1": None}
        result = encode_instances(instances, state, dim=32)
        assert result["encoded_count"] == 1
        assert "enc1" in result["encoded"]
        assert len(result["encoded"]["enc1"]) == 32

    def test_instance_with_forward_method(self):
        """有 forward 方法的实例应被调用"""
        import numpy as np

        class MockForward:
            def forward(self, x):
                return np.full(16, 0.5, dtype=np.float32)

        instances = {"fw1": MockForward()}
        state = {"fw1": np.zeros(16)}
        result = encode_instances(instances, state, dim=16)
        assert result["encoded_count"] == 1
        assert (result["encoded"]["fw1"] == 0.5).all()

    def test_instance_without_encode_or_forward_skipped(self):
        """既无 encode 也无 forward 的实例应被跳过"""
        class NoMethod:
            pass

        instances = {"nm1": NoMethod()}
        result = encode_instances(instances, state={}, dim=64)
        assert result["encoded_count"] == 0

    def test_exception_falls_back_to_noise(self):
        """异常时回退到随机噪声"""
        class CrashEncoder:
            def encode(self, x):
                raise RuntimeError("crash")

        instances = {"crash": CrashEncoder()}
        result = encode_instances(instances, state={}, dim=64, fallback_noise=0.1)
        assert result["encoded_count"] == 1
        # 噪声向量长度应为 dim
        assert len(result["encoded"]["crash"]) == 64

    def test_truncation_to_dim(self):
        """输出应被截断到指定维度"""
        import numpy as np

        class LongEncoder:
            def encode(self, x):
                return np.ones(100, dtype=np.float32)

        instances = {"long": LongEncoder()}
        state = {"long": None}
        result = encode_instances(instances, state, dim=32)
        assert len(result["encoded"]["long"]) == 32

    def test_padding_to_dim(self):
        """短输出应被填充到指定维度"""
        import numpy as np

        class ShortEncoder:
            def encode(self, x):
                return np.ones(8, dtype=np.float32)

        instances = {"short": ShortEncoder()}
        state = {"short": None}
        result = encode_instances(instances, state, dim=32)
        assert len(result["encoded"]["short"]) == 32
        # 前8个应为1,后24个应为0(填充)
        assert (result["encoded"]["short"][:8] == 1.0).all()
        assert (result["encoded"]["short"][8:] == 0.0).all()


# ═══════════════════════════════════════════════════════════
#  fuse_mean / fuse_weighted
# ═══════════════════════════════════════════════════════════


class TestFuseMean:
    """fuse_mean 均值融合算子"""

    def test_empty_vectors_falls_back_to_noise(self):
        """空输入回退到随机噪声"""
        result = fuse_mean([], dim=32)
        assert result["fused"] is not None
        assert result["fused_dim"] == 32

    def test_single_vector(self):
        """单个向量应直接返回(取均值=自身)"""
        import numpy as np
        v = np.full(16, 0.7, dtype=np.float32)
        result = fuse_mean([v], dim=16)
        assert result["fused_dim"] == 16
        assert (result["fused"] == 0.7).all()

    def test_multiple_vectors_averaged(self):
        """多个向量应取均值"""
        import numpy as np
        v1 = np.zeros(8, dtype=np.float32)
        v2 = np.full(8, 1.0, dtype=np.float32)
        result = fuse_mean([v1, v2], dim=8)
        # 均值应为 0.5
        assert (result["fused"] == 0.5).all()

    def test_different_length_vectors_padded(self):
        """不同长度向量应填充到最大长度后取均值"""
        import numpy as np
        v1 = np.ones(4, dtype=np.float32)
        v2 = np.ones(8, dtype=np.float32)
        result = fuse_mean([v1, v2], dim=16)
        # 填充后 v1 = [1,1,1,1,0,0,0,0], v2 = [1,1,1,1,1,1,1,1]
        # 均值 = [1,1,1,1,0.5,0.5,0.5,0.5]
        assert result["fused_dim"] == 8
        assert (result["fused"][:4] == 1.0).all()
        assert (result["fused"][4:] == 0.5).all()

    def test_invalid_vectors_skipped(self):
        """无效字符串向量应被跳过（无法 np.asarray 转换的输入）"""
        import numpy as np
        v1 = np.ones(8, dtype=np.float32)
        # "invalid" 字符串无法转为 float32，会触发 except 分支被跳过
        result = fuse_mean([v1, "invalid", "also-bad"], dim=8)
        assert result["fused_dim"] == 8
        assert (result["fused"] == 1.0).all()


class TestFuseWeighted:
    """fuse_weighted 加权融合算子"""

    def test_empty_vectors_falls_back_to_noise(self):
        result = fuse_weighted({}, dim=32)
        assert result["fused"] is not None
        assert result["fused_dim"] == 32
        assert result["weights_used"] == {}

    def test_equal_weights(self):
        """无权重时等权融合"""
        import numpy as np
        vectors = {"a": np.zeros(4, dtype=np.float32),
                   "b": np.full(4, 2.0, dtype=np.float32)}
        result = fuse_weighted(vectors, dim=4)
        # 等权均值 = 1.0
        assert (result["fused"] == 1.0).all()

    def test_custom_weights(self):
        """自定义权重加权融合"""
        import numpy as np
        vectors = {"a": np.zeros(4, dtype=np.float32),
                   "b": np.full(4, 2.0, dtype=np.float32)}
        weights = {"a": 3.0, "b": 1.0}
        result = fuse_weighted(vectors, weights=weights, dim=4)
        # 加权 = (0*3 + 2*1) / 4 = 0.5
        assert (result["fused"] == 0.5).all()

    def test_weights_normalized(self):
        """权重应被归一化"""
        import numpy as np
        vectors = {"a": np.ones(4, dtype=np.float32)}
        weights = {"a": 5.0}
        result = fuse_weighted(vectors, weights=weights, dim=4)
        # 归一化后权重为 1.0
        assert result["weights_used"]["a"] == 1.0
        assert (result["fused"] == 1.0).all()


# ═══════════════════════════════════════════════════════════
#  invoke_component / invoke_chain
# ═══════════════════════════════════════════════════════════


class TestInvokeComponent:
    """invoke_component 调用算子"""

    def test_component_not_found(self):
        """组件未找到应返回失败"""
        result = invoke_component({}, "nonexistent", "method")
        assert result["ok"] is False
        assert "未找到" in result["error"]
        assert result["result"] is None

    def test_method_not_found(self):
        """方法不存在应返回失败"""
        class NoMethod:
            pass

        result = invoke_component({"nm": NoMethod()}, "nm", "missing_method")
        assert result["ok"] is False
        assert "无方法" in result["error"]

    def test_successful_invocation(self):
        """成功调用应返回结果"""
        class Adder:
            def add(self, a, b):
                return a + b

        result = invoke_component({"adder": Adder()}, "adder", "add", args=[1, 2])
        assert result["ok"] is True
        assert result["result"] == 3
        assert result["error"] is None

    def test_invocation_with_kwargs(self):
        """支持 kwargs"""
        class Greeter:
            def greet(self, name, greeting="Hello"):
                return f"{greeting}, {name}!"

        result = invoke_component(
            {"g": Greeter()}, "g", "greet",
            args=["World"], kwargs={"greeting": "Hi"}
        )
        assert result["ok"] is True
        assert result["result"] == "Hi, World!"

    def test_exception_returns_fallback(self):
        """异常时应返回 fallback_result"""
        class Crasher:
            def boom(self):
                raise ValueError("boom")

        result = invoke_component(
            {"c": Crasher()}, "c", "boom",
            fallback_result="safe"
        )
        assert result["ok"] is False
        assert result["result"] == "safe"
        assert "boom" in result["error"]

    def test_state_key_writes_to_state(self):
        """state_key 应将结果写入 state"""
        class Producer:
            def produce(self):
                return "produced_value"

        state = {}
        result = invoke_component(
            {"p": Producer()}, "p", "produce",
            state_key="output", state=state
        )
        assert result["ok"] is True
        assert state["output"] == "produced_value"


class TestInvokeChain:
    """invoke_chain 链式调用算子"""

    def test_empty_chain(self):
        """空链应返回 0 ok_count"""
        result = invoke_chain({}, [])
        assert result["ok_count"] == 0
        assert result["results"] == []
        assert result["errors"] == []

    def test_successful_chain(self):
        """链式调用成功"""
        class Counter:
            def __init__(self):
                self.count = 0

            def increment(self):
                self.count += 1
                return self.count

        instances = {"counter": Counter()}
        chain = [
            {"name": "counter", "method": "increment"},
            {"name": "counter", "method": "increment"},
            {"name": "counter", "method": "increment"},
        ]
        result = invoke_chain(instances, chain)
        assert result["ok_count"] == 3
        assert len(result["results"]) == 3
        assert result["results"] == [1, 2, 3]
        assert result["errors"] == []

    def test_chain_with_failure(self):
        """链中某步失败应继续执行后续步骤"""
        class Worker:
            def ok_method(self):
                return "ok"

            def fail_method(self):
                raise RuntimeError("fail")

        instances = {"w": Worker()}
        chain = [
            {"name": "w", "method": "ok_method"},
            {"name": "w", "method": "fail_method", "fallback": "fallback_val"},
            {"name": "w", "method": "ok_method"},
        ]
        result = invoke_chain(instances, chain)
        assert result["ok_count"] == 2
        assert len(result["errors"]) == 1
        assert result["results"][1] == "fallback_val"

    def test_chain_with_state_keys(self):
        """链中各步可写入不同 state_key"""
        class Producer:
            def produce_a(self):
                return "A"

            def produce_b(self):
                return "B"

        instances = {"p": Producer()}
        state = {}
        chain = [
            {"name": "p", "method": "produce_a", "state_key": "a"},
            {"name": "p", "method": "produce_b", "state_key": "b"},
        ]
        result = invoke_chain(instances, chain, state=state)
        assert result["ok_count"] == 2
        assert state["a"] == "A"
        assert state["b"] == "B"
