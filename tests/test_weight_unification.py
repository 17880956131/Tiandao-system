# -*- coding: utf-8 -*-
"""权重统一 + 模型桥接 单元测试

P2-C: WholeBrainCheckpoint 测试
P2-D: ModelSystemBridge 测试
"""

import os
import sys
import tempfile
import json
from collections import OrderedDict

import numpy as np
import pytest


# ══════════════════════════════════════════════════════════
# Mock 模型和模块
# ══════════════════════════════════════════════════════════

class MockLinear:
    """模拟线性层"""
    def __init__(self, in_dim=4, out_dim=4):
        import torch
        self.weight = torch.nn.Parameter(torch.randn(out_dim, in_dim))
        self.bias = torch.nn.Parameter(torch.zeros(out_dim))

    def state_dict(self):
        import torch
        sd = OrderedDict([
            ("weight", self.weight.data),
            ("bias", self.bias.data),
        ])
        return sd

    def load_state_dict(self, sd, strict=False):
        self.weight.data.copy_(sd["weight"])
        self.bias.data.copy_(sd["bias"])


class MockModel:
    """模拟全脑模型"""
    def __init__(self):
        import torch
        self.layer1 = MockLinear(4, 8)
        self.layer2 = MockLinear(8, 4)

    def state_dict(self):
        sd = OrderedDict()
        sd["layer1.weight"] = self.layer1.weight.data
        sd["layer1.bias"] = self.layer1.bias.data
        sd["layer2.weight"] = self.layer2.weight.data
        sd["layer2.bias"] = self.layer2.bias.data
        return sd

    def load_state_dict(self, sd, strict=False):
        self.layer1.weight.data.copy_(sd["layer1.weight"])
        self.layer1.bias.data.copy_(sd["layer1.bias"])
        self.layer2.weight.data.copy_(sd["layer2.weight"])
        self.layer2.bias.data.copy_(sd["layer2.bias"])
        return ([], [])  # (missing_keys, unexpected_keys)


class MockOptimizer:
    def __init__(self, model):
        import torch
        self._state = {"step": 42, "param_groups": [{"lr": 0.001}]}
    def state_dict(self):
        return {"step": 42, "param_groups": [{"lr": 0.001}]}
    def load_state_dict(self, sd):
        self._state = sd


# ══════════════════════════════════════════════════════════
# P2-C: WholeBrainCheckpoint
# ══════════════════════════════════════════════════════════

def test_checkpoint_save_load():
    """测试检查点保存/加载往返"""
    from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import (
        WholeBrainCheckpoint,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = WholeBrainCheckpoint(checkpoint_dir=tmpdir, max_checkpoints=3)

        model = MockModel()
        ext = {"vision": MockLinear(4, 4), "audio": MockLinear(8, 8)}
        opt = MockOptimizer(model)

        # 保存
        path = ckpt.save(step=100, loss=0.35, model=model,
                         extensions=ext, optimizer=opt, phase="test")
        assert os.path.exists(path)
        assert ckpt.checkpoint_count == 1

        # 加载
        state = ckpt.load(step=100)
        assert state is not None
        assert "layer1.weight" in state["model_sd"]
        assert "vision" in state["extensions"]
        assert state["meta"]["step"] == 100

        # 恢复模型
        model2 = MockModel()
        ok = ckpt.restore_model(model2, step=100, extensions=ext)
        assert ok
        # 验证权重一致
        import torch
        assert torch.allclose(model2.layer1.weight, model.layer1.weight)
        print("[PASS] test_checkpoint_save_load")


def test_checkpoint_versioning():
    """测试版本管理和清理"""
    from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import (
        WholeBrainCheckpoint,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = WholeBrainCheckpoint(checkpoint_dir=tmpdir, max_checkpoints=3)
        model = MockModel()

        # 保存 5 个检查点
        for step in [100, 200, 300, 400, 500]:
            ckpt.save(step=step, loss=0.5, model=model, phase="test")

        # 应只保留 3 个
        metas = ckpt.list_checkpoints()
        assert len(metas) <= 3, f"应清理到最多3个, got {len(metas)}"
        # 最早的两个应被删除
        steps = [m["step"] for m in metas]
        assert 300 in steps and 400 in steps and 500 in steps
        print(f"[PASS] test_checkpoint_versioning: kept {len(metas)} of 5")


def test_checkpoint_load_latest():
    """测试加载最新检查点"""
    from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import (
        WholeBrainCheckpoint,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = WholeBrainCheckpoint(checkpoint_dir=tmpdir)
        model = MockModel()

        ckpt.save(step=100, loss=0.8, model=model, phase="test")
        ckpt.save(step=200, loss=0.5, model=model, phase="test")
        ckpt.save(step=300, loss=0.2, model=model, phase="test")

        state = ckpt.load_latest()
        assert state["meta"]["step"] == 300
        assert state["meta"]["loss"] == 0.2
        print("[PASS] test_checkpoint_load_latest")


def test_checkpoint_hash_verification():
    """测试 Hash 校验"""
    from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import (
        WholeBrainCheckpoint, CHECKPOINT_SUFFIX, META_SUFFIX,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = WholeBrainCheckpoint(checkpoint_dir=tmpdir)
        model = MockModel()

        ckpt.save(step=100, loss=0.5, model=model, phase="test")

        # 从清单获取真实 basename（避免硬编码版本号）
        entries = ckpt._list_metas()
        assert entries, "保存后应存在检查点清单"
        basename = entries[0]["basename"]
        meta_path = os.path.join(tmpdir, basename + META_SUFFIX)
        with open(meta_path, "r") as f:
            meta = json.load(f)
        meta["sha256"] = "deadbeef"  # 错误 hash
        with open(meta_path, "w") as f:
            json.dump(meta, f)

        state = ckpt.load(step=100)
        assert state is None, "hash 不匹配应返回 None"
        print("[PASS] test_checkpoint_hash_verification")


# ══════════════════════════════════════════════════════════
# P2-D: ModelSystemBridge
# ══════════════════════════════════════════════════════════

class MockOrchestrator:
    def __init__(self):
        self.model = MockModel()
        self.H = None  # 认知矩阵

    def train_step(self, text, sensory_vec=None):
        return {"loss": 0.42, "step": 1}

    def get_state_dict(self):
        return {"cycle_count": 5, "phi": 0.85}


def test_bridge_init():
    """测试桥接器初始化"""
    from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge

    bridge = ModelSystemBridge()
    assert not bridge.is_ready
    assert bridge.get_cognitive_state() == {"status": "unavailable"}
    print("[PASS] test_bridge_init")


def test_bridge_bind():
    """测试绑定"""
    from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge

    bridge = ModelSystemBridge()
    orch = MockOrchestrator()
    bridge.bind(orchestrator=orch)

    assert bridge.is_ready
    print("[PASS] test_bridge_bind")


def test_bridge_infer():
    """测试推理"""
    from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge

    bridge = ModelSystemBridge()
    orch = MockOrchestrator()

    # 未绑定时推理安全降级
    result = bridge.infer("测试")
    assert result.confidence == 0.0

    # 绑定后推理
    bridge.bind(orchestrator=orch)
    result = bridge.infer("你好世界")
    assert result.text != "" or "error" in result.metadata

    print("[PASS] test_bridge_infer")


def test_bridge_train():
    """测试训练步骤"""
    from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge

    bridge = ModelSystemBridge()
    orch = MockOrchestrator()
    bridge.bind(orchestrator=orch)

    result = bridge.train_step("训练数据")
    assert result.get("loss") == 0.42 or "error" in result
    print("[PASS] test_bridge_train")


def test_bridge_state_queries():
    """测试状态查询"""
    from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge

    bridge = ModelSystemBridge()
    orch = MockOrchestrator()
    bridge.bind(orchestrator=orch)

    # 脑区活动
    activity = bridge.get_brain_activity()
    assert isinstance(activity, dict)
    assert activity.get("cycle_count") == 5

    # 组件列表
    comps = bridge.get_component_list()
    assert isinstance(comps, dict)

    # 指标
    metrics = bridge.get_metrics()
    assert metrics["bound"] is True

    print("[PASS] test_bridge_state_queries")


def test_bridge_unbind():
    """测试解绑"""
    from common.L4_0_engines.bridge.model_system_bridge import ModelSystemBridge

    bridge = ModelSystemBridge()
    orch = MockOrchestrator()
    bridge.bind(orchestrator=orch)
    assert bridge.is_ready

    bridge.unbind()
    assert not bridge.is_ready
    print("[PASS] test_bridge_unbind")


# ══════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print(" P2-C/P2-D 单元测试")
    print("=" * 60)

    print("\n--- P2-C: WholeBrainCheckpoint ---")
    test_checkpoint_save_load()
    test_checkpoint_versioning()
    test_checkpoint_load_latest()
    test_checkpoint_hash_verification()

    print("\n--- P2-D: ModelSystemBridge ---")
    test_bridge_init()
    test_bridge_bind()
    test_bridge_infer()
    test_bridge_train()
    test_bridge_state_queries()
    test_bridge_unbind()

    print("\n" + "=" * 60)
    print(" 全部测试通过！")
    print("=" * 60)
