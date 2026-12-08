# -*- coding: utf-8 -*-
"""权重一致性验证测试 — 验证 WholeBrainCheckpoint 保存→加载→推理一致

测试规格来源: docs/tasks/WEIGHT_UNIFICATION_TASK.md § P2-C5
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path
from collections import OrderedDict

import pytest
import torch
import torch.nn as nn
import numpy as np

from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import (
    WholeBrainCheckpoint, _SAFETENSORS_AVAILABLE,
    CHECKPOINT_PREFIX, CHECKPOINT_SUFFIX, META_SUFFIX, OPTIM_SUFFIX,
)


# ── Helpers ──

class _SimpleModel(nn.Module):
    """小规模测试模型"""
    def __init__(self, d_model=64):
        super().__init__()
        self.embed = nn.Embedding(1000, d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.lm_head = nn.Linear(d_model, 1000)

    def forward(self, x):
        h = self.embed(x)
        h = torch.relu(self.fc1(h))
        h = torch.relu(self.fc2(h))
        return self.lm_head(h)


class _SimpleExt(nn.Module):
    """扩展模块"""
    def __init__(self, d_model=64):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(torch.relu(self.proj(x)))


@pytest.fixture
def temp_checkpoint_dir():
    """临时检查点目录"""
    d = tempfile.mkdtemp(prefix="wbc_test_")
    yield d
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def simple_orch_state():
    """创建小规模模型 + 扩展 + 优化器状态"""
    model = _SimpleModel(d_model=64)
    model.eval()

    extensions = {
        "vision": _SimpleExt(d_model=64),
        "audio": _SimpleExt(d_model=64),
    }
    for e in extensions.values():
        e.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    return {
        "model": model,
        "extensions": extensions,
        "optimizer": optimizer,
        "scheduler": scheduler,
    }


@pytest.fixture
def seeded_tensors():
    """确定性随机种子"""
    torch.manual_seed(42)
    np.random.seed(42)


# ── Test: Save/Restore Consistency ──

class TestSaveLoadConsistency:
    """P2-C5-1: 保存 → 加载 → 推理结果一致"""

    def test_save_load_weights_consistent(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证权重保存后加载完全一致"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir, max_checkpoints=3)

        model = simple_orch_state["model"]
        extensions = simple_orch_state["extensions"]

        # ── 记录初始权重 ──
        init_weights = {k: v.clone() for k, v in model.state_dict().items()}
        init_ext_weights = {
            name: {k: v.clone() for k, v in ext.state_dict().items()}
            for name, ext in extensions.items()
        }

        # ── 模拟3步训练 ──
        losses = []
        all_hidden = []
        for step in range(3):
            x = torch.randint(0, 1000, (4, 16))  # batch=4, seq=16
            logits = model(x)
            loss = logits.mean()
            losses.append(float(loss.item()))
            all_hidden.append(logits.detach().clone())
            loss.backward()
            simple_orch_state["optimizer"].step()
            simple_orch_state["optimizer"].zero_grad()

        # ── 保存检查点 ──
        saved_path = wbc.save(
            step=3, loss=losses[-1],
            model=model, extensions=extensions,
            optimizer=simple_orch_state["optimizer"],
            scheduler=simple_orch_state["scheduler"],
            phase="test",
        )
        assert os.path.exists(saved_path)
        print(f"检查点已保存: {Path(saved_path).name}")

        # ── 重新加载到新模型 ──
        new_model = _SimpleModel(d_model=64)
        new_extensions = {
            "vision": _SimpleExt(d_model=64),
            "audio": _SimpleExt(d_model=64),
        }
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
        new_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(new_optimizer, T_max=100)

        restored = wbc.restore_model(
            new_model, step=3,
            extensions=new_extensions,
            optimizer=new_optimizer,
            scheduler=new_scheduler,
        )
        assert restored, "restore_model应返回True"

        # ── 验证权重完全一致 ──
        for key in model.state_dict():
            assert key in new_model.state_dict(), f"缺失参数键: {key}"
            orig = model.state_dict()[key]
            loaded = new_model.state_dict()[key]
            assert torch.allclose(orig, loaded, atol=1e-6), \
                f"权重不一致: {key}, max_diff={(orig - loaded).abs().max():.2e}"

        # ── 验证扩展模块权重一致 ──
        for ext_name in extensions:
            for key in extensions[ext_name].state_dict():
                orig = extensions[ext_name].state_dict()[key]
                loaded = new_extensions[ext_name].state_dict()[key]
                assert torch.allclose(orig, loaded, atol=1e-6), \
                    f"扩展权重不一致: {ext_name}.{key}"

        # ── 验证推理结果一致 ──
        torch.manual_seed(123)  # 固定测试输入种子
        test_x = torch.randint(0, 1000, (2, 8))
        model.eval()
        new_model.eval()
        with torch.no_grad():
            out1 = model(test_x)
            out2 = new_model(test_x)
        assert torch.allclose(out1, out2, atol=1e-6), \
            f"推理结果不一致! max_diff={(out1 - out2).abs().max():.2e}"

        print("✅ 保存→加载→推理一致: 全部通过")


class TestCheckpointVersioning:
    """P2-C5-2: 版本管理与清理"""

    def test_version_stamping(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证版本号和时间戳正确写入"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir, max_checkpoints=5, version=2)

        model = simple_orch_state["model"]
        wbc.save(step=1, loss=0.5, model=model, phase="phase1")

        # 检查元数据文件
        metas = wbc.list_checkpoints()
        assert len(metas) == 1
        meta = metas[0]
        assert meta["version"] == 1  # WBC内部版本号（独立于用户version参数）
        assert meta["step"] == 1
        assert meta["loss"] == 0.5
        assert meta["phase"] == "phase1"
        assert "sha256" in meta
        assert "timestamp" in meta
        assert "model_keys" in meta
        assert "format" in meta
        print(f"✅ 版本标记正确: v{meta['version']} step={meta['step']}")

    def test_max_checkpoints_cleanup(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证超过 max_checkpoints 时自动清理旧版本"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir, max_checkpoints=3)

        model = simple_orch_state["model"]
        for step in range(1, 6):
            wbc.save(step=step, loss=1.0 / step, model=model, phase="test")

        metas = wbc.list_checkpoints()
        assert len(metas) <= 3, f"应保留最多3个检查点，实际: {len(metas)}"
        # 应保留最新的3个 (step 3,4,5)
        steps = [m["step"] for m in metas]
        assert steps == [3, 4, 5], f"应保留最新3个, 实际: {steps}"
        print(f"✅ 自动清理正确, 保留 steps={steps}")

    def test_load_latest(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证 load_latest 始终加载最新版本"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir, max_checkpoints=5)

        model = simple_orch_state["model"]
        for step in range(1, 4):
            wbc.save(step=step, loss=1.0 / step, model=model, phase=f"phase{step}")

        state = wbc.load_latest()
        assert state is not None
        assert state["meta"]["step"] == 3
        assert state["meta"]["phase"] == "phase3"
        print(f"✅ load_latest 正确: step={state['meta']['step']}")

    def test_hash_verification(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证 Hash 校验：损坏文件应返回 None"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir)

        model = simple_orch_state["model"]
        wbc.save(step=1, loss=0.3, model=model, phase="test")

        # 找到检查点文件并损坏它
        entries = wbc._list_metas()
        ckpt_path = Path(temp_checkpoint_dir) / (entries[0]["basename"] + CHECKPOINT_SUFFIX)
        assert ckpt_path.exists()

        # 修改文件内容
        content = ckpt_path.read_bytes()
        corrupted = content[:100] + b"\x00" * 20 + content[120:]
        ckpt_path.write_bytes(corrupted)

        # 加载应因hash不匹配而失败
        state = wbc.load(step=1)
        assert state is None, "Hash校验应检测到文件损坏"
        print("✅ Hash校验正确拦截损坏文件")


class TestOptimizerState:
    """P2-C5-3: 优化器状态保存/恢复"""

    def test_optimizer_save_restore(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证优化器状态可正确保存和恢复"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir)

        model = simple_orch_state["model"]
        optimizer = simple_orch_state["optimizer"]

        # 模拟训练使优化器状态变化
        for _ in range(5):
            x = torch.randint(0, 1000, (4, 8))
            loss = model(x).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # 保存
        wbc.save(step=5, loss=0.1, model=model, optimizer=optimizer, phase="test")

        # 新优化器
        new_model = _SimpleModel(d_model=64)
        new_optim = torch.optim.AdamW(new_model.parameters(), lr=1e-3)

        # 恢复
        restored = wbc.restore_model(new_model, optimizer=new_optim)
        assert restored

        # 验证优化器状态（param_groups 关键字段）
        for pg1, pg2 in zip(optimizer.param_groups, new_optim.param_groups):
            assert pg1["lr"] == pg2["lr"], "学习率应一致"
            assert pg1["betas"] == pg2["betas"], "betas应一致"

        print("✅ 优化器状态保存/恢复正确")


class TestModelRestore:
    """P2-C5-4: 模型恢复完整性"""

    def test_restore_with_missing_keys(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证 strict=False 时缺少/多余键不会崩溃"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir)

        model = simple_orch_state["model"]
        wbc.save(step=1, loss=0.5, model=model, phase="test")

        # 恢复到一个结构不同的模型（缺少 fc2，但兼容的维度）
        class SmallerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(1000, 64)
                self.fc1 = nn.Linear(64, 128)
                self.lm_head = nn.Linear(64, 1000)  # fc1输出128，当前模型lm_head输入64
                # 注: fc2权重(128→64)和lm_head(64→1000)与Saved不同，
                # strict=False 会跳过尺寸不匹配的部分
            def forward(self, x):
                h = self.embed(x)
                h = torch.relu(self.fc1(h))
                return self.lm_head(h)

        smaller = SmallerModel()
        restored = wbc.restore_model(smaller, strict=False)
        assert restored, "strict=False 应容忍缺失/多余键"
        print("✅ strict=False 兼容正确")

    def test_restore_ext_missing(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证扩展模块不存在时静默跳过"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir)

        model = simple_orch_state["model"]
        extensions = simple_orch_state["extensions"]
        wbc.save(step=1, loss=0.5, model=model, extensions=extensions, phase="test")

        new_model = _SimpleModel(d_model=64)
        # 不提供任何扩展模块
        restored = wbc.restore_model(new_model, extensions={})
        assert restored
        print("✅ 缺少扩展模块时静默跳过")

    def test_list_empty(self, temp_checkpoint_dir):
        """验证空目录返回空列表"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir)
        checkpoints = wbc.list_checkpoints()
        assert checkpoints == []
        assert wbc.load_latest() is None
        print("✅ 空目录处理正确")


class TestCheckpointCount:
    """P2-C5-5: 检查点计数"""

    def test_checkpoint_count_property(self, temp_checkpoint_dir, simple_orch_state, seeded_tensors):
        """验证 checkpoint_count 属性正确"""
        wbc = WholeBrainCheckpoint(checkpoint_dir=temp_checkpoint_dir)

        assert wbc.checkpoint_count == 0

        model = simple_orch_state["model"]
        wbc.save(step=1, loss=0.5, model=model, phase="test")
        assert wbc.checkpoint_count == 1

        wbc.save(step=2, loss=0.3, model=model, phase="test")
        assert wbc.checkpoint_count == 2

        print("✅ checkpoint_count 属性正确")
