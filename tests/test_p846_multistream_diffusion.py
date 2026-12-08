# -*- coding: utf-8 -*-
"""[P846] P818 B 线多语义流扩散引擎隔离测试。

固化：
  1. 向后兼容（kill switch 默认关）：source_streams=None → 单源路径，无多流投影键。
  2. 多流装配：per-(stream,region) 独立投影+门控，族隔离 allowed_regions 约束。
  3. diffuse_multi_stream 前向可跑、损失回传可训、EMA 门控更新。
  4. 门控不垄断：monopoly_share 不趋近 1.0（双路均衡）。
  5. 跨族污染隔离：只喂 deepseek 时 qwen 族脑区投影权重零改动。
  6. EMAGateTracker 复用 era_moe_gate P511 语义（方向反转，低分流 underperforming）。
"""
import torch
import torch.nn as nn

from common.L4_0_engines.training.parameter_diffusion_engine import (
    ParameterDiffusionEngine, EMAGateTracker,
)

TD = {
    "cognitive_matrix": 128,
    "multimodal_alignment": 256,
    "world_model": 128,
    "visual_cortex": 128,
    "auditory_cortex": 128,
}
STREAMS = {
    "deepseek": {"dim": 1536, "family": "deepseek", "weight": 0.1,
                 "allowed_regions": ["cognitive_matrix", "multimodal_alignment", "world_model"]},
    "qwen": {"dim": 896, "family": "qwen", "weight": 0.1,
             "allowed_regions": ["visual_cortex", "auditory_cortex"]},
}


class _DummyRegion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(dim))

    def inject_semantic(self, x):
        pass


def _regions():
    return {r: _DummyRegion(d) for r, d in TD.items()}


def test_kill_switch_default_single_source():
    """默认 source_streams=None → 单源路径，multi_projections 空，diffuse_multi_stream 返回 {}。"""
    eng = ParameterDiffusionEngine(source_dim=1024, target_dims=TD,
                                   diffusion_interval=1)
    assert eng.multi_projections == {}
    assert eng.multi_gates == {}
    assert eng.ema_tracker is None
    # diffuse_multi_stream 在未装配时返回空（不报错，不影响单源路径）
    out = eng.diffuse_multi_stream({"deepseek": torch.randn(2, 4, 1536)},
                                   _regions(), step=0)
    assert out == {}


def test_multistream_assembly_family_isolation():
    eng = ParameterDiffusionEngine(source_dim=1536, target_dims=TD,
                                   diffusion_interval=1, source_streams=STREAMS)
    # deepseek 只应在 cognitive/multimodal/world 建投影；qwen 只在 visual/auditory
    assert ("deepseek", "cognitive_matrix") in eng.multi_projections
    assert ("qwen", "visual_cortex") in eng.multi_projections
    # 跨族键不存在（族隔离构造）
    assert ("deepseek", "visual_cortex") not in eng.multi_projections
    assert ("qwen", "cognitive_matrix") not in eng.multi_projections
    # 每流独立投影维度正确
    assert eng.multi_projections[("deepseek", "cognitive_matrix")].in_features == 1536
    assert eng.multi_projections[("qwen", "visual_cortex")].in_features == 896


def test_multistream_forward_and_backward():
    eng = ParameterDiffusionEngine(source_dim=1536, target_dims=TD,
                                   diffusion_interval=1, source_streams=STREAMS)
    opt = torch.optim.Adam(eng.get_trainable_params(), lr=0.01)
    fixed = {"deepseek": torch.randn(2, 8, 1536), "qwen": torch.randn(2, 8, 896)}
    last = None
    for step in range(20):
        opt.zero_grad()
        dl = eng.diffuse_multi_stream(fixed, _regions(), step=step)
        assert dl, "每步应产出多流损失"
        loss = sum(dl.values())
        loss.backward()
        opt.step()
        last = loss.item()
    assert last is not None and last == last  # 非 NaN


def test_gate_no_monopoly():
    eng = ParameterDiffusionEngine(source_dim=1536, target_dims=TD,
                                   diffusion_interval=1, source_streams=STREAMS)
    opt = torch.optim.Adam(eng.get_trainable_params(), lr=0.01)
    fixed = {"deepseek": torch.randn(2, 8, 1536), "qwen": torch.randn(2, 8, 896)}
    for step in range(30):
        opt.zero_grad()
        dl = eng.diffuse_multi_stream(fixed, _regions(), step=step)
        sum(dl.values()).backward()
        opt.step()
    ms = eng.last_multi_diagnostics.get("monopoly_share", 1.0)
    # 双路均衡：dominant 份额应 < 0.9（无单流垄断）
    assert ms < 0.9, f"门控垄断 share={ms}"


def test_cross_family_isolation_zero():
    eng = ParameterDiffusionEngine(source_dim=1536, target_dims=TD,
                                   diffusion_interval=1, source_streams=STREAMS)
    qkey = ("qwen", "visual_cortex")
    before = eng.multi_projections[qkey].weight.detach().clone()
    opt = torch.optim.Adam(eng.get_trainable_params(), lr=0.01)
    for step in range(10):
        opt.zero_grad()
        dl = eng.diffuse_multi_stream(
            {"deepseek": torch.randn(2, 8, 1536)}, _regions(), step=step)
        # 只应触及 deepseek 的 3 个族区，不触及 qwen 族区
        assert all(k.startswith("deepseek::") for k in dl)
        sum(dl.values()).backward()
        opt.step()
    delta = (eng.multi_projections[qkey].weight.detach() - before).norm().item()
    assert delta == 0.0, f"跨族泄漏 delta={delta}"


def test_ema_tracker_underperforming():
    """复用 era_moe_gate P511 语义：低分流（门控弱）被标记 underperforming，高分流保留。"""
    tr = EMAGateTracker(["good", "bad"], ema_alpha=0.3,
                        underperform_factor=1.15, min_samples=20)
    # 先喂够 min_samples=20 步：good=0.5，bad=0.1（bad 落后 dominant 15%+）
    for _ in range(25):
        tr.update({"good": 0.5, "bad": 0.1})
    ev = tr.evaluate()
    assert ev["good"]["dominant"] is True
    assert ev["bad"]["underperforming"] is True
    assert ev["good"]["underperforming"] is False


def test_get_trainable_params_includes_multistream():
    eng = ParameterDiffusionEngine(source_dim=1536, target_dims=TD,
                                   diffusion_interval=1, source_streams=STREAMS)
    params = eng.get_trainable_params()
    # 应含单源投影 + 单源门控 + 多流投影 + 多流门控
    assert len(params) > 0
    assert eng.get_multi_stream_param_count() > 0
