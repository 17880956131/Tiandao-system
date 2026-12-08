# -*- coding: utf-8 -*-
"""#71 Phase2 Batch1 — Sana / Pixel / KAN 三后端经委托壳接入 characterization。

约束（双轨、原源码零改动）：
  - 仅经 DelegatingExternalBackend 包装登记；既有直连消费方保持工作；
  - 状态 round-trip 实测：包装前后对同一实例的内存态/状态向量做键名与数值相等断言；
  - 不碰 IWorldModel，不碰 HallucinationKanJudge / ImaginationKanAudit 单例评判。

测试内不使用绝对路径（规则T）；torch 后端在不可用时跳过对应断言。
"""
import copy
import importlib

import numpy as np
import pytest

from common.L3_0_base.base.external_backend import (
    DelegatingExternalBackend,
    build_external_backend,
    registered_kinds,
)


# kind -> (类点分路径, 构造 settings)
_SLOTS = {
    "sana_patterns_engine": (
        "common.L4_0_engines.research.sana.engine_core.SanaPatternsEngine",
        {"dim": 32},
    ),
    "pixel_world_model": (
        "common.L4_0_engines.cognitive.world_model_pixel_backend.PixelWorldModelBackend",
        {"state_dim": 4, "latent_dim": 32},
    ),
    "kan_world_model": (
        "common.L4_0_engines.cognitive.world_model_kan.KanWorldModelBackend",
        {"state_dim": 4, "n_grid": 5, "seed": 1},
    ),
}


def _load(dotted: str):
    module_name, _, class_name = dotted.rpartition(".")
    return getattr(importlib.import_module(module_name), class_name)


# ──────────────────────────────────────────────────────────────────────────
# 槽位登记 + 工厂装配 + 委托类型
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", list(_SLOTS.keys()))
def test_batch1_kind_registered(kind):
    assert kind in registered_kinds()


@pytest.mark.parametrize("kind", list(_SLOTS.keys()))
def test_factory_wraps_delegating_backend(kind):
    dotted, settings = _SLOTS[kind]
    target_cls = _load(dotted)
    backend = build_external_backend({"kind": kind, "settings": dict(settings)})
    try:
        assert isinstance(backend, DelegatingExternalBackend)
        assert backend.BACKEND_KIND == kind
        assert isinstance(backend.target, target_cls)
        assert backend.get_capabilities().get("domain")
        status = backend.get_status()
        assert status["backend_kind"] == kind
        assert "available" in status and "capabilities" in status
    finally:
        backend.shutdown()


# ──────────────────────────────────────────────────────────────────────────
# Sana：状态（组件 stats）round-trip
# ──────────────────────────────────────────────────────────────────────────

def test_sana_stats_round_trip_identity():
    target_cls = _load(_SLOTS["sana_patterns_engine"][0])
    engine = target_cls(dim=32)
    before = copy.deepcopy(engine.stats)

    wrapper = DelegatingExternalBackend(target=engine, kind="sana_patterns_engine")
    try:
        assert wrapper.target is engine
        after = wrapper.invoke("stats")
        # 键名一致
        assert list(after.keys()) == list(before.keys())
        # 数值一致（同一实例，包装不复制/不改写状态）
        assert after == before
        step = wrapper.invoke("simulate_diffusion_step", {"dim": 32, "seq_len": 64})
        for key in ("complexity_ratio", "attention_out_shape", "flow_steps",
                    "ff_out_shape", "enhanced_simple", "enhanced_medium"):
            assert key in step
    finally:
        wrapper.shutdown()


# ──────────────────────────────────────────────────────────────────────────
# KAN：内存样条控制点（coef）round-trip + 预测向量一致
# ──────────────────────────────────────────────────────────────────────────

def _kan_fit_data():
    rng = np.random.default_rng(0)
    states = rng.random((6, 4))
    actions = ["tap", "move", "wait", "look", "type", "drag"]
    next_states = rng.random((6, 4))
    return states, actions, next_states


def test_kan_weights_and_predict_round_trip():
    target_cls = _load(_SLOTS["kan_world_model"][0])
    backend = build_external_backend({
        "kind": "kan_world_model",
        "settings": {"state_dim": 4, "n_grid": 5, "seed": 1},
    })
    try:
        target = backend.target
        states, actions, next_states = _kan_fit_data()
        report = backend.invoke("fit", {
            "states": states, "actions": actions, "next_states": next_states,
            "iters": 30,
        })
        assert report["n_samples"] == 6
        pred_before = np.asarray(target.predict_next(states[0], "tap"))
        # 包装前内存控制点快照
        coef_before = [layer.coef.copy() for layer in target.layers]

        wrapper = DelegatingExternalBackend(target=target, kind="kan_world_model")
        try:
            assert wrapper.target is target
            # 键名：每层样条控制点形状 / 网格一致
            coef_after = [layer.coef for layer in wrapper.target.layers]
            assert [c.shape for c in coef_after] == [c.shape for c in coef_before]
            # 数值：包装前后控制点逐项相等（无复制、无重初始化）
            for a, b in zip(coef_after, coef_before):
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
            pred_after = np.asarray(wrapper.invoke("predict_next", {
                "state": states[0], "action": "tap"}))
            np.testing.assert_allclose(pred_after, pred_before, rtol=1e-12, atol=1e-12)

            explain = wrapper.invoke("explain")
            assert explain["state_dim"] == 4
            assert len(explain["per_output_dim"]) == 4
            for curve in explain["per_output_dim"]:
                assert set(curve.keys()) == {"grid", "curves", "in_dim", "n_grid"}
        finally:
            wrapper.shutdown()
    finally:
        backend.shutdown()


def test_kan_deterministic_seed_two_instances_match():
    """同种子两实例初始化控制点一致（确定性证据，非包装行为）。"""
    target_cls = _load(_SLOTS["kan_world_model"][0])
    first = target_cls(state_dim=4, n_grid=5, seed=1)
    second = target_cls(state_dim=4, n_grid=5, seed=1)
    for l1, l2 in zip(first.layers, second.layers):
        np.testing.assert_allclose(l1.coef, l2.coef, rtol=1e-12, atol=1e-12)


# ──────────────────────────────────────────────────────────────────────────
# Pixel：投影层权重状态 round-trip（组件缺失/不可用时降级跳过权重断言）
# ──────────────────────────────────────────────────────────────────────────

def test_pixel_projection_state_round_trip():
    torch = pytest.importorskip("torch")
    target_cls = _load(_SLOTS["pixel_world_model"][0])
    backend = build_external_backend({
        "kind": "pixel_world_model",
        "settings": {"state_dim": 4, "latent_dim": 32},
    })
    try:
        target = backend.target
        if not getattr(target, "ok", False):
            pytest.skip("Pixel 世界模型组件未就绪（torch/依赖缺失），跳过权重断言")

        def _weights(t):
            return {
                "state_to_latent": t._state_to_latent.weight.detach().cpu().numpy().copy(),
                "latent_to_state": t._latent_to_state.weight.detach().cpu().numpy().copy(),
            }

        before = _weights(target)
        pred = target.predict_next(np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32))

        wrapper = DelegatingExternalBackend(target=target, kind="pixel_world_model")
        try:
            assert wrapper.target is target
            after = _weights(wrapper.target)
            # 键名一致
            assert set(after.keys()) == set(before.keys())
            # 数值：包装前后投影权重逐项相等
            for key in before:
                np.testing.assert_allclose(after[key], before[key], rtol=1e-12, atol=1e-12)
            # 预测向量形状保持 4 维（不可用时原实现返回 None，此处仅在 ok 下校验）
            if pred is not None:
                assert np.asarray(pred).shape == (4,)
        finally:
            wrapper.shutdown()
    finally:
        backend.shutdown()
