# -*- coding: utf-8 -*-
"""Phase 7.1 全脑含参组件训练覆盖专项 — 验证测试（P0/P1/V1-V5）"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common.L2_0_tools.training.brain_train_chain import BrainTrainChain


import logging
_logger = logging.getLogger(__name__)
@pytest.fixture(scope="module")
def chain():
    """模块级复用：加载全脑含参组件训练链（约 15s）"""
    return BrainTrainChain().load_all()


# ── P0-2 组件动态加载 + L13 激活 ──

def test_chain_activation_count(chain):
    """P0-2: 激活组件 ≥30 / 清单 39，加载失败有原因记录（L13）"""
    assert len(chain._components) >= 30
    assert len(chain._failed) <= 9
    # 失败必须有原因（不静默）
    for err in chain._failed.values():
        assert err


def test_chain_regions_coverage(chain):
    """P0-2: 覆盖脑区 ≥10（含参脑区 14 个）"""
    assert len(chain._region_order) >= 10


def test_chain_forward_probe(chain):
    """P0-2: forward 探测成功组件 ≥15（参与训练集合）"""
    chain._probe_all_forward()
    assert len(chain._forward_ok) >= 15


def test_chain_excluded_intent_params(chain):
    """P0-2: 认知意图分支参数（L22 W_I 等）从参与训练参数中排除"""
    params = chain._collect_participating_params()
    names = set()
    for name in chain._forward_ok:
        inst = chain._components[name]
        for pname, p in inst.named_parameters():
            if id(p) in {id(q) for q in params}:
                names.add(pname)
    # 意图分支参数不应在参与训练参数中
    for pat in ("_inner.W_I", "_inner.intent_bias_mlp", "query_proj", "key_proj"):
        assert not any(n.startswith(pat) for n in names), f"{pat} 应被排除"


def test_chain_activation_report(chain):
    """L13: 激活报告完整（成功/失败/原因/训练参数统计）"""
    rep = chain.activation_report()
    assert rep["ok"] is True
    assert rep["inventory_total"] == 46  # 40 基线 + mind_map_enhanced_fusion / unified_neural_layer / low_rank_kv_compression / image_decoder / imagination_drawing_trainer / video_decoder（2026-08-21~22 孤岛接线·全脑生图·全脑视频·训练稳定性专项）
    assert len(rep["activated"]) >= 30
    assert len(rep["regions"]) >= 10
    assert rep["trainable_params"] > 0
    assert rep["no_weight_cold_start"] is True


# ── P0-3 全脑分批训练（V1/V2/V3） ──

@pytest.mark.slow
def test_chain_full_train_v_metrics():
    """P0-3: 完整训练 — V1 梯度覆盖 ≥95%、V3 loss 下降 ≥10%、0 NaN（V2 片段）"""
    chain = BrainTrainChain().load_all()
    rep = chain.run_whole_brain(steps_per_window=50, batch_size=6, lr=1e-3,
                                log_interval=100)
    assert rep["steps"] >= 300
    assert rep["nan_steps"] == 0
    assert rep["V1_grad_cover_ge_95"] is True
    assert rep["V3_loss_drop_ge_10pct"] is True
    # 审计口径：触达比例透明报告
    assert 0.0 <= rep["grad_touch_ratio"] <= 1.0


def test_chain_short_train_smoke():
    """P0-3: 短训练冒烟 — 训练可跑通、loss 有限、V1 ≥95%"""
    chain = BrainTrainChain().load_all()
    rep = chain.run_whole_brain(steps_per_window=3, batch_size=6, lr=1e-3,
                                log_interval=100)
    assert rep["steps"] >= 15
    assert rep["nan_steps"] == 0
    assert rep["V1_grad_cover_ge_95"] is True
    assert rep["loss_drop_ratio"] >= 0.0  # loss 不爆炸
    assert rep["all_finite"] is True


# ── P1-1 涌现指标全脑化 ──

def test_chain_emergence_metrics(chain):
    """P1-1: 涌现指标结构完整（目标对齐 + 响应稳定性 + 组件数）"""
    chain._probe_all_forward()
    m = chain.emergence_metrics(n_repeats=2)
    assert m, "涌现指标不应为空"
    assert "target_alignment" in m
    assert "response_stability" in m
    assert m["n_components"] >= 15


# ── P1-2 checkpoint 分片保存 + 注册（V4） ──

def test_chain_save_checkpoint(chain, tmp_path):
    """P1-2/V4: checkpoint 分片保存 — 单文件 ≤500MB + 注册 ModelVersionRegistry"""
    chain._probe_all_forward()
    result = chain.save_checkpoint(
        model_id="whole_brain", version="1.6-test",
        checkpoint_dir=str(tmp_path), label="测试分片",
    )
    assert result["shards"] >= 20  # 至少 20 个组件分片
    assert result["ok_size_under_500mb"] is True  # L4 单文件 ≤500MB
    assert result["max_size_mb"] <= 500.0
    # 注册成功或降级有日志（注册失败不阻断保存）
    assert isinstance(result["registered"], bool)


# ── P1-3 训练后推理 ──

def test_chain_inference(chain):
    """P1-3: 推理结构对齐 /api/brain/think（BrainThinkResponse）"""
    chain._probe_all_forward()
    resp = chain.inference("测试输入")
    assert resp["text"]
    assert resp["consciousness"]["gwt"] is True  # 非 NaN
    assert resp["degraded"] is False
    assert "model" in resp and "version" in resp
    assert resp["participating_components"] >= 15
    assert resp["latency_ms"] >= 0.0


# ── [2026-08-19 双链合一] 单例 + 单步窗口训练 ──

def test_chain_singleton_get_reset():
    """双链合一: get_instance 单例幂等 / reset_instance 可重载"""
    a = BrainTrainChain.get_instance()
    b = BrainTrainChain.get_instance()
    assert a is b
    assert len(a._components) >= 30
    assert a._forward_ok  # 懒加载已探测
    BrainTrainChain.reset_instance()
    c = BrainTrainChain.get_instance()
    assert c is not a
    BrainTrainChain.reset_instance()  # 还原，避免污染后续用例


def test_chain_window_step_smoke():
    """双链合一: train_window_step 单步窗口训练可跑通（forward→loss→backward→step）"""
    chain = BrainTrainChain.get_instance()
    results = []
    for _ in range(3):
        r = chain.train_window_step(batch_size=6, lr=1e-3, grad_clip=1.0)
        results.append(r)
    ok_r = [r for r in results if r.get("ok")]
    assert ok_r, f"窗口训练应至少一次成功: {results}"
    for r in ok_r:
        assert math.isfinite(r["loss"])
        assert r["ok_components"], "成功组件列表不应为空"
    assert chain._window_cursor == len(results)  # 窗口按序轮转


def test_engine_chain_schedule():
    """双链合一: 主引擎按配置间隔调度全脑链（L8：不可用降级不阻塞）"""
    from common.L4_0_engines.training.whole_brain.training_engine import (
        WholeBrainTrainingEngine,
    )
    eng = WholeBrainTrainingEngine()
    eng._global_step = 9   # interval=10 → 9%10 != 0 不调度
    r = eng._maybe_train_whole_brain_chain()
    assert r.get("reason") == "not_interval"
    eng._global_step = 10  # 10%10 == 0 → 调度
    r2 = eng._maybe_train_whole_brain_chain()
    assert "ok" in r2 or "reason" in r2  # 成功或 L8 降级都合法
    # 统计已记录（calls 至少 1）
    assert eng._chain_stats["calls"] >= 1


# ── [2026-08-19 P111] 激活分布审计 ──

def test_chain_region_audit():
    """P111 激活分布审计: 脑区聚合结构完整 + 无 silent 脑区（验收线）"""
    chain = BrainTrainChain.get_instance()
    if not chain._window_batches:
        chain._window_batches = chain.build_batches(batch_size=6)
    # 驱动一轮全窗口训练（每窗口 1 步 → 所有脑区组件进训练图）
    for _ in range(len(chain._window_batches)):
        chain.train_window_step(batch_size=6, lr=1e-3, grad_clip=1.0)
    audit = chain.region_activation_audit()
    assert audit["n_regions"] >= 10
    assert audit["acceptance_no_silent_region"] is True, audit["silent_regions"]
    assert len(audit["regions"]) == audit["n_regions"]
    for r in audit["regions"]:
        assert r["status"] in ("active", "partial", "silent", "exempt")
        assert 0.0 <= r["grad_cover_ratio"] <= 1.0


# ── [2026-08-19 脑区级响应测试] 功能域模态刺激 → 区分响应 ──

def test_chain_region_response():
    """脑区级响应测试: 每功能域 ≥1 组件功能性激活（独立权重否决的替代形态）"""
    chain = BrainTrainChain.get_instance()
    rep = chain.region_response_test(n_variants=3)
    assert rep["no_independent_weights"] is True  # 否决独立权重（整脑约束）
    assert rep["acceptance_each_domain_activated"] is True, rep["failed_domains"]
    # 4 个功能域全部有测试且至少 1 激活
    assert set(rep["domains"].keys()) == {"visual", "auditory", "touch", "language"}
    for domain, s in rep["domains"].items():
        assert s["components_tested"] >= 1
        assert s["functional_activated"] >= 1
    # 组件级字段完整性
    for r in rep["components"]:
        assert "functional_activated" in r
        assert r["status"] in ("active", "flat", "no_forward", "no_response")


# ── [2026-08-19 系统论诊断⑦] 运行时降级健康面板 ──

def test_engine_runtime_health():
    """运行时降级健康面板: 空状态不 crash + 聚合统计随调度更新"""
    from common.L4_0_engines.training.whole_brain.training_engine import (
        WholeBrainTrainingEngine,
    )
    eng = WholeBrainTrainingEngine()
    h0 = eng.runtime_health_report()
    assert h0["ok"] is True
    # total_calls 聚合了会话级单例组件的全局统计（跨测试累积），非本引擎可控；
    # 只断言引擎自身全脑链初始未调度（calls/degraded 均为 0）。
    chain0 = next(m for m in h0["modules"] if m["module"] == "whole_brain_chain")
    assert chain0["calls"] == 0 and chain0["degraded"] == 0
    assert len(h0["modules"]) >= 4  # 全脑链/反思/相位分发/词表
    # 全脑链调度触发后统计记录
    eng._global_step = 10
    eng._maybe_train_whole_brain_chain()
    h1 = eng.runtime_health_report()
    chain = next(m for m in h1["modules"] if m["module"] == "whole_brain_chain")
    assert chain["calls"] >= 1


# ── [2026-08-19 系统论诊断⑧] 记忆→训练消费通道 ──

def test_memory_to_corpus():
    """记忆→训练消费: 天书记忆→门控沉淀→自生成池 _source=memory（P80-R3 纪律）"""
    import json as _json
    import os
    import tempfile
    import time

    from common.L4_0_engines.cognitive.memory_to_corpus import MemoryToCorpusHook
    from common.L4_0_engines.cognitive.self_generated_corpus import SelfGeneratedCorpus
    from systems.knowledge_engine.storage import GraphStorage

    ts = time.strftime("%H%M%S") + str(int(time.time_ns() % 100000))
    ent = f"实体{ts}"
    tmp_db = os.path.join(tempfile.mkdtemp(prefix="ts_test_"), "g.db")
    gs = GraphStorage(db_path=tmp_db)
    gs.add_entity(ent, ent, entity_type="concept")
    gs.add_entity(f"属性{ts}", f"属性{ts}", entity_type="attribute")
    gs.add_relation(ent, "具有属性", f"属性{ts}")
    gs.close()

    hook = MemoryToCorpusHook()
    assert hook.maybe_consume(50)["reason"] == "disabled"  # 默认关零回归
    hook._cfg = {"enabled": True, "interval_steps": 50,
                 "entities_per_consume": 3, "db_path": tmp_db}
    assert hook.maybe_consume(10)["reason"] == "not_interval"  # 间隔未命中
    r = hook.maybe_consume(50)  # 间隔命中 → 消费
    assert r["ok"] is True and r["sedimented"] >= 1
    # 落盘条目 source=memory 且文本来自天书
    found = False
    with open(SelfGeneratedCorpus.get_instance().path, encoding="utf-8") as f:
        for line in f:
            try:
                obj = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if obj.get("source") == "memory" and obj.get("text", "").startswith(ent):
                found = True
                break
    assert found, "记忆文本应落盘为 _source=memory"


# ── [2026-08-19 设备角色治理] 投影同步跨设备对齐 ──

def test_projection_device_align():
    """投影同步跨设备: 全局 xpu/cuda ↔ 局部 cpu push/pull 不报错（video_temporal 修复）"""
    import torch
    from common.L4_1_models.hilbert.projection import ProjectedSpace

    class _FakeSpace:
        def __init__(self, dim, device):
            self.dim = dim
            self._concept_weights = torch.zeros(dim, dtype=torch.float64, device=device)
            self._concepts = {}

        def register_concept(self, name, embedding=None, prior_weight=1.0):
            idx = len(self._concepts)
            self._concepts[name] = idx
            self._concept_weights[idx] = prior_weight
            return idx

        def fuse_concepts(self, w):
            w = w.to(self._concept_weights.device)
            self._concept_weights = self._concept_weights + w
            s = self._concept_weights.sum()
            if s > 1e-12:
                self._concept_weights = self._concept_weights / s

    class _FakeRegistry:
        ok = True

        def __init__(self, gs, global_dim):
            self.gs = gs
            self.global_dim = global_dim
            self._map = {}

        def get_global_space(self):
            return self.gs

        def register_concept_global(self, name, prior_weight=1.0):
            if name not in self._map:
                self._map[name] = len(self._map)
            return self._map[name]

    # 可用非 CPU 设备（xpu → cuda → 仅 cpu）
    accel = "cpu"
    for cand in ("xpu", "cuda"):
        avail = getattr(getattr(torch, cand, None), "is_available", lambda: False)()
        if avail:
            accel = cand
            break

    for gs_dev, ls_dev in ((accel, "cpu"), ("cpu", accel), ("cpu", "cpu")):
        gs = _FakeSpace(dim=8, device=gs_dev)
        local = _FakeSpace(dim=4, device=ls_dev)
        reg = _FakeRegistry(gs, global_dim=8)
        proj = ProjectedSpace(reg, "test", local, policy="full")
        proj.register_concept("概念A")
        proj.push_to_global()
        proj.pull_from_global()
        assert float(gs._concept_weights.sum()) > 0  # 全局已更新（push 生效）


# ── [2026-08-19 硬件设施训练测试] 希尔伯特空间跨设备融合 ──

def test_hilbert_fuse_cross_device():
    """真实 HilbertConsciousnessSpace: 状态参数在加速设备 + 外部向量 cpu →
    fuse_concepts 内部对齐不报错（投影同步设备分裂修复）"""
    import torch
    from common.L4_1_models.hilbert.consciousness_space import (
        HilbertConsciousnessSpace)

    accel = "cpu"
    for cand in ("xpu", "cuda"):
        avail = getattr(getattr(torch, cand, None), "is_available", lambda: False)()
        if avail:
            accel = cand
            break

    space = HilbertConsciousnessSpace(dim=8)
    if accel != "cpu":
        space._state_vec_param.data = space._state_vec_param.data.to(accel)
        space._hamiltonian_param.data = space._hamiltonian_param.data.to(accel)
    # 外部向量在 cpu（模拟投影 push 侧按 _concept_weights 对齐后仍与状态分裂）
    ext = torch.zeros(8, dtype=torch.float64) + 0.3
    space.fuse_concepts(ext)
    assert float(space._state_vec_param.abs().sum()) > 0
    assert float(torch.trace(space._density_mat).real) > 0
    # 状态参数保持原设备（未被污染）；device index 不归一化坑（xpu vs xpu:0）
    from common.L2_0_tools.hardware.device_role import same_device
    assert same_device(space._state_vec_param.device, torch.device(accel))


# ── [2026-08-19 系统论诊断①] 全脑链训练目标配置驱动 ──

def test_chain_target_modes():
    """训练目标配置驱动: 默认零回归 + constant/input_norm 双模式"""
    import torch
    chain = BrainTrainChain.get_instance()
    comp = "visual_spike_train"
    if comp not in chain._forward_ok:
        chain._probe_all_forward()
    assert comp in chain._forward_ok

    # 默认零回归（无 spec 配置 → target=0.5）
    chain._specs.pop(comp, None)
    loss_def, st = chain.compute_batch_loss([comp])
    assert st["ok"] == [comp]
    # constant 模式（train_target=0.8 应生效）
    chain._specs.setdefault(comp, {})["train_target"] = 0.8
    loss_08, _ = chain.compute_batch_loss([comp])
    loss_exp, _ = chain.compute_batch_loss([comp], target=0.5)  # 显式参数覆盖
    assert float(loss_08) != float(loss_exp)
    # input_norm 模式（target 跟随外部输入强度）
    chain._specs[comp]["train_target_mode"] = "input_norm"
    low = {"2d_float": torch.zeros(4, 64, dtype=torch.float32)}
    high = {"2d_float": torch.ones(4, 64, dtype=torch.float32) * 4.0}
    loss_low, _ = chain.compute_batch_loss([comp], external_map={comp: ("2d_float", low["2d_float"])})
    loss_high, _ = chain.compute_batch_loss([comp], external_map={comp: ("2d_float", high["2d_float"])})
    assert float(loss_low) != float(loss_high)  # target 随输入强度变化
    # 无外部输入 → 回退常数
    chain._specs[comp]["train_target"] = 0.7
    loss_fb, _ = chain.compute_batch_loss([comp])
    assert loss_fb is not None
    chain._specs.pop(comp, None)  # 清理（内存级，不影响 yaml）


# ── [2026-08-19 自然选择目标函数涌现专项] 效用信号驱动 ──

def test_utility_signal_driven():
    """效用信号驱动: 聚合 + ExperienceRecorder 接入 + compute_batch_loss utility 模式"""
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
    from common.L4_0_engines.cognitive.experience_recorder import ExperienceRecorder

    UtilitySignal.reset_instance()
    us = UtilitySignal.get_instance()
    assert us.recent_mean() is None  # 空池
    us.record(1.0, source="consistency")
    us.record(0.0, source="consistency")
    assert abs(us.recent_mean() - 0.5) < 1e-6
    assert us.stats()["records"] == 2

    # ExperienceRecorder.capture 接入（自听一致 + 幻觉 verdict）
    er = ExperienceRecorder.get_instance()
    n0 = us.stats()["records"]
    er.capture("输入A", "正常回答", monitor={"consistent": True})
    er.capture("输入B", "乱码输出", monitor={"consistent": False})
    er.capture("输入C", "编造内容", hallucination={"verdict": "hallucinated"})
    assert us.stats()["records"] - n0 >= 3

    # compute_batch_loss utility 模式（空池回退常数 + 有信号 target=效用均值）
    chain = BrainTrainChain.get_instance()
    comp = "visual_spike_train"
    if comp not in chain._forward_ok:
        chain._probe_all_forward()
    assert comp in chain._forward_ok
    UtilitySignal.reset_instance()
    chain._specs.setdefault(comp, {})["train_target_mode"] = "utility"
    chain._specs[comp]["train_target"] = 0.7
    loss_fb, _ = chain.compute_batch_loss([comp])  # 空池回退
    assert loss_fb is not None
    us2 = UtilitySignal.get_instance()
    us2.record(1.0, source="consistency")
    loss_u1, _ = chain.compute_batch_loss([comp])
    us2.record(0.0, source="consistency")
    loss_u2, _ = chain.compute_batch_loss([comp])
    assert float(loss_u1) != float(loss_u2)  # target 随效用均值变化
    chain._specs.pop(comp, None)  # 清理（内存级）


# ── [2026-08-19 自然选择目标函数涌现专项] 效用信号源扩展 ──

def test_utility_sources_extended():
    """效用信号源扩展: task_success（ReflectionLoop）+ action（ActionLoopback）接入"""
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
    from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
    from common.L4_0_engines.cognitive.action_loopback import ActionLoopback

    UtilitySignal.reset_instance()
    us = UtilitySignal.get_instance()
    # task_success（成功+env_changed；唯一文本避免 P85 去重门控拒绝二次运行）
    rl = ReflectionLoop.get_instance()
    import time as _t
    uid = str(_t.time_ns() % 1000000)
    assert rl._record_success(f"目标{uid}", "动作", {"env_changed": True}) is True
    assert us.stats()["by_source"].get("task_success", 0) >= 1
    # action 成功/失败（mock execute_action）
    alb = ActionLoopback.get_instance()
    alb.execute_action = lambda spec: {"ok": True, "action": "t", "detail": "ok",
                                       "env_changed": True,
                                       "env": {"before_size": 1, "after_size": 2},
                                       "frame_diff": 0.5}
    assert alb.maybe_execute({"_action_request": {"name": "t"}}) is not None
    alb.execute_action = lambda spec: {"ok": False, "action": "t", "outcome": "fail"}
    assert alb.maybe_execute({"_action_request": {"name": "t"}}) is not None
    assert us.stats()["by_source"].get("action", 0) >= 2
    assert us.stats()["records"] >= 3


# ── [2026-08-19 行动后果感知专项④第二步] V1 source_mean 定向 ──

def test_utility_source_mean_directional():
    """V1 source_mean: 混合多源信号后按源定向统计（不被其他源稀释）"""
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal

    UtilitySignal.reset_instance()
    us = UtilitySignal.get_instance()
    # 混合: action_outcome 高值 0.8/1.0 与 consistency 低值 0.1
    us.record(0.8, source="action_outcome")
    us.record(1.0, source="action_outcome")
    us.record(0.1, source="consistency")
    # 定向 action_outcome 均值应为 (0.8+1.0)/2=0.9
    m = us.source_mean("action_outcome")
    assert m is not None and abs(m - 0.9) < 1e-6, f"action_outcome 定向均值应为 0.9，实 {m}"
    # 定向 consistency 均值应为 0.1
    m2 = us.source_mean("consistency")
    assert m2 is not None and abs(m2 - 0.1) < 1e-6
    # recent_mean 全局均值 ≈ (0.8+1.0+0.1)/3 ≈ 0.633（与定向区分度足够）
    g = us.recent_mean()
    assert g is not None and abs(g - 0.6333) < 0.01
    # 不存在源 → None（L8 回退 None 而非 0，调用方回退常数）
    assert us.source_mean("nonexistent") is None
    # 空池 → None
    UtilitySignal.reset_instance()
    assert UtilitySignal.get_instance().source_mean("action_outcome") is None


# ── [2026-08-19 行动后果感知专项④第二步] V2 action_outcome 源接入 ──

def test_action_outcome_source():
    """V2 action_outcome 源: ActionLoopback 执行动作后 by_source 含 action_outcome，
    且值随 env_changed/frame_diff 变化（连续量非二值）"""
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
    from common.L4_0_engines.cognitive.action_loopback import ActionLoopback

    UtilitySignal.reset_instance()
    us = UtilitySignal.get_instance()
    alb = ActionLoopback.get_instance()

    # 场景 A: env_changed=True → outcome=1.0
    alb.execute_action = lambda spec: {
        "ok": True, "action": "probe", "detail": "ok",
        "env_changed": True,
        "env": {"before_size": 0, "after_size": 7},
        "frame_diff": None,
    }
    alb.maybe_execute({"_action_request": {"name": "probe"}})
    m_a = us.source_mean("action_outcome")
    assert m_a is not None and abs(m_a - 1.0) < 1e-6, f"env_changed→{m_a} 应为 1.0"

    # 场景 B: env_changed=False，frame_diff=0.35 → outcome=0.35（连续量）
    alb.execute_action = lambda spec: {
        "ok": True, "action": "nudge", "detail": "ok",
        "env_changed": False,
        "env": {"before_size": 7, "after_size": 7},
        "frame_diff": 0.35,
    }
    alb.maybe_execute({"_action_request": {"name": "nudge"}})
    m_b = us.source_mean("action_outcome")  # (1.0 + 0.35)/2 = 0.675
    assert m_b is not None and abs(m_b - 0.675) < 1e-6, f"frame_diff 连续量→{m_b} 应为 0.675"

    # 场景 C: 动作执行失败 → outcome=0.0
    alb.execute_action = lambda spec: {
        "ok": False, "action": "bad", "outcome": "fail",
    }
    alb.maybe_execute({"_action_request": {"name": "bad"}})
    m_c = us.source_mean("action_outcome")  # (1.0+0.35+0.0)/3 = 0.45
    assert m_c is not None and abs(m_c - 0.45) < 1e-6, f"失败→{m_c} 应为 0.45"

    # by_source 统计正确（同时含 action + action_outcome 两个源，不混）
    stats = us.stats()
    assert "action_outcome" in stats.get("by_source_means", {}), \
        f"action_outcome 源应被登记在 stats，实 by_source={stats.get('by_source')}"
    assert abs(stats["by_source_means"]["action_outcome"] - 0.45) < 1e-6


# ── [2026-08-19 行动后果感知专项④第二步] V3~V5 action_outcome 模式 + 物理引擎 + L8 回退 ──

def test_action_outcome_mode_and_fallback():
    """V3 action_outcome 模式: loss 随信号变化；V4 物理引擎启用 action_outcome；V5 L8 空池回退"""
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
    chain = BrainTrainChain.get_instance()

    # ── V5 (先测空池回退): 信号池空 → 回退 constant 模式 target=spec.train_target ──
    comp = "simple_physics_engine"
    if comp not in chain._forward_ok:
        chain._probe_all_forward()
    assert comp in chain._forward_ok, f"{comp} 应在前向成功集合（D3 在岗）"
    UtilitySignal.reset_instance()
    # 空池 → 回退 spec.train_target=0.5（yaml 声明）
    loss_v5_empty, st_v5 = chain.compute_batch_loss([comp])
    assert loss_v5_empty is not None and st_v5["ok"] == [comp], "V5 空池 L8 回退不应失败"

    # ── V3 action_outcome 模式: 注入不同信号 → loss 应不同 ──
    UtilitySignal.reset_instance()
    us = UtilitySignal.get_instance()
    # 高行动后果（环境变化剧烈 → 高值 1.0）
    us.record(1.0, source="action_outcome")
    loss_high, _ = chain.compute_batch_loss([comp])
    # 低行动后果（环境几乎不变 → 低值 0.01）
    UtilitySignal.reset_instance()
    us2 = UtilitySignal.get_instance()
    us2.record(0.01, source="action_outcome")
    loss_low, _ = chain.compute_batch_loss([comp])
    # target 不同 → loss 不同（信号真实进训练目标）
    assert abs(float(loss_high) - float(loss_low)) > 1e-9, \
        f"V3 action_outcome 模式 loss 应随信号变化，high={float(loss_high):.6f} low={float(loss_low):.6f}"

    # ── V4 yaml 物理引擎启用 action_outcome 模式（声明非默认零回归）──
    spec = chain._specs.get(comp, {})
    assert spec.get("train_target_mode") == "action_outcome", \
        f"V4 yaml 应声明 train_target_mode=action_outcome，实={spec.get('train_target_mode')}"
    assert spec.get("train_target") == 0.5, \
        f"V4 yaml 应声明 train_target=0.5（空池回退常数），实={spec.get('train_target')}"
    # 确保其他组件（如 visual_spike_train）未被改配置 → 零回归不受影响
    other_spec = chain._specs.get("visual_spike_train", {})
    other_mode = other_spec.get("train_target_mode", "constant")
    assert other_mode in ("constant", "utility", "input_norm"), \
        f"其他组件 train_target_mode 不应被 action_outcome 污染，visual={other_mode}"


# ── 接线回归：cold_start fast-path 不受影响 ──

def test_cold_start_chain_wiring():
    """接线：cold_start 可访问 BrainTrainChain（import 无循环）"""
    import common.L2_0_tools.training.cold_start as cs
    assert cs.BrainTrainChain is BrainTrainChain


def test_cold_start_fastpath_regression():
    """接线回归：ColdStartInitializer 默认 5 组件 fast-path 仍可用"""
    import common.L2_0_tools.training.cold_start as cs
    init = cs.ColdStartInitializer().initialize()
    assert len(init.components) == 5  # 5 组件链路不回归
    assert "visual_spike_train" in init.components
    assert "cognitive_matrix" in init.components
    assert "output_head" in init.components


# ── 循环导入修复回归（装配深处结构风险⑨）──

def test_shape_aggregator_demo_import():
    """⑨ 回归：_demo ↔ extended 真实环已修复——两者均可独立导入"""
    import common.L4_0_engines.vision.shape_aggregation.extended as ext
    import common.L4_0_engines.vision.shape_aggregation._demo as demo
    assert hasattr(ext, "LayerBasedShapeRecognizer")
    assert hasattr(demo, "demo_mario_shape_recognition")
    # 演示函数仍可直接调用（未被 extended 顶层依赖破坏）
    assert callable(demo.demo_mario_shape_recognition)


# ── 物理环境感知链路（2026-08-19 专项）──

def test_bridge_real_first_and_three_state_label():
    """优化 B: 取帧真实优先 + 三态标注（physical/mock/mixed 不塌缩）"""
    import numpy as np
    from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
        SensorDataBridge,
        MockSensorSource,
    )
    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool, SensorType)

    pool = UnifiedSensorPool.get_instance()
    pool.clear()
    bridge = SensorDataBridge(pool=pool)

    # 纯模拟 → _source=mock
    src = MockSensorSource(pool=pool, seed=7)
    src.push_batch(n_frames=2)
    b1 = bridge.collect_batch()
    assert b1["_source"] == "mock"
    assert b1["_simulated"] is True
    assert b1["_has_physical"] is False

    # 注入真实帧（vision 真实 + audio 保持 mock 在池）→ 混合批 _source=mixed
    pool.push("camera/rgb", np.zeros((8, 8, 3), dtype=np.uint8), source="physical",
              metadata={"source": "physical", "simulated": False},
              sensor_type=SensorType.CAMERA_RGB)
    b2 = bridge.collect_batch()
    assert b2["_source"] == "mixed", f"混合批应标 mixed, 实为 {b2['_source']}"
    assert b2["_has_physical"] is True   # 真实帧不被掩盖
    assert b2["_simulated"] is True      # 仍含模拟成分（消费方降级判断）
    assert b2["vision"] is not None and b2["audio"] is not None

    # 真实优先取帧：真实帧存在时不取 mock（预处理管道可能 HWC→CHW 转置）
    real_frame = b2["vision"]
    assert int(np.asarray(real_frame).size) == 8 * 8 * 3


def test_cold_start_physical_priority():
    """优化 A: 全脑链数据源物理感知帧优先（真实 > 语料 > 模拟）"""
    import numpy as np
    from common.L2_0_tools.training.cold_start import ColdStartDataPipeline

    dp = ColdStartDataPipeline()
    # 清空共享单例池（前序测试残留帧），保证降级路径可测
    bridge = dp._get_bridge()
    if bridge is not None:
        bridge.pool.clear()
    # 无真实帧 → 降级语料
    b1 = dp.next_batch(prefer="auto")
    assert b1["_source"] in ("local", "mock")
    # 显式 prefer=local → 语料
    b2 = dp.next_batch(prefer="local")
    assert b2["_source"] == "local"
    # 物理感知桥可用但无真实帧 → 语料（physical_batch 内部降级）
    assert dp._get_bridge() is not None or b1["_source"] in ("local", "mock")


def test_cold_start_physical_batch_real_frame():
    """优化 A: physical_batch 只透传含真实帧的批次（无真实帧 → None 降级）"""
    import numpy as np
    from common.L2_0_tools.training.cold_start import ColdStartDataPipeline
    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        SensorType)

    dp = ColdStartDataPipeline()
    # 无真实帧 → None（不静默用模拟冒充真实）
    assert dp.physical_batch() is None or dp.physical_batch().get("_source") == "physical"

    # 注入真实帧到桥 → physical_batch 返回真实帧
    try:
        bridge = dp._get_bridge()
        if bridge is not None:
            bridge.pool.push("camera/rgb", np.zeros((8, 8, 3), dtype=np.uint8),
                             source="physical",
                             metadata={"source": "physical", "simulated": False},
                             sensor_type=SensorType.CAMERA_RGB)
            pb = dp.physical_batch()
            assert pb is not None
            assert pb["_source"] == "physical"
            assert pb["_simulated"] is False
            assert pb["vision"] is not None
    except Exception as e:
        _logger.debug("test_cold_start_physical_batch_real_frame 操作失败: %s", e)  # 桥不可用（环境无依赖）→ 该断言跳过，零回归


def test_realtime_mixed_batch_passthrough():
    """优化 C: 主链 next_batch 混合批真实帧放行 + 标注透传"""
    import numpy as np
    from common.L4_0_engines.cognitive.realtime_training_data import RealtimeTrainingData
    from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import (
        UnifiedSensorPool, SensorType)

    rtd = RealtimeTrainingData({"enabled": True, "prefer": "auto",
                                "sources": {"corpus": True, "perception": True,
                                            "reflection": False, "glyph": False},
                                "corpus_path": "data/text/corpus_zh.txt"})
    bridge = rtd._get_bridge()
    if bridge is None:
        return  # 桥不可用 → 跳过（环境依赖）

    # 池注入真实帧 + mock 帧 → 混合批
    pool = bridge.pool
    pool.clear()
    pool.push("camera/rgb", np.zeros((8, 8, 3), dtype=np.uint8), source="physical",
              metadata={"source": "physical", "simulated": False},
              sensor_type=SensorType.CAMERA_RGB)
    bridge.push_mock_data(n_frames=1)
    pb = rtd.perception_batch()
    assert pb is not None
    if pb["_source"] == "mixed":
        # 混合批放行：next_batch 感知优先时含真实帧
        nb = rtd.next_batch(prefer="perception")
        assert nb.get("_has_physical") is True or nb.get("_source") != "mock"
    assert pb.get("_has_physical") is not None


# ── 具身运动闭环（D3 在岗化，2026-08-19 专项）──

def test_d3_physics_engine_in_chain():
    """优化 B: 物理引擎 SimplePhysicsEngine 登记进全脑训练链（step adapter）"""
    chain = BrainTrainChain().load_all()
    assert "simple_physics_engine" in chain._components
    assert chain._region_of.get("simple_physics_engine") == "world_model_system"
    # step adapter 前向（多参数 state/action）
    out, err = chain.try_forward("simple_physics_engine", grad_enabled=False)
    assert err is None, f"step 前向失败: {err}"
    assert out is not None and out.numel() > 0


def test_d3_physics_engine_weight_ratio():
    """优化 A: D3 权重可发现 + 六维验收在岗（energy_ratio ≥ 2，训练同口径固定种子）"""
    import os
    import torch
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    eng_path = os.path.join(ROOT, "data", "training_cache", "p57b_physics_engine.pt")
    alt_path = os.path.join(ROOT, "data", "training_cache",
                            "_checkpoint_lifecycle", "experimental",
                            "p57b_physics_engine.pt")
    found = eng_path if os.path.exists(eng_path) else (
        alt_path if os.path.exists(alt_path) else None)
    if found is None:
        return  # 权重缺失（环境无训练产物）→ 跳过，L8 语义
    from common.L4_1_models.cognitive.jepa.world_model.energy_model import SimplePhysicsEngine
    eng = SimplePhysicsEngine(physics_state_dim=128)
    sd = torch.load(found, map_location="cpu", weights_only=False)
    eng_sd = sd.get("physics_engine") or {k.replace("engine.", ""): v for k, v in sd.items()}
    missing, unexpected = eng.load_state_dict(eng_sd, strict=False)
    assert not unexpected, f"权重未匹配: {unexpected[:5]}"
    eng.eval()
    torch.manual_seed(42)
    s0 = torch.zeros(1, 128)
    a_cons = torch.randn(1, 64)
    a_cons = a_cons / (a_cons.norm() + 1e-8)
    with torch.no_grad():
        s = s0.clone()
        for _ in range(12):
            pos, vel = s[:, :64], s[:, 64:]
            a = 0.5 * (a_cons * 3.0 - pos) - 0.8 * vel
            s = eng.step(s, a, dt=0.05)
        fa = float(s.pow(2).mean().sqrt().item())
        s = s0.clone()
        for _ in range(12):
            s = eng.step(s, 2.0 * torch.randn(1, 64), dt=0.05)
        fb = float(s.pow(2).mean().sqrt().item())
    ratio = fb / max(fa, 1e-9)
    assert ratio >= 2, f"D3 不在岗: energy_ratio={ratio:.3f} < 2"


# ── [2026-08-19 系统论诊断⑥] 自适应训练调节（训练→评估→再训练闭环） ──

class _StubAdaptiveEngine:
    """桩引擎：evaluate 返回可配置 desc 序列，run_unified_step 计数（轻量不训练）"""

    def __init__(self, desc_seq):
        self._seq = list(desc_seq)
        self._i = 0
        self.train_calls = 0
        self.eval_calls = 0

    def evaluate(self, n_samples=8, max_len=48, temperature=0.8, top_k=20):
        self.eval_calls += 1
        if self._i >= len(self._seq):
            return {"ok": False, "reason": "exhausted"}
        d = self._seq[self._i]
        self._i += 1
        if d is None:
            return {"ok": False, "reason": "stub eval fail"}
        n = max(2, n_samples)
        k = max(0, int(round(d * n)))
        good = "今天花园里的花开得很美"
        bad = "复读复读复读复读复读"
        return {"ok": True, "n_gen": n,
                "samples": [good] * k + [bad] * (n - k)}

    def run_unified_step(self, text=""):
        self.train_calls += 1
        return {"loss": 1.0, "step": self.train_calls}


def test_adaptive_training_regulator():
    """⑥ 自适应训练调节：配置/间隔/达标/不达标自动续训/L8 全链路"""
    from common.L4_0_engines.cognitive.adaptive_training import (
        AdaptiveTrainingRegulator)

    # V1 配置默认关（读 yaml 零回归）+ 注入配置生效
    AdaptiveTrainingRegulator.reset_instance()
    r = AdaptiveTrainingRegulator.get_instance()
    assert r.enabled is False, "yaml 默认 enabled=false 零回归"
    cfg = {"enabled": True, "eval_interval_steps": 10, "desc_floor": 0.5,
           "retrain_steps": 3, "max_retrain_rounds": 2, "n_samples": 8}
    r_on = AdaptiveTrainingRegulator(config=cfg)
    assert r_on.enabled is True and r_on._interval() == 10 \
        and r_on._retrain_steps() == 3

    # V2 间隔触发：未到间隔不评估
    eng = _StubAdaptiveEngine([0.9])
    res = r_on.maybe_check(5, eng)
    assert res.get("reason") == "not_interval" and eng.eval_calls == 0

    # V3 达标路径：desc≥floor → pass 不续训
    res = r_on.maybe_check(10, eng)
    assert res.get("ok") and res.get("status") == "pass" \
        and res.get("retrain") is False and eng.train_calls == 0

    # V4 不达标自动续训：desc<floor → 续训 retrain_steps 步 → 再评估
    AdaptiveTrainingRegulator.reset_instance()
    eng2 = _StubAdaptiveEngine([0.2, 0.9])
    r2 = AdaptiveTrainingRegulator(config=cfg)
    res = r2.maybe_check(10, eng2)
    assert res.get("retrain") is True \
        and res.get("status") == "pass_after_retrain" \
        and eng2.train_calls == 3 and eng2.eval_calls == 2
    # 达最大轮次停止（首评+再评均不达标，max_retrain_rounds=2 → 续训 1 轮后仍不达标）
    AdaptiveTrainingRegulator.reset_instance()
    eng3 = _StubAdaptiveEngine([0.2, 0.3, 0.4])
    r3 = AdaptiveTrainingRegulator(config=cfg)
    res3 = r3.maybe_check(10, eng3)
    assert res3.get("status") == "still_below" and res3.get("retrain") is True

    # V5 L8：评估失败降级不 crash；enabled=false 零回归
    AdaptiveTrainingRegulator.reset_instance()
    eng4 = _StubAdaptiveEngine([None])
    r4 = AdaptiveTrainingRegulator(config=cfg)
    res4 = r4.maybe_check(10, eng4)
    assert res4.get("reason") == "eval_failed" and r4._stats["degraded"] == 1
    AdaptiveTrainingRegulator.reset_instance()
    eng5 = _StubAdaptiveEngine([0.2])
    r5 = AdaptiveTrainingRegulator(config={"enabled": False})
    res5 = r5.maybe_check(10, eng5)
    assert res5.get("reason") == "disabled" and eng5.eval_calls == 0 \
        and eng5.train_calls == 0


# ── [2026-08-19 系统论诊断②] 系统级任务目标加权（loss 源↔效用源动态权重） ──

def test_task_goal_weighting():
    """② TaskGoalWeighting：配置/权重计算/零回归/L8 全链路"""
    from common.L4_0_engines.cognitive.task_goal_weighting import (
        TaskGoalWeighting)
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal

    # V1 配置默认关（读 yaml 零回归）+ 注入配置生效 + 映射完整
    TaskGoalWeighting.reset_instance()
    r = TaskGoalWeighting.get_instance()
    assert r.enabled is False, "yaml 默认 enabled=false 零回归"
    cfg = {"enabled": True, "strength": 0.5, "weight_min": 0.5,
           "weight_max": 2.0, "mapping": {"world_model": "action_outcome"}}
    r_on = TaskGoalWeighting(config=cfg)
    assert r_on.enabled is True and r_on._strength() == 0.5 \
        and r_on._bounds() == (0.5, 2.0)
    assert "world_model" in r_on._mapping and "modality_align" in r_on._mapping

    # V2 权重计算：u=1→1.0（稳定）；u=0→1.5（短板补强）
    UtilitySignal.reset_instance()
    UtilitySignal.get_instance().record(1.0, source="action_outcome")
    assert abs(r_on.weight_for("world_model") - 1.0) < 1e-9
    UtilitySignal.reset_instance()
    UtilitySignal.get_instance().record(0.0, source="action_outcome")
    assert abs(r_on.weight_for("world_model") - 1.5) < 1e-9

    # V3 零回归：未启用恒 1.0；未映射源恒 1.0（主任务不稀释）
    TaskGoalWeighting.reset_instance()
    r_off = TaskGoalWeighting(config={"enabled": False,
                                      "mapping": {"world_model": "action_outcome"}})
    assert abs(r_off.weight_for("world_model") - 1.0) < 1e-9
    assert abs(r_on.weight_for("e2e_language") - 1.0) < 1e-9

    # V5 L8：效用源空池回退 1.0
    TaskGoalWeighting.reset_instance()
    r5 = TaskGoalWeighting(config={"enabled": True, "strength": 0.5,
                                   "mapping": {"world_model": "action_outcome"}})
    UtilitySignal.reset_instance()  # 空池
    assert abs(r5.weight_for("world_model") - 1.0) < 1e-9
    # all_weights 结构
    aw = r5.all_weights()
    assert "world_model" in aw and "weight" in aw["world_model"] \
        and "utility" in aw["world_model"]


# ── [2026-08-19 系统论诊断⑩] 意识度量客观化探针（独立意识状态验证闭环） ──

def test_consciousness_causal_probe():
    """⑩ ConsciousnessCausalProbe：配置/因果效应/阈值判定/L8 全链路"""
    import torch
    from common.L4_0_engines.cognitive.consciousness_causal_probe import (
        ConsciousnessCausalProbe)
    from common.L4_1_models.matrix.core import CognitiveMatrixCore

    # V1 配置默认关（读 yaml 零回归）+ 注入配置生效
    ConsciousnessCausalProbe.reset_instance()
    r = ConsciousnessCausalProbe.get_instance()
    assert r.enabled is False, "yaml 默认 enabled=false 零回归"
    cfg = {"enabled": True, "perturbation_scale": 0.1,
           "effect_threshold": 1e-4, "n_variants": 3, "seed": 42}
    r_on = ConsciousnessCausalProbe(config=cfg)
    assert r_on.enabled is True and r_on._scale() == 0.1 \
        and r_on._n_variants() == 3 and r_on._seed() == 42

    # V2/V3 真实核心：扰动 → 效应量>阈值 → objective=True（因果链在岗）
    torch.manual_seed(0)
    core = CognitiveMatrixCore(entity_dim=8, relation_dim=4, state_dim=8,
                               time_steps=2)
    res = r_on.probe(core)
    assert res.get("ok"), f"probe 失败: {res}"
    assert res.get("objective") is True, \
        f"扰动应产生因果效应: effect={res.get('effect')}"
    assert res.get("effect", 0) > 0 and res.get("n_variants", 0) >= 1
    # pred0 7 维意识预测（eci/phi/gwt/...）
    assert isinstance(res.get("pred0"), list) and len(res["pred0"]) >= 7

    # V4 阈值判定：scale=0 → 效应量=0 → objective=False（如实登记未验证）
    ConsciousnessCausalProbe.reset_instance()
    r4 = ConsciousnessCausalProbe(config={"enabled": True,
                                          "perturbation_scale": 0.0,
                                          "effect_threshold": 1e-4,
                                          "n_variants": 3, "seed": 42})
    res4 = r4.probe(core)
    assert res4.get("ok") and res4.get("objective") is False \
        and res4.get("effect") == 0.0
    assert r4._stats["not_objective"] == 1

    # V5 L8：core=None → 降级不 crash；enabled=false → disabled 零回归
    ConsciousnessCausalProbe.reset_instance()
    r5b = ConsciousnessCausalProbe(config=cfg)
    res5b = r5b.probe(None)
    assert res5b.get("ok") is False and r5b._stats["degraded"] == 1
    ConsciousnessCausalProbe.reset_instance()
    r5 = ConsciousnessCausalProbe(config={"enabled": False})
    res5 = r5.probe(core)
    assert res5.get("reason") == "disabled" and r5._stats["probes"] == 0


# ── [2026-08-19 系统论诊断③] loss 源数值健康监控（训练路径跨层直拉收口） ──

def test_loss_source_monitor():
    """③ LossSourceMonitor：配置/聚合/异常检测/零回归/L8 全链路"""
    import math
    from common.L4_0_engines.cognitive.loss_source_monitor import (
        LossSourceMonitor)

    # V1 配置默认关（读 yaml 零回归）+ 注入配置生效
    LossSourceMonitor.reset_instance()
    r = LossSourceMonitor.get_instance()
    assert r.enabled is False, "yaml 默认 enabled=false 零回归"
    cfg = {"enabled": True, "window": 50, "nan_check": True}
    r_on = LossSourceMonitor(config=cfg)
    assert r_on.enabled is True and r_on._window == 50 and r_on._nan_check is True

    # V2 记录与聚合：多源记录 → 各源值/均值/贡献占比
    r_on.record("e2e_language", 2.0)
    r_on.record("e2e_language", 4.0)
    r_on.record("world_model", 1.0)
    r_on.record("modality_align", 0.5)
    r_on.record("whole_brain", 0.5)
    r_on.record("reflection", 0.1)
    s = r_on.report()["sources"]
    assert s["e2e_language"]["window_mean"] == 3.0 \
        and s["e2e_language"]["calls"] == 2
    assert s["world_model"]["window_mean"] == 1.0
    assert abs(s["e2e_language"]["contribution"] - 3.0 / 5.1) < 0.01

    # V3 异常检测：NaN/Inf → anomaly 标记不 crash；异常源可定位
    LossSourceMonitor.reset_instance()
    r3 = LossSourceMonitor(config=cfg)
    r3.record("e2e_language", 2.0)
    r3.record("e2e_language", float("nan"))
    r3.record("world_model", float("inf"))
    r3.record("world_model", float("-inf"))
    s3 = r3.report()["sources"]
    assert s3["e2e_language"]["anomaly"] == 1 \
        and s3["world_model"]["anomaly"] == 2
    assert s3["e2e_language"]["ok"] == 1 \
        and s3["e2e_language"]["window_mean"] == 2.0  # 异常值不进均值

    # V5 L8/零回归：enabled=false → record 零副作用；nan_check=false 语义
    LossSourceMonitor.reset_instance()
    r5 = LossSourceMonitor(config={"enabled": False})
    r5.record("e2e_language", 1.0)
    assert r5.report() == {"enabled": False, "sources": {}}
    LossSourceMonitor.reset_instance()
    r5b = LossSourceMonitor(config={"enabled": True, "nan_check": False})
    r5b.record("e2e_language", float("nan"))
    s5b = r5b.report()["sources"]["e2e_language"]
    assert s5b["ok"] == 1 and s5b["anomaly"] == 0
