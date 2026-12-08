# -*- coding: utf-8 -*-
"""P1043 C1 前置可复跑基线 — 注册名 ↔ 自报名分叉 / 白名单命中核对（隔离态 / cpu）。

本线切片（硬边界）：
  - 只覆盖「实例化计数 + 注册名↔自报名分叉 + 白名单命中核对」。
  - 前向 / 反向 / 梯度归属 / ΔW 对比由另一基线测试线负责，本文件不写。

隔离态约束（承接 P1043 §5.3 C1、§4.3.1；规则 W/T/G/L6/S/Z）：
  - 不加载真实权重/检查点；不构造全量优化器；不启 engine / orchestrator /
    assembler / auto_register_all_trainable / 服务端口 / Qt。
  - 空初始化两个目标组件；合成数据仅做结构贯穿断言，禁止冒充收敛或训练有效。
  - 路径推导基于 helper.ROOT（规则 T），测试文件内无硬编码绝对路径。

RED 基线约定：
  - 预期变红的测试在 docstring 标注 RED 基线与 P1043 缺口映射；禁止 mock 掉
    断言、吞异常、xfail、skip-to-green，或用占位数据冒充「训练有效/loss 收敛」。
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path
from typing import List

import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import _p1043_c1_helpers as helper  # noqa: E402

EXPECTED_GROUPS = {"model", "consciousness_bridge", "thalamus"}
PROBE_REPORT = helper.ROOT / "tmp" / "probe_p1041_prod_report.json"

RED_BASELINES = [
    {
        "name": "test_red_pathB_components_reach_optimizer_groups",
        "gap": "P1043 §4.3.1 路径B 白名单 0 命中（注册名↔自报名分叉）",
        "expected": "RED",
    },
    {
        "name": "test_red_bridge_standard_trainable_interface",
        "gap": "P1043 §4.3.1 意识桥缺标准 TrainableComponent 接口"
        "（get_component_name / train_step(batch, global_step)）——B1 第一环已闭合",
        "expected": "CLOSED(B1)",
    },
]

# 本地 skip 登记：pytest 9 不在节点留存 report，skip 节点由调用点显式登记，
# 供会话收尾派生 skipped 计数（来源如实标注，不冒充 pytest 内部统计）。
_SKIPPED_NODES: List[str] = []


def _environment_block(node: pytest.Item, reason: str) -> None:
    """登记一条 environment_block skip 并抛出 pytest.skip。"""
    _SKIPPED_NODES.append(node.name)
    pytest.skip(reason)


# ──────────────────────────────── fixtures ────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def _env_bootstrap():
    """会话级环境引导：固定 cpu / 线程上限，归档 env 与起始 RSS 快照。"""
    torch = helper.bootstrap_torch()
    helper.record(
        "env",
        {
            "torch": torch.__version__,
            "device": "cpu",
            "cpu_count": os.cpu_count(),
            "pid": os.getpid(),
            "slice": "registry_names",
        },
    )
    helper.RECORD["rss"].append({"label": "start", **helper.memory_snapshot()})
    yield


@pytest.fixture
def memory_guard(request: pytest.FixtureRequest):
    """规则 W 内存护栏：可用内存低于阈值 → skip 并记录原因；通过则留快照。"""
    snapshot = helper.memory_snapshot()
    available_gb = helper.memory_free_gb()
    threshold_gb = helper.memory_block_threshold_gb()
    guard = helper.RECORD.setdefault("env", {}).setdefault("memory_guard", {})
    guard.update(
        {
            "available_gb": available_gb,
            "threshold_gb": threshold_gb,
            "snapshot": snapshot,
            "blocked": False,
        }
    )
    if available_gb < threshold_gb:
        guard["blocked"] = True
        guard["reason"] = f"available {available_gb}GB < threshold {threshold_gb}GB（规则 W 红线①）"
        _environment_block(request.node, f"environment_block: 可用内存 {available_gb}GB < 护栏阈值 {threshold_gb}GB")
    yield


@pytest.fixture(scope="session", autouse=True)
def _archive_report(request: pytest.FixtureRequest):
    """会话收尾：派生 pytest 计数，回填 RECORD 并落 tmp 结构化报告。"""
    yield
    session = request.session
    failed = int(getattr(session, "testsfailed", 0))
    collected = int(getattr(session, "testscollected", 0))
    skipped = len(_SKIPPED_NODES)
    summary = {
        "collected": collected,
        "passed": max(0, collected - failed - skipped),
        "failed": failed,
        "skipped": skipped,
        "skipped_nodes": list(_SKIPPED_NODES),
        "count_source": "session.testsfailed/testscollected + 本地 skip 登记；"
        "pytest 9 未在节点留存 report，failed 计数含 error",
        "red_baselines": RED_BASELINES,
    }
    helper.RECORD["pytest_summary"] = summary
    out = helper.dump_report(stem="p1043_c1_names_report")
    summary["report_path"] = str(out)
    helper.dump_report(stem="p1043_c1_names_report")


# ─────────────────────────────── 观测基线测试 ──────────────────────────────


def test_whitelist_trainable_groups(request: pytest.FixtureRequest):
    """白名单读取：optimizer.trainable_groups 必须恰为两项注册名。

    证据分层：confirmed = 配置真源 training_features.yaml optimizer 段回读；
    freeze/bridge 配置项只归档观测，不做恒真断言。读配置环境性失败 →
    environment_block skip，不改写成恒真断言。
    """
    policy = helper.read_optimizer_policy()
    helper.record("whitelist", policy)
    if not policy:
        helper.record_error("whitelist_read", RuntimeError("policy 为空：配置读取环境性失败"))
        _environment_block(request.node, "environment_block: optimizer policy 读取为空")
    groups = set(policy.get("trainable_groups") or [])
    assert groups == EXPECTED_GROUPS, f"白名单口径漂移: 实测 {sorted(groups)} != 期望 {sorted(EXPECTED_GROUPS)}"


def test_model_instantiation_and_name_fork(memory_guard):
    """主模型隔离实例化：参数计数 + 注册名/自报名分叉现状归档。

    现状（confirmed，P1043 §4.3.1）：路径 A 按 orchestrator 注册名 model 命中；
    路径 B 属性扫描取自报名 language_four_head，∉ 白名单 → 被滤掉。
    """
    model = helper.make_model()
    stats = helper.count_params(model)
    has_name = hasattr(model, "get_component_name")
    runtime_name = model.get_component_name() if has_name else None
    helper.record(
        "model",
        {
            "class": type(model).__name__,
            "module": type(model).__module__,
            "has_get_component_name": has_name,
            "runtime_component_name": runtime_name,
            "registered_name_orchestrator": helper.PATH_A_MODEL_NAME,
            **stats,
        },
    )
    assert stats["numel"] > 0, "主模型参数 numel 为 0"
    assert stats["requires_grad"] == stats["numel"], "存在 requires_grad=False 参数"
    assert runtime_name == "language_four_head", f"自报名漂移: {runtime_name!r}"

    whitelist = list(helper.read_optimizer_policy().get("trainable_groups") or [])
    path_a_hit = helper.PATH_A_MODEL_NAME in whitelist
    path_b_filtered = helper.pathb_filtered(runtime_name, whitelist)
    helper.record(
        "match",
        {
            "whitelist": sorted(whitelist),
            "model_pathA_registered_name_hit": path_a_hit,
            "model_pathB_runtime_name": runtime_name,
            "model_pathB_filtered": path_b_filtered,
        },
    )
    assert path_a_hit is True, "路径 A 注册名 model 未命中白名单"
    assert path_b_filtered is True, "路径 B 自报名未被现状过滤（口径可能已对齐）"


def test_bridge_instantiation_and_name_absent(memory_guard):
    """意识桥隔离实例化：标准接口自报名归档（P1043 §5.4.1 B1 闭合后口径）。

    现状（B1 闭合后 confirmed）：TrainableConsciousnessBridge 继承
    BaseTrainableComponent，自报名 ``trainable_consciousness_bridge``；
    路径 A 注册名 consciousness_bridge 命中 WL-B 白名单；路径 B 自报名
    与注册名口径分叉仍存（RED① 归 B4，本环不消）→ 自报名不在白名单，被过滤。
    """
    bridge = helper.make_bridge()
    stats = helper.count_params(bridge)
    has_name = hasattr(bridge, "get_component_name")
    runtime_name = bridge.get_component_name() if has_name else None
    helper.record(
        "bridge_name",
        {
            "class": type(bridge).__name__,
            "module": type(bridge).__module__,
            "has_get_component_name": has_name,
            "runtime_component_name": runtime_name,
            "registered_name_orchestrator": helper.PATH_A_BRIDGE_NAME,
            **stats,
        },
    )
    assert stats["numel"] > 0, "意识桥参数 numel 为 0"
    assert stats["requires_grad"] == stats["numel"], "存在 requires_grad=False 参数"
    assert has_name is True, "意识桥应暴露 get_component_name()（B1 标准接口）"
    assert runtime_name == "trainable_consciousness_bridge", f"自报名漂移: {runtime_name!r}"

    whitelist = list(helper.read_optimizer_policy().get("trainable_groups") or [])
    path_a_hit = helper.PATH_A_BRIDGE_NAME in whitelist
    path_b_filtered = helper.pathb_filtered(runtime_name, whitelist)
    helper.RECORD["match"]["bridge_pathA_registered_name_hit"] = path_a_hit
    helper.RECORD["match"]["bridge_pathB_runtime_name"] = runtime_name
    helper.RECORD["match"]["bridge_pathB_filtered"] = path_b_filtered
    assert path_a_hit is True, "路径 A 注册名 consciousness_bridge 未命中白名单"
    assert path_b_filtered is True, "路径 B 自报名不在白名单（口径分叉未对齐，RED① 现状）"


def test_pathB_discovered_zero_intersection(request: pytest.FixtureRequest):
    """路径 B 引擎表 comp_id 归档：与优化器白名单零交集核对。

    comp_id 清单来源：tmp/probe_p1041_prod_report.json 顶层 ``forward[]``
    数组（每条含 ``id`` / ``runtime_name``，即 P1043 §4.3.1 的 14 项引擎表）。
    ``path_B.discovered.names/count`` 在本快照为空，仅作补充观测归档。
    JSON 缺失、forward 缺失/非 list → 记 unknown 并 environment_block skip，
    禁止臆造清单（规则 Q）。
    """
    if not PROBE_REPORT.exists():
        helper.RECORD["match"]["pathB_report"] = {
            "status": "unknown",
            "reason": "probe report missing",
            "path": str(PROBE_REPORT),
        }
        _environment_block(request.node, "environment_block: probe_p1041_prod_report.json 缺失")
    try:
        data = json.loads(PROBE_REPORT.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — 观测失败归类 environment_block
        helper.record_error("pathB_report_parse", exc)
        _environment_block(request.node, "environment_block: 探针报告 JSON 解析失败")

    forward = data.get("forward")
    if not isinstance(forward, list):
        helper.RECORD["match"]["pathB_report"] = {
            "status": "unknown",
            "reason": "forward 数组缺失或非 list",
            "forward": forward,
        }
        _environment_block(request.node, "environment_block: forward 数组缺失或非 list")

    forward_ids = [f.get("id") for f in forward if isinstance(f, dict) and f.get("id")]
    forward_runtime_names = [f.get("runtime_name") for f in forward if isinstance(f, dict) and f.get("id")]
    discovered = (data.get("path_B") or {}).get("discovered")
    discovered_names = discovered.get("names") if isinstance(discovered, dict) else None
    discovered_count = discovered.get("count") if isinstance(discovered, dict) else None

    whitelist = sorted(helper.read_optimizer_policy().get("trainable_groups") or [])
    intersection = sorted(set(forward_ids) & set(whitelist))
    helper.RECORD["match"]["pathB_report"] = {
        "status": "confirmed",
        "comp_id_source": "forward[].id",
        "forward_ids": forward_ids,
        "forward_runtime_names": forward_runtime_names,
        "whitelist": whitelist,
        "intersection": intersection,
        "discovered_supplementary": {
            "count": discovered_count,
            "names": discovered_names,
            "note": "本快照 path_B.discovered 段为空；14 项清单取自 forward 数组",
        },
    }
    helper.RECORD["evidence_tiers"]["pathB_report"] = (
        "forward[].id / runtime_name 为报告回读 confirmed，零交集断言基于此；"
        "path_B.discovered 段本快照为空，仅补充归档，不参与断言"
    )
    assert intersection == [], f"路径 B comp_id 与白名单存在交集: {intersection}"


# ──────────────────────────────── RED 基线 ────────────────────────────────


def test_red_pathB_components_reach_optimizer_groups(memory_guard):
    """RED 基线① — 路径 B 过滤后主模型与意识桥仍应进入优化器组（当前不成立）。

    目标行为（待 B4 修复后转绿）：路径 B 按自报名 / registry id 过滤后，主模型与
    意识桥仍能被收入优化器组。当前实测两者均被滤掉：主模型自报名
    language_four_head ∉ 白名单；意识桥自报名 trainable_consciousness_bridge
    （B1 第一环补齐）与注册名 consciousness_bridge 口径分叉，仍被路径 B 过滤。

    缺口映射：P1043 §4.3.1「注册名 ↔ 组件自报名分叉」——白名单按 orchestrator
    注册名书写，路径 B 属性扫描取自报名，两套口径不对齐（路径 B 白名单 0 命中）。
    本缺口归 B4，B1 第一环不消。

    纪律：本断言如实标红；禁止 mock 掉断言、改生产代码转绿或用占位数据冒充。
    """
    model = helper.make_model()
    bridge = helper.make_bridge()
    whitelist = list(helper.read_optimizer_policy().get("trainable_groups") or [])
    model_name = model.get_component_name() if hasattr(model, "get_component_name") else None
    bridge_name = bridge.get_component_name() if hasattr(bridge, "get_component_name") else None
    model_kept = not helper.pathb_filtered(model_name, whitelist)
    bridge_kept = not helper.pathb_filtered(bridge_name, whitelist)
    helper.RECORD["red_baseline_1"] = {
        "model_runtime_name": model_name,
        "bridge_runtime_name": bridge_name,
        "whitelist": sorted(whitelist),
        "model_kept_pathB": model_kept,
        "bridge_kept_pathB": bridge_kept,
        "gap": RED_BASELINES[0]["gap"],
    }
    assert model_kept is True, "RED: 主模型在路径 B 白名单过滤下被滤掉，未进入优化器组"
    assert bridge_kept is True, "RED: 意识桥在路径 B 白名单过滤下被滤掉，未进入优化器组"


def test_red_bridge_standard_trainable_interface():
    """RED 基线② — 意识桥标准 TrainableComponent 接口（B1 第一环已闭合，转绿）。

    闭合后实测：TrainableConsciousnessBridge 继承 BaseTrainableComponent，
    暴露 get_component_name() 与 train_step(batch, global_step)；旧
    train_sensory_step(sensory_tensor) 孤岛步保留为 kill-switch 回退路径。

    缺口映射：P1043 §4.3.1 表格「意识桥无 get_component_name 方法，属性扫描
    调自报名 → AttributeError 被 :131 吞」；train_step 契约缺口由 B1 第一环补齐。

    纪律：断言如实记录闭合后状态；禁止 mock 接口或吞异常转绿。
    """
    bridge = helper.make_bridge()
    has_name = hasattr(bridge, "get_component_name")
    has_train_step = hasattr(bridge, "train_step")
    params: List[str] = []
    if has_train_step:
        params = list(inspect.signature(bridge.train_step).parameters)
    helper.RECORD.setdefault("bridge_name", {})["red_baseline_2"] = {
        "has_get_component_name": has_name,
        "has_train_step": has_train_step,
        "train_step_params": params,
        "gap": RED_BASELINES[1]["gap"],
    }
    assert has_name is True, "RED: 意识桥未暴露 get_component_name()"
    assert has_train_step is True, "RED: 意识桥未暴露 train_step(batch, global_step)"
    assert params == ["batch", "global_step"], f"RED: train_step 签名不符: {params}"
