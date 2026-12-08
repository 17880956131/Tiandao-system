# -*- coding: utf-8 -*-
"""P1043 C1 前置可复跑基线 — 前向贯穿 + 梯度归属 + ΔW 对比（隔离态 / cpu / 合成最小批）。

边界（承接 P1043 §5.3 C1、规则 W/T/G/X/L6/S/Z/M）：
  - 仅隔离实例化 ``FourHeadLanguageModel`` + ``TrainableConsciousnessBridge``；不加载真实
    权重/检查点；不构造全量 10.8 亿参数 AdamW（只对两项组件 requires_grad 参数构造最小
    局部优化器）；不启 engine / orchestrator / assembler / auto_register / 服务端口 / Qt；
    不 forward 全量模型（helper 最小参数集）。
  - 合成数据只证明结构贯穿（有输出 / 有梯度 / 参数有变化），不写成 loss 收敛或训练有效
    （规则 L6：活着 ≠ 有效）。
  - 本线只覆盖：前向贯穿 / 标准 train_step / 梯度归属 / 桥旧孤岛步 / ΔW 对比 / 统一图回传
    缺口（RED）。实例化计数 / 注册名分叉 / 白名单核对由 sibling 文件
    ``test_p1043_c1_registry_names.py`` 负责，本文件不重复。

RED 基线映射：
  - ``test_red_bridge_not_reached_by_unified_loss`` → P1043 §4.1 / §5.2 B1：组件 loss
    未并入统一 total_loss、未参与统一 backward；桥参数梯度只来自其自身旧孤岛步。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 强制 CPU（规则：隔离态基线不占加速设备）。必须先于业务模块导入，确保硬件扫描
# 不把 torch 默认设备切到 xpu/cuda（对齐 tests/test_e2e_training.py 先例）。
os.environ.setdefault("TIANDAO_NO_GPU", "1")
os.environ.setdefault("TIANDAO_NO_NPU", "1")

# 规则 T：同目录 helper 经 __file__ 相对路径入 sys.path，禁止硬编码绝对路径。
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import _p1043_c1_helpers as helpers  # noqa: E402


import logging
_logger = logging.getLogger(__name__)
def _force_cpu_default_device() -> None:
    """复位 torch 默认设备到 cpu（conftest 预导入路由模块可能已切 xpu）。"""
    torch = helpers.bootstrap_torch()
    try:
        torch.set_default_device("cpu")
    except Exception as e:
        _logger.warning("_force_cpu_default_device 操作失败: %s", e)


# ── 会话级归档 fixtures：计数 + 收尾落盘 ──────────────────────────────────

RED_TESTS = [
    {
        "name": "test_red_bridge_not_reached_by_unified_loss",
        "gap": "P1043 §4.1 / §5.2 B1（B1 第一环已闭合）",
        "note": "原缺口：桥组件 loss 未并入统一 total_loss、未参与统一 backward；"
                "B1 第一环补标准接口并并入统一聚合，隔离态实测桥梯度非零（结构贯穿，非收敛证明）",
    }
]

# 本地 skip 登记：pytest 9 不在节点留存 report，护栏 skip 由调用点显式登记，
# 供会话收尾派生 skipped 计数（来源如实标注，不冒充 pytest 内部统计）。
_SKIPPED_NODES: list[str] = []


# ── 会话级归档 fixtures ─────────────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def _env_bootstrap():
    """会话级环境引导：固定 cpu / 线程上限，归档 env 与起始 RSS 快照。"""
    torch = helpers.bootstrap_torch()
    _force_cpu_default_device()
    helpers.record(
        "env",
        {
            "torch": torch.__version__,
            "device": "cpu",
            "batch_size": helpers.BATCH_SIZE,
            "seq_len": helpers.SEQ_LEN,
            "vocab_size": helpers.VOCAB_SIZE,
            "slice": "forward_grad_delta",
        },
    )
    helpers.record("rss", [{"label": "start", **helpers.memory_snapshot()}])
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
        "count_source": "session.testsfailed/testscollected + 本地护栏 skip 登记；"
        "pytest 9 未在节点留存 report，failed 计数含 error",
        "red_tests": RED_TESTS,
    }
    helpers.record("pytest_summary", summary)
    helpers.record(
        "evidence_tiers",
        {
            "forward_shape": "confirmed（隔离运行态实测，合成批）",
            "model_grad_existence": "confirmed（隔离运行态实测）",
            "bridge_grad_via_legacy_step": "confirmed（隔离运行态实测，旧孤岛步保留）",
            "bridge_not_in_unified_graph": "closed（B1 第一环：桥 train_step loss 并入统一聚合，隔离态实测桥梯度非零）",
            "production_orchestrator_path": "unknown（需 orchestrator 真实 bootstrap，见 §4.4）",
        },
    )
    helpers.record("rss", [{"label": "end", **helpers.memory_snapshot()}])
    out = helpers.dump_report(stem="p1043_c1_forward_report")
    summary["report_path"] = str(out)
    helpers.dump_report(stem="p1043_c1_forward_report")


# ── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def memory_guard():
    """规则 W 内存护栏：低于阈值 skip 并记录；通过则记录 RSS / 可用内存。"""
    snap = helpers.memory_snapshot()
    free_gb = helpers.memory_free_gb()
    threshold = helpers.memory_block_threshold_gb()
    helpers.record("rss", [{"label": "memory_guard", "free_gb": free_gb, "threshold_gb": threshold, **snap}])
    if free_gb < threshold:
        helpers.record_error(
            "memory_guard", RuntimeError(f"可用内存 {free_gb}GB < 阈值 {threshold}GB，规则 W 禁止加载模型")
        )
        _SKIPPED_NODES.append("memory_guard")
        pytest.skip(f"规则 W：可用内存 {free_gb}GB 低于阈值 {threshold}GB")
    return {"free_gb": free_gb, "threshold_gb": threshold, **snap}


@pytest.fixture(scope="module")
def model(memory_guard):
    """隔离空初始化主模型（最小参数集，cpu；不加载权重）。"""
    _force_cpu_default_device()
    inst = helpers.make_model()
    helpers.record("model", helpers.count_params(inst))
    helpers.record("rss", [{"label": "after_model", **helpers.memory_snapshot()}])
    return inst


@pytest.fixture(scope="module")
def bridge(memory_guard):
    """隔离空初始化意识桥（不加载权重）。"""
    _force_cpu_default_device()
    inst = helpers.make_bridge()
    helpers.record("bridge", helpers.count_params(inst))
    helpers.record("rss", [{"label": "after_bridge", **helpers.memory_snapshot()}])
    return inst


# ── 1. 主模型前向贯穿（结构断言） ────────────────────────────────────────


def test_model_forward_structure(model):
    """前向贯穿：logits 3-D 且末维 == VOCAB_SIZE；loss 张量且 requires_grad。

    仅结构断言（形状 / 张量属性），不判断 loss 收敛或训练有效（规则 L6）。
    """
    torch = helpers.bootstrap_torch()
    batch = helpers.make_text_batch()
    input_ids, labels = batch["input_ids"], batch["labels"]

    logits, loss, meta = model.forward(input_ids, labels=labels)

    forward_rec = {
        "input_keys": sorted(batch.keys()),
        "input_ids_shape": list(input_ids.shape),
        "labels_shape": list(labels.shape),
        "logits_shape": list(logits.shape) if torch.is_tensor(logits) else None,
        "loss_is_tensor": torch.is_tensor(loss),
        "loss_requires_grad": bool(loss.requires_grad) if torch.is_tensor(loss) else None,
        "loss_value": float(loss.item()) if torch.is_tensor(loss) else None,
        "meta_keys": sorted(meta.keys()) if isinstance(meta, dict) else None,
    }
    helpers.record("forward", forward_rec)
    helpers.record("rss", [{"label": "after_model_forward", **helpers.memory_snapshot()}])

    assert torch.is_tensor(logits), "logits 应为张量"
    assert logits.dim() == 3, f"logits 应为 3-D，实 {tuple(logits.shape)}"
    assert logits.shape[-1] == helpers.VOCAB_SIZE, f"末维应 == VOCAB_SIZE({helpers.VOCAB_SIZE})，实 {logits.shape[-1]}"
    assert torch.is_tensor(loss), "loss 应为张量"
    assert loss.requires_grad is True, "loss 应带计算图（requires_grad=True）"


# ── 2. 主模型标准 train_step ────────────────────────────────────────────


def test_model_train_step(model):
    """标准 train_step(batch, global_step)：返回 TrainStepResult 且 loss 为张量。

    skipped / 零 loss / 缺键容错路径如实记录状态；抛异常时记录 error 并映射 §4.1，
    不吞掉异常（如实标红）。
    """
    from common.L1_0_definitions.trainer_types import TrainStepResult

    torch = helpers.bootstrap_torch()
    batch = helpers.make_text_batch()
    step_batch = {"input_ids": batch["input_ids"], "labels": batch["labels"]}
    try:
        result = model.train_step(step_batch, 0)
    except Exception as exc:  # noqa: BLE001 — 记录后重新抛出，不吞异常
        helpers.record_error("model_train_step", exc)
        helpers.record("model_train_step", {"status": "error", "gap_mapping": "P1043 §4.1"})
        raise

    metrics = result.metrics if isinstance(result.metrics, dict) else {}
    step_rec = {
        "is_train_step_result": isinstance(result, TrainStepResult),
        "loss_is_tensor": torch.is_tensor(result.loss),
        "loss_value": float(result.loss.item()) if torch.is_tensor(result.loss) else None,
        "metrics_keys": sorted(metrics.keys()),
        "status": metrics.get("status"),
        "skipped": metrics.get("status") == "skipped",
    }
    helpers.record("model_train_step", step_rec)

    assert isinstance(result, TrainStepResult), "train_step 应返回 TrainStepResult"
    assert torch.is_tensor(result.loss), "result.loss 应为张量"


# ── 3. 主模型梯度归属 ──────────────────────────────────────────────────


def test_model_grad_attribution(model):
    """隔离态梯度存在：zero_grad → 前向 → backward，非零梯度张量 > 0（结构贯穿）。"""
    torch = helpers.bootstrap_torch()
    batch = helpers.make_text_batch()
    model.zero_grad(set_to_none=True)
    _, loss, _ = model.forward(batch["input_ids"], labels=batch["labels"])

    assert torch.is_tensor(loss) and loss.requires_grad, "loss 无计算图，未 backward"
    loss.backward()

    stats = helpers.grad_stats(model)
    helpers.record("grad", {"model": stats})
    helpers.record("rss", [{"label": "after_model_backward", **helpers.memory_snapshot()}])

    assert stats["nonzero_grad_tensors"] > 0, "主模型应存在非零梯度张量（结构贯穿）"


# ── 4. 意识桥旧孤岛步 ──────────────────────────────────────────────────


def test_bridge_legacy_sensory_step(bridge):
    """桥旧孤岛步 train_sensory_step：内部自行 backward，返回 detach 后的 float。

    显式记录：该方法不是统一 train_step(batch, global_step)；梯度只来自其自身孤岛步。
    """
    sensory = helpers.make_sensory()
    bridge.zero_grad(set_to_none=True)

    try:
        result = bridge.train_sensory_step(sensory)
    except Exception as exc:  # noqa: BLE001 — 记录后重新抛出
        helpers.record_error("bridge_step", exc)
        raise

    stats = helpers.grad_stats(bridge)
    step_rec = {
        "sensory_shape": list(sensory.shape),
        "step_result_keys": sorted(result.keys()) if isinstance(result, dict) else None,
        "recon_loss": result.get("recon_loss") if isinstance(result, dict) else None,
        "has_standard_train_step": hasattr(bridge, "train_step"),
        "interface_note": (
            "旧孤岛接口 train_sensory_step(sensory_tensor)：内部自行 loss.backward()，"
            "返回 detach 后的 float；不是统一 train_step(batch, global_step)"
        ),
        **stats,
    }
    helpers.record("bridge", {**helpers.count_params(bridge), **step_rec})
    helpers.record("rss", [{"label": "after_bridge_step", **helpers.memory_snapshot()}])

    assert stats["nonzero_grad_tensors"] > 0, "桥旧孤岛步应产生非零梯度张量"


# ── 5. ΔW 对比（最小局部优化器，1 step） ───────────────────────────────


def test_delta_w_comparison(model, bridge):
    """ΔW：两项组件 requires_grad 参数构造局部 AdamW(lr=1e-3, wd=0)，1 step 后参数有变化。

    桥走旧孤岛步（内部已 self-backward）；不对其返回的 float 二次 backward。
    仅证明参数被优化器更新（结构贯穿），不证明收敛或有效（规则 L6）。
    """
    torch = helpers.bootstrap_torch()
    params = [p for p in list(model.parameters()) + list(bridge.parameters()) if p.requires_grad]

    before = {**helpers.snapshot_params(model, "model"), **helpers.snapshot_params(bridge, "bridge")}
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)

    model.zero_grad(set_to_none=True)
    bridge.zero_grad(set_to_none=True)

    batch = helpers.make_text_batch()
    _, loss_m, _ = model.forward(batch["input_ids"], labels=batch["labels"])
    loss_m.backward()

    res_b = bridge.train_sensory_step(helpers.make_sensory())  # 内部已 backward
    opt.step()

    after = {**helpers.snapshot_params(model, "model"), **helpers.snapshot_params(bridge, "bridge")}
    dw = helpers.delta_w(before, after)
    dw["param_groups"] = len(opt.param_groups)
    dw["total_params"] = int(sum(p.numel() for p in params))
    dw["bridge_step_return"] = res_b
    helpers.record("delta_w", dw)
    helpers.record("rss", [{"label": "after_opt_step", **helpers.memory_snapshot()}])

    assert dw["changed_tensors"] > 0, "1 step 后应有参数张量发生变化"
    assert dw["max_abs_delta"] > 0.0, "1 step 后最大绝对差应 > 0"


# ── 6. RED 基线：桥参数未从统一 total_loss 计算图收到梯度 ─────────────────


def test_red_bridge_not_reached_by_unified_loss(model, bridge):
    """[P1043 §5.4.1 B1 闭合后行为] 统一图单次 backward 后桥参数收到梯度。

    隔离态统一图模拟：主模型 forward loss + 桥标准 ``train_step`` loss 聚合为
    unified_loss，单次 backward 后桥存在非零梯度张量，主模型梯度不回退。
    仅证结构贯穿与梯度流，不证明收敛或训练有效（规则 L6）；禁止 mock 梯度。

    缺口映射（已闭合）：原 P1043 §4.1 / §5.2 B1 —— 组件 loss 未并入统一
    total_loss、未参与统一 backward；B1 第一环补标准接口并把桥可微 loss 并入
    统一聚合，旧孤岛步 train_sensory_step 保留为回退路径。
    """
    from common.L1_0_definitions.trainer_types import TrainStepResult

    torch = helpers.bootstrap_torch()
    model.zero_grad(set_to_none=True)
    bridge.zero_grad(set_to_none=True)

    batch = helpers.make_text_batch()
    _, loss_m, _ = model.forward(batch["input_ids"], labels=batch["labels"])

    sensory = helpers.make_sensory()
    bridge_result = bridge.train_step({"sensory": sensory}, 0)
    assert isinstance(bridge_result, TrainStepResult), "桥 train_step 应返回 TrainStepResult"
    assert torch.is_tensor(bridge_result.loss), "桥 result.loss 应为张量"
    assert bridge_result.loss.requires_grad is True, "桥 loss 应带计算图（requires_grad=True）"

    # 模拟编排器管道聚合：统一 total_loss = 主模型 loss + 桥 loss（同口径加权前）
    unified_loss = loss_m + bridge_result.total_loss()
    unified_loss.backward()  # 统一 total_loss 单次 backward（含桥 loss 图）

    bridge_stats = helpers.grad_stats(bridge)
    model_stats = helpers.grad_stats(model)
    helpers.record(
        "match",
        {
            "red_test": "test_red_bridge_not_reached_by_unified_loss",
            "bridge_grad_after_unified_backward": bridge_stats,
            "model_grad_after_unified_backward": model_stats,
            "bridge_train_step_metrics": bridge_result.metrics,
            "gap_mapping": "P1043 §4.1 / §5.2 B1：组件 loss 并入统一 total_loss、参与统一 backward（B1 第一环闭合）",
        },
    )

    # 目标行为断言：统一图 backward 后桥参数收到非零梯度；主模型梯度不回退。
    assert bridge_stats["nonzero_grad_tensors"] > 0, (
        "统一 total_loss 计算图未回传到桥参数（桥 loss 未并入主图、未参与统一 backward，见 P1043 §4.1 / B1）"
    )
    assert model_stats["nonzero_grad_tensors"] > 0, "主模型梯度张量数回退（B1 防回归）"
