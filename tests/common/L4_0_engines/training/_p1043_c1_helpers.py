# -*- coding: utf-8 -*-
"""P1043 C1 可复跑基线 — 共享辅助夹具（隔离态 / cpu / 合成最小批）。

边界（承接 P1043 §5.3 C1、规则 W/T/G/L6）：
  - 仅隔离实例化两个目标组件；不加载真实权重/检查点；不构造全量优化器；
    不启 engine / orchestrator / assembler / auto_register；不绑端口/Qt/服务。
  - 合成数据只做结构贯穿断言（实例化/形状/梯度存在/ΔW 存在），禁止冒充
    收敛、loss 下降或"训练有效"。
  - 路径推导全部基于 ``Path(__file__)``，禁止硬编码绝对路径（规则 T）。

本模块被两个基线测试文件复用：
  - test_p1043_c1_registry_names.py  注册名 ↔ 自报名分叉 / 白名单命中
  - test_p1043_c1_forward_grad_delta.py  前向贯穿 / 梯度归属 / ΔW 对比
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# ── 规则 T：项目根由本文件位置推导（tests/common/L4_0_engines/training/ → parents[4]）──
ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src"
TMP_DIR = ROOT / "data" / "tmp"
REPORT_PATH = ROOT / "tmp" / "p1043_c1_baseline_report.json"

# 模块导入即完成环境引导：必须先于 torch / 业务模块导入（自动注册开关等）。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("TIANDAO_AUTO_REGISTER_LANGUAGE", "0")
os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")
TMP_DIR.mkdir(parents=True, exist_ok=True)
for _var in ("TMPDIR", "TEMP", "TMP"):
    os.environ.setdefault(_var, str(TMP_DIR))

# 白名单两项（配置真源 training_features.yaml optimizer.trainable_groups）；
# 这里只作路径 A 注册名常量记录，真实名单以 read_optimizer_policy() 读配置为准。
PATH_A_MODEL_NAME = "model"
PATH_A_BRIDGE_NAME = "consciousness_bridge"

# 最小实例化参数（隔离探针 2026-11-21 实测口径，见 tmp/probe_p1043_c1_smoke_report.json）。
MINI_MODEL_KWARGS: Dict[str, Any] = {
    "vocab_size": 2048,
    "d_model": 256,
    "n_layers": 2,
    "n_heads": 4,
    "num_kv_heads": 1,
    "d_ff": 1024,
    "max_seq_len": 256,
    "cognitive_dim": 128,
    "d_intent": 256,
    "workspace_dim": 256,
}
MINI_BRIDGE_KWARGS: Dict[str, Any] = {"d_model": 128, "hilbert_dim": 64}

BATCH_SIZE = 4
SEQ_LEN = 8
VOCAB_SIZE = 2048

# 路径 B（p711 mixin）comp_id → 优化器组名映射表复刻（optimizer_build_p711_mixin.py:72-79）。
PATHB_GROUP_MAP: Dict[str, str] = {
    "test_self_supervised": "self_supervised",
    "vision_encoder": "vision",
    "audio_encoder": "audio",
    "language_model": "language",
    "tactile_encoder": "tactile",
    "world_model": "world_model",
}

# 结构化归档（测试过程中逐项 record，dump_report 落 tmp JSON）。
RECORD: Dict[str, Any] = {
    "env": {},
    "whitelist": {},
    "model": {},
    "bridge": {},
    "forward": {},
    "grad": {},
    "delta_w": {},
    "match": {},
    "errors": [],
    "rss": [],
    "evidence_tiers": {},
}


def bootstrap_torch():
    """导入 torch 并固定 cpu / 线程上限（规则 W：隔离态不占算力余量）。"""
    import torch

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    return torch


def memory_snapshot() -> Dict[str, float]:
    """读取进程 RSS 与可用物理内存（MB）；失败时返回空 dict，不阻断测试。"""
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        vm = psutil.virtual_memory()
        return {
            "rss_mb": round(proc.memory_info().rss / 1024 / 1024, 2),
            "available_mb": round(vm.available / 1024 / 1024, 2),
            "total_mb": round(vm.total / 1024 / 1024, 2),
            "vm_percent": round(vm.percent, 2),
        }
    except Exception as exc:  # noqa: BLE001 — 观测失败不阻断基线
        RECORD["errors"].append(f"memory_snapshot: {repr(exc)}")
        return {}


def memory_free_gb() -> float:
    snap = memory_snapshot()
    return round(snap.get("available_mb", 0.0) / 1024.0, 2)


def memory_block_threshold_gb() -> float:
    """规则 W 红线：可用 <6GB 或 <总量 20%（取高者）禁止加载新模型。"""
    snap = memory_snapshot()
    total_gb = snap.get("total_mb", 32_000.0) / 1024.0
    return max(6.0, 0.20 * total_gb)


def record(key: str, payload: Any) -> None:
    """归档一条观测（覆盖同键；errors/rss 类列表追加）。"""
    if key in ("errors", "rss") and isinstance(payload, list):
        RECORD.setdefault(key, []).extend(payload)
    else:
        RECORD[key] = payload


def record_error(tag: str, exc: Exception) -> None:
    import traceback

    RECORD["errors"].append({"tag": tag, "repr": repr(exc), "traceback": traceback.format_exc()[-1200:]})


def dump_report(stem: str = "p1043_c1_baseline_report") -> Path:
    """把 RECORD 落到 tmp 结构化报告（幂等覆盖；stem 区分两条基线测试线）。"""
    import json

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = REPORT_PATH.with_name(f"{stem}.json")
    out.write_text(json.dumps(RECORD, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return out


def read_optimizer_policy() -> Dict[str, Any]:
    """复刻两条路径的白名单读法（training_features.optimizer / 顶层 optimizer）。

    与 p711 mixin ``_p881_read_optimizer_policy``、orchestrator
    ``_read_optimizer_policy`` 同口径；配置缺失/异常 → 空 dict（回退现状）。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config

        data = load_yaml_config("services_training_features_training_features", required=False) or {}
    except Exception as exc:  # noqa: BLE001
        RECORD["errors"].append(f"policy_read: {repr(exc)}")
        return {}
    if not isinstance(data, dict):
        return {}
    tf = data.get("training_features", {})
    opt: Optional[Dict[str, Any]] = None
    if isinstance(tf, dict) and isinstance(tf.get("optimizer"), dict):
        opt = tf["optimizer"]
    elif isinstance(data.get("optimizer"), dict):
        opt = data["optimizer"]
    if opt and ("trainable_groups" in opt or "freeze_components" in opt):
        bridge_cfg = (tf.get("consciousness_bridge", {}) if isinstance(tf, dict) else {}) or {}
        return {
            "trainable_groups": list(opt.get("trainable_groups") or []),
            "freeze_components": list(opt.get("freeze_components") or []),
            "bridge_enabled": bridge_cfg.get("enabled"),
            "bridge_module": bridge_cfg.get("module_path"),
            "bridge_class": bridge_cfg.get("class_name"),
            "bridge_init_kwargs": bridge_cfg.get("init_kwargs") or {},
        }
    return {}


def count_params(module: Any) -> Dict[str, int]:
    """统计参数张量数 / 总 numel / requires_grad numel。"""
    params = list(module.parameters())
    return {
        "param_tensors": len(params),
        "numel": int(sum(p.numel() for p in params)),
        "requires_grad": int(sum(p.numel() for p in params if p.requires_grad)),
    }


def make_model():
    """空初始化主模型（最小参数集，cpu；不加载权重）。"""
    from common.L4_0_engines.language.four_head_model import FourHeadLanguageModel

    model = FourHeadLanguageModel(**MINI_MODEL_KWARGS)
    model.eval()
    return model


def make_bridge():
    """空初始化意识桥（按 training_features.yaml init_kwargs；不加载权重）。"""
    from common.L4_0_engines.cognitive.integrations.bridges.trainable import (
        consciousness,
    )

    bridge = consciousness.TrainableConsciousnessBridge(**MINI_BRIDGE_KWARGS)
    bridge.eval()
    return bridge


def make_text_batch():
    """合成最小文本批：input_ids / labels，形状 (B, seq_len)。"""
    torch = bootstrap_torch()
    g = torch.manual_seed(0)
    input_ids = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN), generator=g)
    labels = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN), generator=g)
    return {"input_ids": input_ids, "labels": labels}


def make_sensory() -> Any:
    """合成感官批：(B, hilbert_dim+3=67)，对齐桥 train_sensory_step 入参。"""
    torch = bootstrap_torch()
    return torch.randn(BATCH_SIZE, MINI_BRIDGE_KWARGS["hilbert_dim"] + 3)


def pathb_filtered(comp_id: Optional[str], whitelist: List[str]) -> bool:
    """复刻路径 B 白名单过滤判定（p711 mixin :93-97）。

    返回 True 表示该 comp_id 被白名单滤掉（不进优化器组）。
    comp_id 为 None（取不到自报名）→ 同样不命中，视为滤掉。
    """
    if not whitelist:
        return False
    if comp_id is None:
        return True
    group_name = PATHB_GROUP_MAP.get(comp_id, comp_id)
    return group_name not in whitelist and comp_id not in whitelist


def grad_stats(module: Any) -> Dict[str, int]:
    """统计 backward 后梯度张量数 / 非零梯度张量数 / 梯度 numel。"""
    grad_tensors = 0
    nonzero_tensors = 0
    grad_numel = 0
    nonzero_numel = 0
    for p in module.parameters():
        if p.grad is not None:
            grad_tensors += 1
            grad_numel += p.grad.numel()
            if float(p.grad.abs().sum().item()) > 0:
                nonzero_tensors += 1
                nonzero_numel += int((p.grad != 0).sum().item())
    return {
        "grad_tensors": grad_tensors,
        "nonzero_grad_tensors": nonzero_tensors,
        "grad_numel": grad_numel,
        "nonzero_grad_numel": nonzero_numel,
    }


def snapshot_params(module: Any, prefix: str) -> Dict[str, Any]:
    """step 前参数快照（cpu clone，脱离计算图）。"""
    return {f"{prefix}.{n}": p.detach().cpu().clone() for n, p in module.named_parameters()}


def delta_w(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """对比 step 前后参数张量：变更张量数 / 最大绝对差。"""
    changed = 0
    max_delta = 0.0
    for name, before_t in before.items():
        after_t = after[name]
        if not torch_allclose(before_t, after_t):
            changed += 1
        max_delta = max(max_delta, float((after_t - before_t).abs().max().item()))
    return {"tensors": len(before), "changed_tensors": changed, "max_abs_delta": round(max_delta, 10)}


def torch_allclose(a: Any, b: Any) -> bool:
    import torch

    return torch.allclose(a, b, atol=1e-10, rtol=1e-8)
