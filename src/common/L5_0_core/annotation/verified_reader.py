# -*- coding: utf-8 -*-
"""
[ss_fix1 块5根断点] verified 标签回流训练集桥接 + 两道硬闸门

职责：
  1. 读取 AnnotationStore 落盘到 verified/ 的 AnnotationPoint（真实 JSON 格式，
     AnnotationPoint.from_dict 反序列化），转换为训练侧样本字典。
  2. 硬闸门① 人工抽检比例：可配置比例 + 确定性 seed 抽样，供真值核对。
  3. 硬闸门② holdout 回归验证：确定性留存集切分 + 基线/候选指标对比判定，
     不达标拒绝采纳/回滚。

纪律（P145/规则A）：
  - 本模块是标注→训练的读取桥接（扩展点），不另起独立训练器/优化器/训练循环；
    实际批次装配由统一训练引擎消费本桥接产出的样本字典。
  - 目录路径走 config_router 路由 + path_canon.canonicalize，代码不硬编码数据目录。
  - 其余防偏差闸门（双教师一致性 / 概率标定 / 来源隔离）本轮仅留接口，status=interface_only。

落盘真实格式（AnnotationPoint.to_dict，engine_types.py:37）：
  point_id, sample_type, label, confidence, attributes, bbox, source,
  status, timestamp, reviewed_by, corrections
"""
from __future__ import annotations

import json
import logging
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from common.L1_0_definitions.types.annotation.engine_types import (
    AnnotationPoint, AnnotationStatus,
)

logger = logging.getLogger("VerifiedLabelBridge")


# ── 配置读取 ──────────────────────────────────────────────────────────

def _load_cfg() -> Dict[str, Any]:
    """从配置路由读取 verified_label_bridge 段（缺失返回空 dict，L8 降级）。"""
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        cfg = load_yaml_config("verified_label_bridge", required=False) or {}
        return cfg.get("verified_label_bridge", {}) or {}
    except Exception as e:  # noqa: BLE001
        logger.debug("verified_label_bridge 配置读取失败: %s", e)
        return {}


# ── verified 标签读取 ────────────────────────────────────────────────

class VerifiedLabelReader:
    """读取 verified/ 目录下的 AnnotationPoint JSON，转换为训练样本字典。"""

    def __init__(self, verified_dir: Optional[str] = None):
        cfg = _load_cfg()
        rel = verified_dir or cfg.get("verified_dir", "data/annotations/verified")
        from common.L5_0_core.path_canon import path_canon
        self.root = path_canon.canonicalize(rel)

    def list_verified(self) -> List[AnnotationPoint]:
        """返回目录内 status=verified 的标注点；目录缺失/坏文件跳过（L8）。"""
        if not os.path.isdir(self.root):
            logger.debug("verified 目录不存在: %s", self.root)
            return []
        points: List[AnnotationPoint] = []
        for fn in sorted(os.listdir(self.root)):
            if not fn.endswith(".json"):
                continue
            p = os.path.join(self.root, fn)
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                pt = AnnotationPoint.from_dict(d)
                if pt.status == AnnotationStatus.VERIFIED:
                    points.append(pt)
            except Exception as e:  # noqa: BLE001
                logger.debug("标注点读取失败 %s: %s", fn, e)
        return points

    @staticmethod
    def to_training_samples(points: List[AnnotationPoint]) -> List[Dict[str, Any]]:
        """AnnotationPoint → 训练样本字典（provenance 归一，供 buffer 来源隔离）。

        source=human（人工校正/接受）→ real_external；
        source=auto（高置信自动接受）→ self_generated（自产出，需更严格通道）。
        """
        samples: List[Dict[str, Any]] = []
        for pt in points:
            samples.append({
                "point_id": pt.point_id,
                "sample_type": pt.sample_type,
                "label": pt.label,
                "confidence": float(pt.confidence),
                "source": pt.source,
                "attributes": dict(pt.attributes),
                "bbox": list(pt.bbox) if pt.bbox else None,
                "reviewed_by": pt.reviewed_by,
                "provenance": "real_external" if pt.source == "human" else "self_generated",
            })
        return samples


# ── 硬闸门① 人工抽检比例 ──────────────────────────────────────────────

class SamplingGate:
    """按可配置比例确定性抽样，标记需人工真值核对的样本。

    纯函数式、可单测：同 seed + 同输入 → 同抽样结果。
    """

    def __init__(self, ratio: float = 0.20, seed: int = 42,
                 min_sample: int = 1, enabled: bool = True):
        self.ratio = float(ratio)
        self.seed = int(seed)
        self.min_sample = int(min_sample)
        self.enabled = bool(enabled)

    def select(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """返回抽样报告，并就地给每个样本写 sampled_for_review 标记。"""
        n = len(samples)
        if not self.enabled or n == 0:
            for s in samples:
                s["sampled_for_review"] = False
            return {"enabled": self.enabled, "n_total": n, "n_sampled": 0,
                    "ratio_effective": 0.0, "sampled_ids": []}

        k = int(round(self.ratio * n))
        if self.min_sample > 0 and n >= self.min_sample:
            k = max(k, min(self.min_sample, n))
        k = min(k, n)

        rng = random.Random(self.seed)
        order = list(range(n))
        rng.shuffle(order)
        sampled_idx = set(order[:k])
        sampled_ids: List[str] = []
        for i, s in enumerate(samples):
            mark = i in sampled_idx
            s["sampled_for_review"] = mark
            if mark:
                sampled_ids.append(s.get("point_id"))
        return {
            "enabled": True,
            "n_total": n,
            "n_sampled": k,
            "ratio_effective": (k / n) if n else 0.0,
            "sampled_ids": sampled_ids,
        }


# ── 硬闸门② holdout 回归验证 ──────────────────────────────────────────

class HoldoutGate:
    """固定留存集切分 + 回训后指标对比判定（不达标拒绝采纳/回滚）。"""

    def __init__(self, ratio: float = 0.20, seed: int = 42,
                 metric: str = "accuracy", min_improvement: float = 0.0,
                 reject_on_regression: bool = True, enabled: bool = True):
        self.ratio = float(ratio)
        self.seed = int(seed)
        self.metric = metric
        self.min_improvement = float(min_improvement)
        self.reject_on_regression = bool(reject_on_regression)
        self.enabled = bool(enabled)

    def split(self, samples: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """确定性 seed 切分 train / holdout；返回两组样本（原样引用）。"""
        n = len(samples)
        if not self.enabled or n == 0:
            return {"train": list(samples), "holdout": []}
        n_hold = int(round(self.ratio * n))
        n_hold = min(max(n_hold, 0), n)
        rng = random.Random(self.seed)
        order = list(range(n))
        rng.shuffle(order)
        hold_idx = set(order[:n_hold])
        holdout = [samples[i] for i in order[:n_hold]]
        train = [samples[i] for i in order[n_hold:]]
        return {"train": train, "holdout": holdout,
                "holdout_ids": [s.get("point_id") for s in holdout]}

    def judge(self, baseline_metric: float, candidate_metric: float) -> Dict[str, Any]:
        """对比留存集指标；delta >= min_improvement 视为通过，否则拒绝采纳。"""
        if not self.enabled:
            return {"enabled": False, "passed": True, "reason": "holdout 闸门未启用",
                    "metric": self.metric, "baseline": baseline_metric,
                    "candidate": candidate_metric, "delta": 0.0}
        delta = float(candidate_metric) - float(baseline_metric)
        passed = delta >= self.min_improvement if self.reject_on_regression else True
        reason = ("达标：候选相对基线提升/未低于门限" if passed
                  else "回归：候选低于基线门限，拒绝采纳/回滚")
        return {
            "enabled": True,
            "passed": passed,
            "reason": reason,
            "metric": self.metric,
            "baseline": float(baseline_metric),
            "candidate": float(candidate_metric),
            "delta": delta,
            "min_improvement": self.min_improvement,
        }


# ── 其余防偏差闸门（接口未落地）──────────────────────────────────────

def _pending_gate_statuses() -> Dict[str, Dict[str, Any]]:
    """返回未落地闸门的接口登记（本轮不实现，仅占位与立项说明）。"""
    cfg = _load_cfg()
    gates = cfg.get("gates", {}) or {}
    statuses: Dict[str, Dict[str, Any]] = {}
    for name in ("dual_teacher_consistency", "probability_calibration", "source_isolation"):
        g = gates.get(name, {}) or {}
        statuses[name] = {
            "enabled": bool(g.get("enabled", False)),
            "status": g.get("status", "interface_only"),
            "note": g.get("note", ""),
        }
    return statuses


# ── 顶层组装入口 ──────────────────────────────────────────────────────

def load_verified_training_samples() -> Dict[str, Any]:
    """读取 verified 标签 → 抽检闸门标记 → holdout 切分，返回训练侧可消费结构。

    返回:
      {
        "samples": 全部训练样本字典,
        "train": 进入训练的子集,
        "holdout": 固定留存集子集,
        "sampling_report": 闸门①报告,
        "holdout_report": 闸门②切分口径,
        "pending_gates": 未落地闸门状态,
        "stats": 计数汇总,
      }
    """
    cfg = _load_cfg()
    reader = VerifiedLabelReader()
    points = reader.list_verified()
    samples = reader.to_training_samples(points)

    sg_cfg = cfg.get("sampling_gate", {}) or {}
    sampling_gate = SamplingGate(
        ratio=sg_cfg.get("ratio", 0.20),
        seed=sg_cfg.get("seed", 42),
        min_sample=sg_cfg.get("min_sample", 1),
        enabled=sg_cfg.get("enabled", True),
    )
    sampling_report = sampling_gate.select(samples)

    hg_cfg = cfg.get("holdout_gate", {}) or {}
    holdout_gate = HoldoutGate(
        ratio=hg_cfg.get("holdout_ratio", 0.20),
        seed=hg_cfg.get("seed", 42),
        metric=hg_cfg.get("metric", "accuracy"),
        min_improvement=hg_cfg.get("min_improvement", 0.0),
        reject_on_regression=hg_cfg.get("reject_on_regression", True),
        enabled=hg_cfg.get("enabled", True),
    )
    split = holdout_gate.split(samples)

    return {
        "samples": samples,
        "train": split["train"],
        "holdout": split["holdout"],
        "sampling_report": sampling_report,
        "holdout_report": {
            "enabled": holdout_gate.enabled,
            "holdout_ids": split.get("holdout_ids", []),
            "holdout_ratio": holdout_gate.ratio,
            "seed": holdout_gate.seed,
            "metric": holdout_gate.metric,
            "min_improvement": holdout_gate.min_improvement,
        },
        "pending_gates": _pending_gate_statuses(),
        "stats": {
            "n_verified": len(points),
            "n_samples": len(samples),
            "n_train": len(split["train"]),
            "n_holdout": len(split["holdout"]),
        },
    }


def push_to_buffer(buffer: Any, samples: List[Dict[str, Any]]) -> int:
    """把桥接样本写入统一数据缓冲区（复用 WholeBrainDataBuffer.add，不另起缓冲）。

    返回写入成功条数。buffer 缺失/异常时返回 0，不抛断主流程（L8）。
    """
    if buffer is None:
        return 0
    written = 0
    for s in samples:
        try:
            ok = buffer.add(dict(s))
            written += 1 if ok else 0
        except Exception as e:  # noqa: BLE001
            logger.debug("样本写入缓冲区失败 %s: %s", s.get("point_id"), e)
    return written
