# -*- coding: utf-8 -*-
"""[P1052-同构验证批] 智命"权重星球 planet()"的天道同构实现（描述性聚合，非训练/非 RL）。

同构而非照搬：智命依赖 Live2D 的 expression/gesture/mood 与 trajectory_db，天道无这些字段，
按真实数据流映射（见 field_mapping 文档）：
  - 轨迹 embedding → 真实 wav 的确定性 80 维均值 log-mel（共享 AudioEncoder，L2 归一化）；
  - expression → 真实情绪类（目录名标签）；behavior → 预测器真实预测类；mood → 真实对错；
  - 地层 → 确定性流 step 的固定切片（真实台账按处理顺序，非伪造墙钟）；衰减同 weight_at 形态；
  - conflict → 相邻地层中声学高度相似（cosine≥阈值）却被预测成不同类的具体样本对。

边界（规则 Q/R/W）：共享 AudioEncoder 由调用方创建一次注入（错型/None→TypeError），本模块不
new；无 torch 可训练参数、无优化器/backward/torch.save，故无 .nshard；无 randn/合成/缓存回放。
描述性聚合最高只到活性链"活着"，是否"有效"由本模块的下游绑定实测决定，不自我感动。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT  # noqa: E402
from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L3_0_base.loop.predict_act_verify import PredictActVerifyLoop  # noqa: E402
from common.L4_1_models.sensory.variants.audio_models import AudioEncoder  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402


def _js_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    """Jensen-Shannon 散度（同智命 _distribution_divergence：KL 仅取双方正支撑，自然对数）。"""
    p = p / (p.sum() or 1.0)
    q = q / (q.sum() or 1.0)
    m = (p + q) / 2.0

    def kl(a: torch.Tensor, b: torch.Tensor) -> float:
        mask = (a > 0) & (b > 0)
        return float((a[mask] * torch.log(a[mask] / b[mask])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _shannon_entropy(probs: torch.Tensor) -> float:
    mask = probs > 0
    return float(-(probs[mask] * torch.log(probs[mask])).sum())


def _pearson(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 2:
        return None
    xt = torch.tensor(x, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    if float(xt.std()) == 0.0 or float(yt.std()) == 0.0:
        return None
    return float(torch.corrcoef(torch.stack([xt, yt]))[0, 1])


class WeightPlanet:
    """智命 planet() 的天道同构聚合器（真实六情绪流，无训练权重）。"""

    def __init__(self, audio_encoder: AudioEncoder, config_name: str = "weight_planet") -> None:
        if not isinstance(audio_encoder, AudioEncoder):
            raise TypeError("WeightPlanet 需要注入 AudioEncoder 实例，禁止内部自建或传 None")
        self.audio_encoder = audio_encoder
        self.config_name = config_name

    # ---------- 真实数据装载 ----------
    def _load_stream(self) -> Dict[str, Any]:
        wp = load_yaml_config(self.config_name)["wp"]
        # 复用 PAV 闭环的真实数据汇集与确定性特征（同一 encoder 实例，不重复实例化）
        pav = PredictActVerifyLoop(self.audio_encoder, config_name=wp["source_config"])
        paths, labels, src_cfg = pav._gather()
        n = len(paths)
        seed = int(src_cfg["seed"])
        n_frames = int(src_cfg["n_frames"])
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()

        # 读取真实台账（核对前预测 + 核对结果），逐 step 对齐
        ledger = Path(PROJECT_ROOT) / path_canon.canonicalize(src_cfg["ledger_path"])
        pred_by_step: Dict[int, int] = {}
        hit_by_step: Dict[int, bool] = {}
        with open(ledger, "r", encoding="utf-8") as fh:
            for line in fh:
                e = json.loads(line)
                if e["phase"] == "predict":
                    pred_by_step[int(e["step"])] = int(e["predicted"])
                elif e["phase"] == "verify":
                    hit_by_step[int(e["step"])] = bool(e["hit"])
        if len(pred_by_step) != n:
            raise RuntimeError("台账步数与真实数据不一致，禁止用重算结果替代真实台账")

        # 同一次运行内的特征记忆（真实确定性计算，非加载陈旧缓存）
        feat_cache: Dict[str, torch.Tensor] = {}

        def embedding(idx: int) -> torch.Tensor:
            fp = paths[idx]
            if fp.name not in feat_cache:
                v = pav._feature(fp, n_frames)
                feat_cache[fp.name] = v / (v.norm() or 1.0)   # L2 归一化（同智命）
            return feat_cache[fp.name]

        # 对齐校验：台账真实标签必须与确定性排列的目录名标签一致
        stream = []
        for step, idx in enumerate(perm):
            truth = int(labels[idx])
            if bool(hit_by_step[step]) != (pred_by_step[step] == truth):
                raise RuntimeError("台账 hit 与真实标签矛盾，数据不可信")
            stream.append({
                "step": step,
                "file": paths[idx].name,
                "vec": embedding(idx),
                "true": truth,
                "pred": pred_by_step[step],
                "hit": hit_by_step[step],
            })
        return {"stream": stream, "wp": wp}

    # ---------- 地层构建 ----------
    @staticmethod
    def _strata(stream: List[Dict[str, Any]], wp: Dict[str, Any]) -> List[Dict[str, Any]]:
        size = int(wp["stratum_size"])
        base = float(wp["weight_base"])
        span = float(wp["weight_span"])
        tau = float(wp["tau_strata"])
        n_classes = int(wp["n_classes"])
        total_strata = math.ceil(len(stream) / size)

        strata = []
        for si in range(total_strata):
            seg = stream[si * size:(si + 1) * size]
            age = (total_strata - 1) - si
            weight = round(base + span * math.exp(-age / max(tau, 0.01)), 4)
            centroid = torch.stack([r["vec"] for r in seg]).mean(dim=0)
            centroid = centroid / (centroid.norm() or 1.0)
            expr = torch.bincount(torch.tensor([r["true"] for r in seg]), minlength=n_classes).float()
            behav = torch.bincount(torch.tensor([r["pred"] for r in seg]), minlength=n_classes).float()
            mood = torch.bincount(
                torch.tensor([0 if r["hit"] else 1 for r in seg]), minlength=2
            ).float()
            strata.append({
                "index": si, "samples": len(seg), "weight": weight, "centroid": centroid,
                "expr": expr, "behav": behav, "mood": mood,
                "acc": sum(1 for r in seg if r["hit"]) / len(seg),
            })
        return strata

    @staticmethod
    def _boundaries(strata: List[Dict[str, Any]], n_classes: int) -> List[Dict[str, Any]]:
        out = []
        for a, b in zip(strata, strata[1:]):
            cos_dist = 1.0 - float(torch.dot(a["centroid"], b["centroid"]))
            out.append({
                "from": a["index"], "to": b["index"],
                "cognitive_gradient": round(cos_dist, 4),
                "behavior_js": round(_js_divergence(a["behav"], b["behav"]), 4),
                "mood_js": round(_js_divergence(a["mood"], b["mood"]), 4),
            })
        return out

    # ---------- 冲突：相似输入、不同预测 ----------
    @staticmethod
    def _conflicts(strata: List[Dict[str, Any]], stream: List[Dict[str, Any]],
                   size: int, threshold: float) -> Dict[str, Any]:
        found, compared = [], 0
        for a, b in zip(strata, strata[1:]):
            seg_a = stream[a["index"] * size:(a["index"] + 1) * size]
            seg_b = stream[b["index"] * size:(b["index"] + 1) * size]
            for ra in seg_a:
                for rb in seg_b:
                    compared += 1
                    if ra["pred"] == rb["pred"]:
                        continue
                    sim = float(torch.dot(ra["vec"], rb["vec"]))
                    if sim >= threshold:
                        found.append({
                            "similarity": round(sim, 4),
                            "step_a": ra["step"], "step_b": rb["step"],
                            "file_a": ra["file"], "file_b": rb["file"],
                            "pred_a": ra["pred"], "pred_b": rb["pred"],
                            "true_a": ra["true"], "true_b": rb["true"],
                            "same_true": ra["true"] == rb["true"],
                            "has_error": (not ra["hit"]) or (not rb["hit"]),
                        })
        found.sort(key=lambda x: -x["similarity"])
        return {
            "pairs": compared,
            "conflict_count": len(found),
            "rate": round(len(found) / compared, 4) if compared else 0.0,
            "threshold": threshold,
            "conflicts": found,
        }

    # ---------- 主入口 ----------
    def planet(self) -> Dict[str, Any]:
        data = self._load_stream()
        stream, wp = data["stream"], data["wp"]
        n_classes = int(wp["n_classes"])
        strata = self._strata(stream, wp)
        boundaries = self._boundaries(strata, n_classes)
        conflict = self._conflicts(
            strata, stream, int(wp["stratum_size"]), float(wp["conflict_similarity_threshold"])
        )

        total = len(stream)
        # 加权质心：share = weight*samples/total，求和后 L2 归一化（同智命）
        acc_centroid = torch.zeros_like(stream[0]["vec"])
        blend_expr = torch.zeros(n_classes)
        blend_behav = torch.zeros(n_classes)
        blend_mood = torch.zeros(2)
        for s in strata:
            share = s["weight"] * s["samples"] / total
            acc_centroid = acc_centroid + s["centroid"] * share
            blend_expr = blend_expr + s["expr"] * share
            blend_behav = blend_behav + s["behav"] * share
            blend_mood = blend_mood + s["mood"] * share
        acc_centroid = acc_centroid / (acc_centroid.norm() or 1.0)
        pe = blend_expr / (blend_expr.sum() or 1.0)
        pb = blend_behav / (blend_behav.sum() or 1.0)
        pm = blend_mood / (blend_mood.sum() or 1.0)

        gradients = [b["cognitive_gradient"] for b in boundaries]
        drift = round(float(torch.tensor(gradients).mean()), 4) if gradients else 0.0
        per_stratum_entropy = [
            round(_shannon_entropy(s["expr"] / (s["expr"].sum() or 1.0)), 4) for s in strata
        ]

        result = {
            "layers": len(strata),
            "samples": total,
            "weights": [s["weight"] for s in strata],
            "centroid_preview": [round(float(x), 4) for x in acc_centroid[:8]],
            "centroid_dims": int(acc_centroid.shape[0]),
            "expressions": [round(float(x), 4) for x in pe],
            "behaviors": [round(float(x), 4) for x in pb],
            "moods": [round(float(x), 4) for x in pm],
            "drift_index": drift,
            "expression_entropy": round(_shannon_entropy(pe), 4),
            "per_stratum_expression_entropy": per_stratum_entropy,
            "boundaries": boundaries,
            "conflict": conflict,
            "stratum_accuracy": [round(s["acc"], 4) for s in strata],
        }
        result["effectiveness"] = self._effectiveness(strata, boundaries, conflict)
        return result

    # ---------- 有效性绑定（区分"算出数"与"有效"）----------
    @staticmethod
    def _effectiveness(strata: List[Dict[str, Any]], boundaries: List[Dict[str, Any]],
                       conflict: Dict[str, Any]) -> Dict[str, Any]:
        # drift 绑定：边界梯度 g_i 是否对应"下一地层"准确率 acc_{i+1} 的下降
        g = [b["cognitive_gradient"] for b in boundaries]
        next_acc = [strata[b["to"]]["acc"] for b in boundaries]
        next_err = [1.0 - a for a in next_acc]
        corr = _pearson(g, next_err)

        # conflict 绑定：定位到的冲突是否为真实可纠正错误（同真标签且至少一个预测错）
        confs = conflict["conflicts"]
        n = len(confs)
        same_true = sum(1 for c in confs if c["same_true"])
        has_error = sum(1 for c in confs if c["has_error"])
        correctable = sum(1 for c in confs if c["same_true"] and c["has_error"])

        # 活性链定级：描述性聚合，无下游消费者；最多"活着(L5)"，不构成"有效(L6)"
        activity_level = "L5-活着"
        return {
            "drift_error_correlation": None if corr is None else round(corr, 4),
            "drift_n_boundaries": len(boundaries),
            "conflict_total": n,
            "conflict_same_true_label": same_true,
            "conflict_with_real_error": has_error,
            "conflict_correctable": correctable,
            "activity_level": activity_level,
            "is_effective": False,
            "reason": "描述性聚合且无下游消费者；drift/conflict 仅在本批小样本上做诊断绑定，"
                      "未触发任何真实干预或任务指标改善，故不构成活性链 L6-有效。",
        }
