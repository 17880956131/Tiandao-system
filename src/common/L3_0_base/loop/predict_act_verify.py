# -*- coding: utf-8 -*-
"""[P1052-闭环能力批] predict-act-verify 闭环引擎（generate-act-verify，非 RL）。

范式（严格三阶段，不硬贴 RL 标签）：
  1. 猜 predict：仅基于真实 wav 的确定性 80 维均值 log-mel，给出具体可证伪的情绪类
     （含距离裕度），并在核对前落盘台账；
  2. 执行 act：真实文件 I/O——把核对前预测追加并 flush 到 JSONL（不允许模拟）；
  3. 核对 verify：独立信源=目录名真实标签（元数据通道，与声学路径独立，禁止自证）；
     差异作为反馈，更新最近质心（prototype）状态。

边界（规则 Q / P145）：
  - 共享 AudioEncoder 由调用方创建一次并注入（类型不符/None 即 TypeError），仅用其确定性
    _waveform_to_mel，本模块不 new、不重复实例化；
  - 本引擎无 torch 可训练参数、无优化器/backward/torch.save，故不需要 weight_save_contract
    （如实说明，不硬造可训练模块）；质心为运行时状态；
  - 无 randn/合成/缓存回放；真实标签全部由目录名派生。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT  # noqa: E402
from common.L3_0_base.config.config_router import load_yaml_config  # noqa: E402
from common.L4_1_models.sensory.variants.audio_models import AudioEncoder  # noqa: E402
from common.L5_0_core.path_canon import path_canon  # noqa: E402


class PrototypePredictor:
    """最近质心分类器（无 torch 参数，运行时质心，验证反馈驱动更新）。"""

    def __init__(self) -> None:
        self._sum: Dict[int, torch.Tensor] = {}
        self._count: Dict[int, int] = {}

    def ready_centroids(self) -> int:
        return len(self._sum)

    def predict(self, feat: torch.Tensor) -> Dict[str, Any]:
        if not self._sum:
            # 冷启动：尚无质心，确定性默认（如实标记，计入命中率）
            return {"pred": 0, "margin": 0.0, "cold": True}
        classes = sorted(self._sum)
        dists = torch.stack([(feat - self._sum[c] / self._count[c]).pow(2).sum() for c in classes])
        order = torch.argsort(dists)
        i1 = int(order[0])
        pred = classes[i1]
        if len(classes) > 1:
            i2 = int(order[1])
            margin = float(dists[i2] - dists[i1])   # 正=最近与次近的间隔
        else:
            margin = 0.0
        return {"pred": pred, "margin": margin, "cold": len(classes) < 2}

    def update(self, feat: torch.Tensor, label: int) -> None:
        if label in self._sum:
            self._sum[label] = self._sum[label] + feat
            self._count[label] += 1
        else:
            self._sum[label] = feat.clone()
            self._count[label] = 1


class PredictActVerifyLoop:
    """generate-act-verify 闭环（真实人声六情绪池）。"""

    def __init__(self, audio_encoder: AudioEncoder, config_name: str = "predict_act_verify") -> None:
        if not isinstance(audio_encoder, AudioEncoder):
            raise TypeError(
                "PredictActVerifyLoop 需要注入 AudioEncoder 实例，禁止内部自建或传 None"
            )
        self.audio_encoder = audio_encoder
        self.config_name = config_name

    def _feature(self, fp: Path, n_frames: int) -> torch.Tensor:
        from scipy.io import wavfile

        _, raw = wavfile.read(str(fp))
        if raw.dtype == np.int16:
            wav = raw.astype("float32") / 32768.0
        else:
            wav = raw.astype("float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        mel = self.audio_encoder._waveform_to_mel(wav)
        if mel.size(1) < n_frames:
            mel = torch.nn.functional.pad(mel, (0, n_frames - mel.size(1)))
        else:
            mel = mel[:, :n_frames]
        return mel.mean(dim=1)                    # (80,) 均值 log-mel

    def _gather(self) -> Tuple[List[Path], List[int], Dict[str, Any]]:
        cfg = load_yaml_config(self.config_name)["pav"]
        pool = cfg["audio_pool"]
        canon = path_canon.canonicalize(pool["root"])
        root = Path(PROJECT_ROOT) / canon
        folder_map: Dict[str, int] = pool["folders"]
        paths, labels = [], []
        for folder, y in folder_map.items():
            for fp in sorted((root / folder).glob(pool["glob"])):
                paths.append(fp)
                labels.append(int(y))
        if not paths:
            raise RuntimeError("真实音频池为空，禁止合成占位")
        return paths, labels, cfg

    def run(self) -> Dict[str, Any]:
        paths, true_labels, cfg = self._gather()
        n = len(paths)
        seed = int(cfg["seed"])
        n_frames = int(cfg["n_frames"])

        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g).tolist()

        ledger_rel = path_canon.canonicalize(cfg["ledger_path"])
        ledger = Path(PROJECT_ROOT) / ledger_rel
        ledger.parent.mkdir(parents=True, exist_ok=True)

        predictor = PrototypePredictor()
        records: List[Dict[str, Any]] = []
        with open(ledger, "w", encoding="utf-8") as fh:
            for order_i, idx in enumerate(perm):
                fp = paths[idx]
                feat = self._feature(fp, n_frames)

                # 1) 猜：具体可证伪预测（此时不读真实标签）
                p = predictor.predict(feat)
                pre = {
                    "step": order_i,
                    "predicted": p["pred"],
                    "margin": p["margin"],
                    "cold": p["cold"],
                    "ts": round(time.time(), 4),
                }
                # 2) 执行：核对前真实落盘并 flush
                fh.write(json.dumps({"phase": "predict", **pre}, ensure_ascii=False) + "\n")
                fh.flush()

                # 3) 核对：独立目录名标签（非声学来源）
                truth = int(true_labels[idx])
                hit = bool(p["pred"] == truth)
                predictor.update(feat, truth)       # 反馈：用核对后的真实标签更新质心

                rec = {**pre, "true": truth, "hit": hit, "file": fp.name}
                records.append(rec)
                fh.write(json.dumps(
                    {"phase": "verify", "step": order_i, "true": truth, "hit": hit},
                    ensure_ascii=False) + "\n")
                fh.flush()

        return {"records": records, "ledger": str(ledger), "summary": self._summarize(records)}

    @staticmethod
    def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(records)
        hits = sum(1 for r in records if r["hit"])
        pred_classes = sorted({r["predicted"] for r in records})
        pred_dist = torch.bincount(
            torch.tensor([r["predicted"] for r in records]), minlength=6
        ).tolist()
        margins = torch.tensor([r["margin"] for r in records], dtype=torch.float32)
        # 常数多数类基线：在该流上预测恒定最频真实类的命中率
        true_t = torch.tensor([r["true"] for r in records])
        majority = int(torch.bincount(true_t, minlength=6).argmax())
        baseline_acc = float((true_t == majority).float().mean())

        def window(lo: int, hi: int) -> float:
            seg = records[lo:hi]
            return sum(1 for r in seg if r["hit"]) / len(seg)

        w = 60
        return {
            "n": n,
            "hits": hits,
            "misses": n - hits,
            "hit_rate": hits / n,
            "window_hit_rates": {
                f"first_{w}": window(0, w),
                "middle": window(w, n - w),
                f"last_{w}": window(n - w, n),
            },
            "predicted_classes_used": pred_classes,
            "prediction_class_distribution": pred_dist,
            "margin_mean": float(margins.mean()),
            "margin_variance": float(margins.var()),
            "constant_majority_baseline_acc": baseline_acc,
            "chance_acc": 1.0 / 6,
            "beats_baseline": (hits / n) > baseline_acc,
        }
