# -*- coding: utf-8 -*-
"""
Gödel Agent — 自省模块 (Self-Inspection)

论文 §3 定义: self_inspect 读取并分析智能体当前算法 (π_t, I_t)
"""
from common.L3_0_base import BaseModule
import sys
import os
import time
import hashlib
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import logging
_logger = logging.getLogger(__name__)

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError as e:
    _logger.debug("inspector 执行失败: %s", e)
    PROJECT_ROOT = Path(__file__).resolve().parents[6]

from common.L1_0_definitions.types.godel.agent_types import AgentSnapshot


class GödelSelfInspector(BaseModule):
    """
    self_inspect: 读取并分析智能体当前代码、架构、权重、历史

    论文 §3 定义: "self_inspect: Introspect and read the agent's current
    algorithm (π_t, I_t)"
    """

    def __init__(self, orchestrator_ref: Any = None):
        self._orch = orchestrator_ref
        self._code_cache: Dict[str, str] = {}
        self._inspection_log: List[Dict[str, Any]] = []

    def inspect_code(self) -> Dict[str, Any]:
        """读取自身关键模块的源代码（非执行，仅阅读），计算hash"""
        files_to_inspect = [
            "src/common/L4_0_engines/evolution/self_evolving/self/evolving/system.py",
            "src/common/L4_0_engines/research/godel/agent/orchestrator.py",
            "src/common/L4_1_models/hilbert/consciousness_space.py",
        ]

        code_snapshots = {}
        for f in files_to_inspect:
            path = PROJECT_ROOT / f
            if path.exists():
                try:
                    content = path.read_text(encoding="utf-8")
                    code_snapshots[f] = {
                        "lines": len(content.splitlines()),
                        "hash": hashlib.md5(content.encode()).hexdigest()[:16],
                        "size_kb": len(content.encode()) / 1024,
                    }
                except Exception as e:
                    code_snapshots[f] = {"error": str(e)}

        return code_snapshots

    def inspect_architecture(self) -> Dict[str, Any]:
        """分析当前模型架构（层数、维度、参数）"""
        result = {}
        if self._orch is None or not hasattr(self._orch, "model") or self._orch.model is None:
            return {"status": "no_model"}

        model = self._orch.model

        try:
            total_params = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            result["total_params"] = total_params
            result["trainable_params"] = trainable
        except Exception as e:
            _logger.warning("inspect_architecture 执行失败: %s", e)

        try:
            layers_info = {}
            for name, module in model.named_modules():
                if "." not in name and name:
                    param_count = sum(p.numel() for p in module.parameters())
                    layers_info[name] = {
                        "type": type(module).__name__,
                        "params": param_count,
                    }
            result["layers"] = layers_info
        except Exception as e:
            _logger.warning("inspect_architecture 执行失败: %s", e)

        try:
            result["hardware"] = {
                "cpu_cores": getattr(self._orch.hardware, "cpu_cores", None),
                "gpu_type": getattr(self._orch.hardware, "gpu_type", None),
                "gpu_memory": getattr(self._orch.hardware, "gpu_memory_gb", None),
            }
        except Exception as e:
            _logger.warning("inspect_architecture 执行失败: %s", e)

        return result

    def inspect_weights(self) -> Dict[str, Any]:
        """检查权重健康（梯度消失/爆炸、零参数、NaN、各层方差）"""
        if self._orch is None or not hasattr(self._orch, "model") or self._orch.model is None:
            return {"status": "no_model"}

        model = self._orch.model
        stats = {
            "total_params": 0,
            "zero_params": 0,
            "nan_params": 0,
            "mean_abs": 0.0,
            "max_val": 0.0,
            "min_val": 0.0,
            "layers": {},
        }

        try:
            all_vals = []
            for name, param in model.named_parameters():
                arr = param.detach().cpu().numpy()
                stats["total_params"] += arr.size
                stats["zero_params"] += int((np.abs(arr) < 1e-8).sum())
                stats["nan_params"] += int(np.isnan(arr).sum())
                all_vals.append(arr.flatten())

                layer_key = name.split(".")[0]
                if layer_key not in stats["layers"]:
                    stats["layers"][layer_key] = {"mean": 0.0, "std": 0.0, "count": 0}
                stats["layers"][layer_key]["mean"] += float(np.abs(arr).mean())
                stats["layers"][layer_key]["std"] += float(arr.std())
                stats["layers"][layer_key]["count"] += 1

            for k in stats["layers"]:
                stats["layers"][k]["mean"] /= max(stats["layers"][k]["count"], 1)
                stats["layers"][k]["std"] /= max(stats["layers"][k]["count"], 1)

            if all_vals:
                all_cat = np.concatenate(all_vals)
                stats["mean_abs"] = float(np.abs(all_cat).mean())
                stats["max_val"] = float(all_cat.max())
                stats["min_val"] = float(all_cat.min())
        except Exception as e:
            stats["error"] = str(e)

        zero_ratio = stats["zero_params"] / max(stats["total_params"], 1)
        nan_ratio = stats["nan_params"] / max(stats["total_params"], 1)
        health = max(0.0, 100.0 - zero_ratio * 200 - nan_ratio * 500)
        if stats["mean_abs"] > 5.0:
            health -= (stats["mean_abs"] - 5.0) * 10
        stats["health_score"] = max(0.0, min(100.0, health))

        return stats

    def snapshot(self, recent_losses: List[float]) -> AgentSnapshot:
        """生成当前智能体的完整状态快照"""
        snap = AgentSnapshot()

        snap.code_hash = hashlib.md5(
            (str(self.inspect_code())).encode()
        ).hexdigest()[:16]
        snap.architecture = self.inspect_architecture()
        snap.weight_stats = self.inspect_weights()

        if self._orch is not None:
            try:
                opt = getattr(self._orch, "_last_optimizer", None)
                if opt is not None:
                    snap.optimizer_type = type(opt).__name__
                    for pg in opt.param_groups:
                        snap.learning_rate = pg.get("lr", 0.0)
                        break
            except Exception as e:
                _logger.warning("snapshot 执行失败: %s", e)

            if hasattr(self._orch, "H") and self._orch.H is not None:
                try:
                    snap.hilbert_entropy = float(self._orch.H.entropy())
                    snap.born_concepts = dict(self._orch.H.born_probabilities())
                except Exception as e:
                    _logger.warning("snapshot 执行失败: %s", e)

            if hasattr(self._orch, "bridge") and self._orch.bridge is not None:
                try:
                    snap.coherence_score = float(getattr(self._orch.bridge, "coherence", 0.0))
                except Exception as e:
                    _logger.warning("snapshot 执行失败: %s", e)

            if hasattr(self._orch, "vision_model") and self._orch.vision_model is not None:
                try:
                    from common.L4_1_models.vision.generative.vision.encoder import GenerativeVisionEncoder
                    dummy = np.random.rand(64, 64, 3).astype(np.float32)
                    score = self._orch.vision_model.compute_understanding_score(dummy)
                    snap.understanding_score = float(score.get("understanding_score", 0.0))
                except Exception as e:
                    _logger.warning("snapshot 执行失败: %s", e)

            snap.step_count = getattr(self._orch, "replay", None) and getattr(self._orch.replay, "current_step", 0) or 0

        snap.recent_losses = list(recent_losses)[-20:]
        snap.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        self._inspection_log.append({
            "timestamp": snap.timestamp,
            "step": snap.step_count,
            "loss": snap.recent_losses[-1] if snap.recent_losses else None,
            "entropy": snap.hilbert_entropy,
        })

        return snap
