"""应急响应流程 — 检测→隔离→分析→补丁→部署→恢复"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from common.L3_0_base import BaseSecurityModule

if TYPE_CHECKING:
    from common.L4_0_engines.safety.security.ai.virus.defense import (
        AIVirusDefenseOrchestrator,
        CognitiveAnomaly,
    )

logger = logging.getLogger(__name__)


class EmergencyResponsePipeline(BaseSecurityModule):
    STAGES = [
        "detect", "isolate", "analyze",
        "patch_generate", "patch_deploy", "recover",
    ]

    def __init__(self, orchestrator: AIVirusDefenseOrchestrator):
        super().__init__(name="tianmao_response_pipeline")
        self.orchestrator = orchestrator
        self._responses: List[Dict[str, Any]] = []
        self._response_count = 0

    def execute(self,
                anomaly: CognitiveAnomaly,
                offspring_name: str,
                requester_id: str,
                shield: Any, prison: Any, spear: Any,
                auto_patches: Optional[List[Dict[str, Any]]] = None,
                checkpoint_dir: str = path_canon.canonicalize("data/checkpoints"),
                target_dir: str = None
                ) -> Dict[str, Any]:
        self._response_count += 1
        t0 = time.time()
        stages: Dict[str, Dict[str, Any]] = {}

        stages["detect"] = {
            "anomaly": anomaly.to_dict(),
            "frozen": self.orchestrator.anomaly_detector.frozen,
        }

        stages["isolate"] = {
            "offspring_jailed": prison.isolate_offspring(
                offspring_name, "exports",
                anomaly.attack_type).get("isolated", False),
            "requester_tracked": prison.track_requester(
                requester_id, anomaly.attack_type).get("banned", False),
        }

        stages["analyze"] = {
            "attack_vector": anomaly.attack_type,
            "severity": anomaly.severity,
            "evidence": anomaly.evidence,
            "cognitive_state": {
                "energy": anomaly.energy,
                "entropy": anomaly.entropy,
                "attention": anomaly.attention,
            },
        }

        patches = auto_patches or []
        rna_patches = []
        for p in patches:
            rna_patches.append({
                "type": p.get("type", "filter_rule"),
                "name": p.get("name", f"rna_{len(rna_patches)}"),
                "target": p.get("target", "input_filter"),
                "rule": p.get("value", p.get("rule", "")),
                "source": anomaly.attack_type,
            })

        if not rna_patches:
            rna_patches.append({
                "type": "threshold_adapt",
                "name": f"auto_shield_{anomaly.attack_type}",
                "target": "entropy_threshold",
                "rule": (
                    f"lower_from_{anomaly.evidence.get('threshold', 0.9)}"
                    f"_to_{max(0.3, anomaly.entropy - 0.1):.2f}"
                ),
                "source": anomaly.attack_type,
            })

        stages["patch_generate"] = {
            "patches_count": len(rna_patches),
            "patches": rna_patches,
        }

        shield._blocked_patterns.append(
            f"anomaly:{anomaly.attack_type}:auto_block")
        stages["patch_deploy"] = {
            "deployed": True,
            "targets": ["shield._blocked_patterns"],
            "new_rules": 1,
        }

        stages["recover"] = {
            "rolled_back": shield.disaster_recovery(checkpoint_dir, target_dir),
            "checkpoint_dir": checkpoint_dir,
            "target_dir": target_dir,
        }

        record = {
            "response_id": self._response_count,
            "stages": stages,
            "duration_ms": round((time.time() - t0) * 1000, 2),
            "outcome": (
                "recovered" if stages["recover"]["rolled_back"]
                else "quarantined"
            ),
        }
        self._responses.append(record)
        if len(self._responses) > 50:
            self._responses = self._responses[-25:]

        logger.info(
            "emergency response #%d: %s → %s (%.0fms)",
            self._response_count, anomaly.attack_type,
            record["outcome"], record["duration_ms"],
        )

        return record

    def get_response_report(self) -> Dict[str, Any]:
        return {
            "total_responses": self._response_count,
            "recent": self._responses[-3:],
        }


__all__ = ["EmergencyResponsePipeline"]

