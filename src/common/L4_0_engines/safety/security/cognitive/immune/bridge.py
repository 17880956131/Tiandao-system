"""认知免疫桥 — patch_manager ↔ 天矛消毒RNA ↔ 天兵部署 闭环

流程:
  anomaly → PatchManager.generate_patches_from_anomaly()
          → 消毒RNA
          → OffspringHatchery.hatch_and_train(patched_dna)
          → 天兵节点自动部署
          → 抗体指纹存入黑名单 (下次同类攻击自动拦截)
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from common.L3_0_base import BaseSecurityModule
import logging
_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from common.L4_0_engines.safety.security.ai.virus.defense import CognitiveAnomaly


class CognitiveImmuneBridge(BaseSecurityModule):
    def __init__(self):
        self._patch_mgr: Any = None
        self._hatchery: Any = None
        self._antibodies: Dict[str, Dict[str, Any]] = {}
        self._population_memory: Dict[str, Dict[str, Any]] = {}
        self._deployments: List[Dict[str, Any]] = []
        self._callbacks: Dict[str, List[Callable]] = {}

    def _ensure_patch_manager(self):
        if self._patch_mgr is not None:
            return
        try:
            from common.L4_0_engines.infra.patching.patch_manager import (
                PatchManager,
            )
            self._patch_mgr = PatchManager()
        except Exception as e:
            _logger.warning("_ensure_patch_manager 执行失败: %s", e)
            self._patch_mgr = None

    def _ensure_hatchery(self):
        if self._hatchery is not None:
            return
        try:
            from common.L4_0_engines.evolution.variants.offspring_hatchery import (
                OffspringHatchery,
            )
            self._hatchery = OffspringHatchery()
        except Exception as e:
            _logger.warning("_ensure_hatchery 执行失败: %s", e)
            self._hatchery = None

    def generate_antiviral_rna(
        self, anomaly: CognitiveAnomaly,
    ) -> Optional[Dict[str, Any]]:
        self._ensure_patch_manager()
        if self._patch_mgr is None:
            return None

        anomaly_dict = anomaly.to_dict()
        patches = self._patch_mgr.generate_patches_from_anomaly(
            anomaly_dict)

        if not patches:
            return None

        fingerprint = hashlib.sha256(
            json.dumps(anomaly_dict, sort_keys=True).encode()
        ).hexdigest()[:16]

        rna = {
            "fingerprint": fingerprint,
            "origin_attack": anomaly.attack_type,
            "severity": anomaly.severity,
            "patches": patches,
            "timestamp": anomaly.timestamp,
            "status": "ready_for_deployment",
        }

        return rna

    def deploy_to_offspring(
        self, rna: Dict[str, Any],
        base_dna: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._ensure_hatchery()

        result = {
            "rna_fingerprint": rna.get("fingerprint", "unknown"),
            "deployed": False,
            "offspring_id": "",
            "offspring_status": "",
        }

        if self._hatchery is None:
            result["reason"] = "hatchery_unavailable"
            return result

        dna = dict(base_dna) if base_dna else {
            "arch_type": "mlp",
            "layers": [64, 32, 16],
            "activation": "relu",
        }

        patched_dna = self._apply_rna_to_dna(rna, dna)
        if patched_dna is None:
            result["reason"] = "patch_application_failed"
            return result

        try:
            offspring = self._hatchery.hatch_and_train(
                dna=patched_dna,
                training_data=None,
                epochs=1,
            )
            result["deployed"] = True
            result["offspring_id"] = offspring.get(
                "id", offspring.get("name", "?"))
            result["offspring_status"] = offspring.get(
                "status", "hatched")
        except Exception as e:
            result["reason"] = str(e)

        self._deployments.append(result)
        if len(self._deployments) > 100:
            self._deployments = self._deployments[-50:]

        return result

    def _apply_rna_to_dna(
        self, rna: Dict[str, Any], dna: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        patched = dict(dna)
        patches = rna.get("patches", [])
        for p in patches:
            target = p.get("target", p.get("parameter", ""))
            value = p.get("value", p.get("new_value"))
            constraint = p.get("constraint", "")

            if target and value is not None:
                if target in patched:
                    old = patched[target]
                    if (isinstance(old, (int, float))
                            and isinstance(value, (int, float))):
                        patched[target] = old * 0.7 + value * 0.3
                    else:
                        patched[target] = value

            if constraint:
                patched.setdefault("constraints", []).append(constraint)

        return patched

    def memorize_antibody(
        self, fingerprint: str, rna: Dict[str, Any],
        agent_id: Optional[str] = None,
    ):
        self._antibodies[fingerprint] = {
            "attack_type": rna.get("origin_attack", "unknown"),
            "deployments": (
                self._antibodies.get(fingerprint, {}).get(
                    "deployments", 0) + 1
            ),
            "last_seen": time.time(),
        }
        if agent_id is not None:
            self.record_population_sighting(fingerprint, agent_id)

    def record_population_sighting(self, fingerprint: str, agent_id: str):
        """种群级上报：同一攻击指纹被多个Agent看到时聚合传播面。"""
        now = time.time()
        entry = self._population_memory.setdefault(fingerprint, {
            "sightings": 0,
            "agents": set(),
            "first_seen": now,
            "last_seen": now,
        })
        entry["sightings"] += 1
        entry["agents"].add(agent_id)
        entry["last_seen"] = now

    def _population_concern(self, agent_count: int) -> str:
        if agent_count >= 3:
            return "critical"
        if agent_count == 2:
            return "high"
        if agent_count == 1:
            return "medium"
        return "none"

    def _build_population_stats(self, fingerprint: str) -> Dict[str, Any]:
        entry = self._population_memory.get(fingerprint)
        if entry is None:
            return {
                "fingerprint": fingerprint,
                "sightings": 0,
                "agent_count": 0,
                "concern_level": "none",
            }
        agent_count = len(entry["agents"])
        return {
            "fingerprint": fingerprint,
            "sightings": entry["sightings"],
            "agent_count": agent_count,
            "concern_level": self._population_concern(agent_count),
        }

    def get_population_memory(
        self, fingerprint: Optional[str] = None,
    ) -> Any:
        if fingerprint is not None:
            return self._build_population_stats(fingerprint)
        return {
            fp: self._build_population_stats(fp)
            for fp in self._population_memory.keys()
        }

    def inoculate_progeny(
        self, rna: Dict[str, Any], agents: List[str],
    ) -> Dict[str, Any]:
        """种群级重投放：将消毒RNA批量部署给同种群内多个Agent。"""
        results: List[Dict[str, Any]] = []
        for agent_id in agents:
            dep = self.deploy_to_offspring(rna)
            dep["agent_id"] = agent_id
            results.append(dep)
        return {
            "target_agents": len(agents),
            "deployed_count": sum(
                1 for r in results if r.get("deployed")),
            "results": results,
        }

    def is_known_attack(self, anomaly_fingerprint: str) -> bool:
        return anomaly_fingerprint in self._antibodies

    def on_anomaly_detected(self, callback: Callable):
        self._callbacks.setdefault("anomaly", []).append(callback)

    def trigger_full_immune_response(
        self, anomaly: CognitiveAnomaly,
        base_dna: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        anom_dict = anomaly.to_dict()
        fp = hashlib.sha256(
            json.dumps(anom_dict, sort_keys=True).encode()
        ).hexdigest()[:16]

        if self.is_known_attack(fp):
            return {
                "status": "known_attack_auto_blocked",
                "fingerprint": fp,
                "antibody": self._antibodies[fp],
                "action": "auto_quarantine",
            }

        rna = self.generate_antiviral_rna(anomaly)
        if rna is None:
            return {"status": "rna_generation_failed", "fingerprint": fp}

        deployment = self.deploy_to_offspring(rna, base_dna=base_dna)
        self.memorize_antibody(fp, rna)

        for cb in self._callbacks.get("anomaly", []):
            try:
                cb(anomaly, rna, deployment)
            except Exception as e:
                _logger.warning("trigger_full_immune_response 执行失败: %s", e)

        return {
            "status": "immune_response_deployed",
            "fingerprint": fp,
            "rna_patch_count": len(rna.get("patches", [])),
            "deployment": deployment,
        }

    def get_immune_stats(self) -> Dict[str, Any]:
        return {
            "antibodies_count": len(self._antibodies),
            "deployments_count": len(self._deployments),
            "known_attack_types": list(set(
                a.get("attack_type", "?")
                for a in self._antibodies.values()
            )),
            "recent_deployments": self._deployments[-5:],
        }


__all__ = ["CognitiveImmuneBridge"]
