import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import resolve as _resolve_path
from common.L1_0_definitions.types.modeling.concept_hardening_types import HardeningLevel

logger = logging.getLogger(__name__)


from common.L3_0_base import BaseModule

HARDENING_THRESHOLD_ABSOLUTE = 100
HARDENING_THRESHOLD_ATTENTION = 50.0
HARDENING_CONVERGENCE_EMA = 15
STABILIZING_THRESHOLD = 25
DECAY_AFTER_SECONDS = 86400
DECAY_AFTER_HARDENED_SECONDS = 604800
DECAY_RATE_PER_DAY = 0.95
DECAY_CRITICAL_THRESHOLD = 0.10
MAX_CONCEPTS = 5000


@dataclass
class HardenedConcept:
    name: str
    level: HardeningLevel = HardeningLevel.VOLATILE
    activation_count: int = 0
    cumulative_attention: float = 0.0
    first_activated: float = 0.0
    last_activated: float = 0.0
    hardened_at: Optional[float] = None
    ema_factor: float = 0.90
    prototype_vector: Optional[np.ndarray] = None
    prototype_stability: float = 0.0
    related_concepts: Set[str] = field(default_factory=set)
    decay_streak: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "level": self.level.value,
            "activation_count": self.activation_count,
            "cumulative_attention": round(self.cumulative_attention, 2),
            "first_activated": self.first_activated,
            "last_activated": self.last_activated,
            "hardened_at": self.hardened_at,
            "ema_factor": self.ema_factor,
            "prototype_stability": round(self.prototype_stability, 4),
            "related_count": len(self.related_concepts),
            "decay_streak": self.decay_streak,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardenedConcept":
        hc = cls(
            name=data["name"],
            level=HardeningLevel(data["level"]),
            activation_count=data["activation_count"],
            cumulative_attention=data.get("cumulative_attention", 0.0),
            first_activated=data.get("first_activated", 0.0),
            last_activated=data.get("last_activated", 0.0),
            hardened_at=data.get("hardened_at"),
            ema_factor=data.get("ema_factor", 0.90),
            prototype_stability=data.get("prototype_stability", 0.0),
            decay_streak=data.get("decay_streak", 0),
        )
        if "prototype_vector" in data and data["prototype_vector"] is not None:
            hc.prototype_vector = np.array(data["prototype_vector"])
        return hc


class ConceptActivationCounter(BaseModule):
    def __init__(self, hardened_threshold: int = HARDENING_THRESHOLD_ABSOLUTE,
                 attention_threshold: float = HARDENING_THRESHOLD_ATTENTION,
                 stabilizing_threshold: int = STABILIZING_THRESHOLD):
        self.hardened_threshold = hardened_threshold
        self.attention_threshold = attention_threshold
        self.stabilizing_threshold = stabilizing_threshold
        self._concepts: Dict[str, HardenedConcept] = {}
        self._lock = threading.RLock()
        self._total_activations: int = 0
        self._hardened_snapshot_counter: int = 0

    def record(self, name: str, attention_weight: float = 0.5) -> None:
        now = time.time()
        with self._lock:
            if name not in self._concepts:
                if len(self._concepts) >= MAX_CONCEPTS:
                    self._evict_one()
                self._concepts[name] = HardenedConcept(
                    name=name, first_activated=now, last_activated=now)
            concept = self._concepts[name]
            concept.activation_count += 1
            concept.cumulative_attention += attention_weight
            concept.last_activated = now
            concept.decay_streak = 0
            self._total_activations += 1
            self._reassess_level(concept)

    def relate(self, concept_a: str, concept_b: str, strength: float = 0.5) -> None:
        if strength <= 0.3:
            return
        now = time.time()
        with self._lock:
            if concept_a not in self._concepts:
                self._concepts[concept_a] = HardenedConcept(
                    name=concept_a, first_activated=now, last_activated=now)
            if concept_b not in self._concepts:
                self._concepts[concept_b] = HardenedConcept(
                    name=concept_b, first_activated=now, last_activated=now)
            self._concepts[concept_a].related_concepts.add(concept_b)
            self._concepts[concept_b].related_concepts.add(concept_a)

    def _reassess_level(self, concept: HardenedConcept) -> None:
        if concept.level == HardeningLevel.HARDENED:
            return
        if (concept.activation_count >= self.hardened_threshold or
                concept.cumulative_attention >= self.attention_threshold):
            concept.level = HardeningLevel.HARDENED
            concept.hardened_at = time.time()
            concept.ema_factor = 0.999
            logger.info("概念已固化: %s (激活%d次, 累计关注%.1f)",
                         concept.name, concept.activation_count,
                         concept.cumulative_attention)
        elif concept.activation_count >= self.stabilizing_threshold:
            concept.level = HardeningLevel.STABILIZING
            concept.ema_factor = 0.95

    def _evict_one(self) -> None:
        candidates = [c for c in self._concepts.values()
                      if c.level == HardeningLevel.VOLATILE]
        if not candidates:
            candidates = [c for c in self._concepts.values()
                          if c.level == HardeningLevel.DECAYING]
        if candidates:
            worst = min(candidates, key=lambda c: c.activation_count)
            del self._concepts[worst.name]

    def get(self, name: str) -> Optional[HardenedConcept]:
        with self._lock:
            return self._concepts.get(name)

    def get_level(self, name: str) -> HardeningLevel:
        existing = self.get(name)
        return existing.level if existing else HardeningLevel.VOLATILE

    def get_ema_factor(self, name: str) -> float:
        existing = self.get(name)
        return existing.ema_factor if existing else 0.90

    def is_hardened(self, name: str) -> bool:
        existing = self.get(name)
        return existing is not None and existing.level == HardeningLevel.HARDENED

    def get_all_hardened(self) -> List[HardenedConcept]:
        with self._lock:
            return [c for c in self._concepts.values()
                    if c.level == HardeningLevel.HARDENED]

    def get_all_stabilizing(self) -> List[HardenedConcept]:
        with self._lock:
            return [c for c in self._concepts.values()
                    if c.level == HardeningLevel.STABILIZING]

    def get_all_volatile(self) -> List[HardenedConcept]:
        with self._lock:
            return [c for c in self._concepts.values()
                    if c.level == HardeningLevel.VOLATILE]

    def get_all_decaying(self) -> List[HardenedConcept]:
        with self._lock:
            return [c for c in self._concepts.values()
                    if c.level == HardeningLevel.DECAYING]

    def get_layer_counts(self) -> Dict[str, int]:
        with self._lock:
            return {
                "volatile": sum(1 for c in self._concepts.values()
                                if c.level == HardeningLevel.VOLATILE),
                "stabilizing": sum(1 for c in self._concepts.values()
                                   if c.level == HardeningLevel.STABILIZING),
                "hardened": sum(1 for c in self._concepts.values()
                                if c.level == HardeningLevel.HARDENED),
                "decaying": sum(1 for c in self._concepts.values()
                                if c.level == HardeningLevel.DECAYING),
                "total": len(self._concepts),
            }

    def snapshot_for_persist(self) -> List[Dict[str, Any]]:
        with self._lock:
            data = []
            for c in self._concepts.values():
                d = c.to_dict()
                if c.prototype_vector is not None:
                    d["prototype_vector"] = c.prototype_vector.tolist()
                d["related_concepts"] = list(c.related_concepts)
                data.append(d)
            return data

    def restore_from_persist(self, data: List[Dict[str, Any]]) -> int:
        with self._lock:
            restored = 0
            for d in data:
                hc = HardenedConcept.from_dict(d)
                if isinstance(d.get("related_concepts"), list):
                    hc.related_concepts = set(d["related_concepts"])
                self._concepts[hc.name] = hc
                restored += 1
            return restored

    def total_activations(self) -> int:
        return self._total_activations


class ConceptDecayManager(BaseModule):
    def __init__(self,
                 active_decay_seconds: float = DECAY_AFTER_SECONDS,
                 hardened_decay_seconds: float = DECAY_AFTER_HARDENED_SECONDS,
                 decay_rate: float = DECAY_RATE_PER_DAY,
                 critical_threshold: float = DECAY_CRITICAL_THRESHOLD):
        self.active_decay_seconds = active_decay_seconds
        self.hardened_decay_seconds = hardened_decay_seconds
        self.decay_rate = decay_rate
        self.critical_threshold = critical_threshold
        self._last_decay_check: float = 0.0
        self._decay_check_interval: float = 300.0
        self._lock = threading.RLock()

    def apply_decay(self, counter: ConceptActivationCounter) -> Dict[str, Any]:
        now = time.time()
        if self._last_decay_check == 0.0:
            self._last_decay_check = now
            return {"decayed": 0, "removed": 0, "demoted_hardened": 0, "reason": "first_check"}
        elapsed = now - self._last_decay_check
        if elapsed < self._decay_check_interval:
            return {"decayed": 0, "removed": 0, "demoted_hardened": 0, "reason": "too_soon"}
        self._last_decay_check = now
        days_passed = max(0.0, elapsed / 86400.0)
        decayed_count = 0
        removed_count = 0
        demoted_hardened = 0
        newly_decayed: Set[str] = set()
        with self._lock:
            for name, concept in list(counter._concepts.items()):
                if concept.level == HardeningLevel.DECAYING:
                    continue
                inactive_seconds = now - concept.last_activated
                if concept.level == HardeningLevel.HARDENED:
                    if inactive_seconds > self.hardened_decay_seconds:
                        concept.level = HardeningLevel.DECAYING
                        concept.decay_streak += 1
                        concept.ema_factor = max(
                            0.80,
                            concept.ema_factor * (self.decay_rate ** days_passed))
                        demoted_hardened += 1
                        newly_decayed.add(name)
                        logger.info("固化概念开始衰减: %s (未使用%.1f天)",
                                     concept.name, inactive_seconds / 86400.0)
                else:
                    if inactive_seconds > self.active_decay_seconds:
                        concept.level = HardeningLevel.DECAYING
                        concept.decay_streak += 1
                        concept.ema_factor = max(
                            0.70,
                            concept.ema_factor * (self.decay_rate ** days_passed))
                        decayed_count += 1
                        newly_decayed.add(name)
            for name, concept in list(counter._concepts.items()):
                if concept.level == HardeningLevel.DECAYING and name not in newly_decayed:
                    concept.ema_factor = max(
                        0.01,
                        concept.ema_factor * (self.decay_rate ** days_passed))
                    concept.activation_count = max(
                        0, concept.activation_count - int(concept.activation_count * 0.01))
                    if concept.ema_factor <= self.critical_threshold:
                        del counter._concepts[name]
                        removed_count += 1
        return {
            "decayed": decayed_count,
            "demoted_hardened": demoted_hardened,
            "removed": removed_count,
            "days_passed": round(days_passed, 3),
        }


class PrototypeConvergence(BaseModule):
    def __init__(self, vector_dim: int = 64,
                 convergence_ema: int = HARDENING_CONVERGENCE_EMA):
        self.vector_dim = vector_dim
        self.convergence_ema = convergence_ema
        self._prototypes: Dict[str, Tuple[np.ndarray, int]] = {}
        self._lock = threading.RLock()

    def update_prototype(self, name: str, vector: np.ndarray) -> float:
        with self._lock:
            vector_flat = np.asarray(vector, dtype=np.float32).flatten()[:self.vector_dim]
            if len(vector_flat) < self.vector_dim:
                padded = np.zeros(self.vector_dim, dtype=np.float32)
                padded[:len(vector_flat)] = vector_flat
                vector_flat = padded
            if name not in self._prototypes:
                self._prototypes[name] = (vector_flat.copy(), 1)
                return 0.0
            proto, count = self._prototypes[name]
            count = min(count + 1, self.convergence_ema)
            alpha = 1.0 / count
            new_proto = proto * (1 - alpha) + vector_flat * alpha
            self._prototypes[name] = (new_proto, count)
            stability = 1.0 - float(np.linalg.norm(new_proto - proto))
            return max(0.0, stability)

    def get_prototype(self, name: str) -> Optional[np.ndarray]:
        with self._lock:
            if name in self._prototypes:
                return self._prototypes[name][0].copy()
            return None

    def get_stability(self, name: str) -> float:
        with self._lock:
            if name not in self._prototypes:
                return 0.0
            _, count = self._prototypes[name]
            if count < 2:
                return 0.0
            proto, _ = self._prototypes[name]
            return min(1.0, (count - 1) / (self.convergence_ema - 1) * 0.9)

    def is_converged(self, name: str, threshold: float = 0.95) -> bool:
        return self.get_stability(name) >= threshold

    def get_converged_concepts(self, threshold: float = 0.95) -> List[str]:
        with self._lock:
            return [n for n in self._prototypes if self.get_stability(n) >= threshold]

    def get_all_prototypes(self) -> Dict[str, np.ndarray]:
        with self._lock:
            return {n: p[0].copy() for n, p in self._prototypes.items()}

    def sync_to_counter(self, counter: ConceptActivationCounter) -> int:
        synced = 0
        for name in self._prototypes:
            if name in counter._concepts:
                counter._concepts[name].prototype_vector = \
                    self._prototypes[name][0].copy()
                counter._concepts[name].prototype_stability = self.get_stability(name)
                synced += 1
        return synced

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total": len(self._prototypes),
                "converged": len(self.get_converged_concepts()),
                "names": list(self._prototypes.keys()),
            }


class ConceptHardeningPersistence(BaseModule):
    def __init__(self, save_dir: Optional[str] = None):
        if save_dir is None:
            save_dir = str(_resolve_path("data_states_dir"))
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def save(self, counter: ConceptActivationCounter,
             filename: str = "concept_hardening_state.json") -> str:
        path = os.path.join(self.save_dir, filename)
        data = {
            "version": "1.0.0",
            "saved_at": time.time(),
            "total_activations": counter.total_activations(),
            "concepts": counter.snapshot_for_persist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("概念固化状态已保存: %s (%d个概念)", path, len(data["concepts"]))
        return path

    def load(self, counter: ConceptActivationCounter,
             filename: str = "concept_hardening_state.json") -> int:
        path = os.path.join(self.save_dir, filename)
        if not os.path.exists(path):
            return 0
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        restored = counter.restore_from_persist(data.get("concepts", []))
        logger.info("概念固化状态已加载: %s (%d个概念)", path, restored)
        return restored


class ConceptHardeningEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ConceptHardeningEngine是概念固化引擎，计数+衰减+原型收敛，管理概念从实例到原型的固化过程。文件较大(399行)，建议后续拆分为计数/衰减/收敛Mixin。)"""
    def __init__(self,
                 hardened_threshold: int = HARDENING_THRESHOLD_ABSOLUTE,
                 attention_threshold: float = HARDENING_THRESHOLD_ATTENTION,
                 vector_dim: int = 64):
        self.counter = ConceptActivationCounter(
            hardened_threshold=hardened_threshold,
            attention_threshold=attention_threshold)
        self.decay = ConceptDecayManager()
        self.prototype = PrototypeConvergence(vector_dim=vector_dim)
        self.persistence = ConceptHardeningPersistence()
        self._bound_concept_storage: Any = None
        self._bound_kg_back_bridge: Any = None
        self._tick_count: int = 0
        self._harden_on_tick_interval: int = 10
        self._decay_on_tick_interval: int = 100
        self._lock = threading.RLock()
        self._audit_log: List[Dict[str, Any]] = []
        self._hardening_policy: Optional[Callable[[str], bool]] = None
        self._quarantined: Dict[str, Dict[str, Any]] = {}

    def bind_concept_storage(self, storage: Any) -> None:
        self._bound_concept_storage = storage

    def bind_kg_back_bridge(self, bridge: Any) -> None:
        self._bound_kg_back_bridge = bridge

    def record_activation(self, concept_name: str,
                          attention_weight: float = 0.5,
                          concept_vector: Optional[np.ndarray] = None) -> None:
        if not self.is_concept_trusted(concept_name):
            with self._lock:
                if concept_name not in self._quarantined:
                    self._quarantined[concept_name] = {
                        "reason": "policy_rejected",
                        "quarantined_at": time.time(),
                        "source": "auto_policy",
                    }
            logger.info("概念激活被可信度闸门拦截，已隔离: %s", concept_name)
            return
        self.counter.record(concept_name, attention_weight)
        if concept_vector is not None:
            stability = self.prototype.update_prototype(concept_name, concept_vector)
            if self.counter.is_hardened(concept_name):
                hardened = self.counter.get(concept_name)
                if hardened is not None:
                    hardened.prototype_stability = stability

    def set_hardening_policy(self, policy: Callable[[str], bool]) -> None:
        with self._lock:
            self._hardening_policy = policy

    def is_concept_trusted(self, name: str) -> bool:
        with self._lock:
            if name in self._quarantined:
                return False
            if self._hardening_policy is not None:
                return bool(self._hardening_policy(name))
            return True

    def quarantine_concept(self, name: str, reason: str) -> None:
        with self._lock:
            self._quarantined[name] = {
                "reason": reason,
                "quarantined_at": time.time(),
                "source": "manual",
            }

    def release_concept(self, name: str) -> None:
        with self._lock:
            self._quarantined.pop(name, None)

    def get_quarantined_concepts(self) -> List[str]:
        with self._lock:
            return list(self._quarantined.keys())

    def record_activations_from_bridge(self) -> int:
        if self._bound_kg_back_bridge is None:
            return 0
        try:
            activated = self._bound_kg_back_bridge.get_activated_concepts(threshold=0.05)
        except Exception as e:
            logger.warning("record_activations_from_bridge 执行失败: %s", e)
            return 0
        count = 0
        for concept_name, weight in activated.items():
            self.record_activation(concept_name, attention_weight=weight)
            count += 1
        return count

    def relate_coactivated(self, coactivated_pairs: List[Tuple[str, str]]) -> int:
        related = 0
        for a, b in coactivated_pairs:
            if a != b:
                self.counter.relate(a, b, strength=0.6)
                related += 1
        return related

    def apply_concept_storage_hardening(self) -> int:
        if self._bound_concept_storage is None:
            return 0
        hardened = self.counter.get_all_hardened()
        updated = 0
        for concept in hardened:
            proto = self.prototype.get_prototype(concept.name)
            if proto is not None and hasattr(self._bound_concept_storage, 'update_concept'):
                try:
                    import torch
                    self._bound_concept_storage.update_concept(
                        concept.name, torch.tensor(proto))
                    updated += 1
                except Exception as e:
                    logger.debug("apply_concept_storage_hardening 执行失败: %s", e)
                    import traceback; import logging
                    get_logger("concept_hardening").debug('skip: %s', traceback.format_exc()[-120:])
        return updated

    def tick(self) -> Dict[str, Any]:
        self._tick_count += 1
        result = {
            "tick": self._tick_count,
            "recorded": 0,
            "decay": {},
            "prototype_sync": 0,
            "storage_harden": 0,
        }
        result["recorded"] = self.record_activations_from_bridge()
        if self._tick_count % self._harden_on_tick_interval == 0:
            result["prototype_sync"] = self.prototype.sync_to_counter(self.counter)
            result["storage_harden"] = self.apply_concept_storage_hardening()
        if self._tick_count % self._decay_on_tick_interval == 0:
            result["decay"] = self.decay.apply_decay(self.counter)
        with self._lock:
            self._audit_log.append(result)
            if len(self._audit_log) > 500:
                self._audit_log = self._audit_log[-200:]
        return result

    def get_hardened_concepts(self) -> List[Dict[str, Any]]:
        return [c.to_dict() for c in self.counter.get_all_hardened()]

    def get_layered_status(self) -> Dict[str, Any]:
        layer_counts = self.counter.get_layer_counts()
        prototype_status = self.prototype.snapshot()
        return {
            "layers": layer_counts,
            "prototypes": prototype_status,
            "total_activations": self.counter.total_activations(),
            "tick_count": self._tick_count,
            "hardening_threshold": self.counter.hardened_threshold,
        }

    def get_concept_report(self, name: str) -> Optional[Dict[str, Any]]:
        concept = self.counter.get(name)
        if concept is None:
            return None
        proto = self.prototype.get_prototype(name)
        stability = self.prototype.get_stability(name)
        return {
            **concept.to_dict(),
            "has_prototype": proto is not None,
            "prototype_stability": round(stability, 4),
            "prototype_converged": self.prototype.is_converged(name),
            "related_concepts": list(concept.related_concepts),
        }

    def save_state(self, filename: str = "concept_hardening_state.json") -> str:
        return self.persistence.save(self.counter, filename)

    def load_state(self, filename: str = "concept_hardening_state.json") -> int:
        return self.persistence.load(self.counter, filename)

    def get_audit_tail(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return self._audit_log[-limit:]

    def reset(self) -> None:
        with self._lock:
            self.counter = ConceptActivationCounter(
                hardened_threshold=self.counter.hardened_threshold)
            self.prototype = PrototypeConvergence(
                vector_dim=self.prototype.vector_dim)
            self._tick_count = 0
            self._audit_log.clear()
            self._hardening_policy = None
            self._quarantined.clear()
