# -*- coding: utf-8 -*-
"""安全子系统 - 天牢惩戒模块"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import os
import shutil
import threading
import time
from typing import Any, Dict

from common.L1_0_definitions.types.security_types import Offender, ThreatSeverity
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

logger = logging.getLogger(__name__)


class IsolationPrison(BaseModule):
    _tiandao_meta = {
        "name": "tianlao_prison",
        "brain_region": "globus_pallidus_isolation",
        "brain_function": "苍白球 — 违规实体隔离与惩戒执行",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "imprison",
        "description": "违规实体隔离与惩戒执行",
    }

    def __init__(self, storage_dir: str = "storage"):
        if not os.path.isabs(storage_dir):
            storage_dir = str(PROJECT_ROOT / storage_dir)
        self.storage_dir = storage_dir
        self.cache_dir = os.path.join(storage_dir, "cache")
        self.isolate_dir = os.path.join(storage_dir, "isolate")
        self.resource_dir = os.path.join(storage_dir, "resources")
        self._entities: Dict[str, Offender] = {}
        self._blacklist: set = set()
        self._operation_log: list[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._credit_decay: Dict[str, float] = {
            "low": 5.0,
            "medium": 20.0,
            "high": 50.0,
            "critical": 100.0,
        }
        self._resource_quota_mb: float = 512.0
        self._resource_used_mb: float = 0.0
        self._init_dirs()

    def _init_dirs(self) -> None:
        for d in [self.storage_dir, self.cache_dir, self.isolate_dir, self.resource_dir]:
            os.makedirs(d, exist_ok=True)

    def isolate_offspring(
        self,
        offspring_name: str,
        export_dir: str = "exports",
        reason: str = "quarantine",
        severity: ThreatSeverity = ThreatSeverity.MEDIUM,
    ) -> Dict[str, Any]:
        with self._lock:
            entity_key = f"offspring:{offspring_name}"
            entity = self._entities.get(entity_key)

            if entity is None:
                entity = Offender(entity_id=offspring_name, entity_type="offspring")
                self._entities[entity_key] = entity

            entity.violations += 1
            entity.last_violation = time.time()
            entity.severity_history.append(severity.value)
            entity.credit -= self._credit_decay[severity.value]
            entity.credit = max(0.0, entity.credit)

            source_dir = os.path.join(export_dir, offspring_name)
            if os.path.isdir(source_dir):
                target_dir = os.path.join(self.isolate_dir, offspring_name)
                if os.path.exists(target_dir):
                    shutil.rmtree(target_dir)
                shutil.move(source_dir, target_dir)
                entity.isolated = True
                self._resource_used_mb += self._dir_size_mb(target_dir)
                logger.warning(
                    "offspring '%s' jailed in tianlao: %s (credit=%.1f)",
                    offspring_name,
                    reason,
                    entity.credit,
                )
            else:
                logger.warning(
                    "offspring '%s' quarantine attempted but dir not found: %s",
                    offspring_name,
                    source_dir,
                )

            if entity.credit <= 0:
                entity.banned = True
                self._blacklist.add(offspring_name)
                logger.error(
                    "offspring '%s' banned: credit=%.1f", offspring_name, entity.credit
                )

            self._operation_log.append(
                {
                    "entity": offspring_name,
                    "type": "offspring",
                    "action": "isolate",
                    "reason": reason,
                    "severity": severity.value,
                    "credit": round(entity.credit, 1),
                    "banned": entity.banned,
                    "time": time.time(),
                }
            )
            if len(self._operation_log) > 200:
                self._operation_log = self._operation_log[-100:]

            return entity.to_dict()

    def stage_offspring(
        self, offspring_name: str, export_dir: str = "exports"
    ) -> Dict[str, Any]:
        with self._lock:
            source_dir = os.path.join(export_dir, offspring_name)
            if not os.path.isdir(source_dir):
                return {"status": "not_found", "model": offspring_name}

            target_dir = os.path.join(self.cache_dir, offspring_name)
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir)
            shutil.move(source_dir, target_dir)

            self._operation_log.append(
                {
                    "entity": offspring_name,
                    "type": "offspring",
                    "action": "stage",
                    "time": time.time(),
                }
            )

            logger.info("offspring '%s' staged to tianlao cache", offspring_name)
            return {"status": "staged", "model": offspring_name, "location": target_dir}

    def _dir_size_mb(self, path: str) -> float:
        total = 0.0
        if not os.path.isdir(path):
            return 0.0
        for root, _, files in os.walk(path):
            for f in files:
                fp = os.path.join(root, f)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
        return total / (1024 * 1024)

    def track_requester(
        self,
        ip_or_id: str,
        reason: str,
        severity: ThreatSeverity = ThreatSeverity.MEDIUM,
    ) -> Dict[str, Any]:
        with self._lock:
            entity_key = f"request:{ip_or_id}"
            entity = self._entities.get(entity_key)
            if entity is None:
                entity = Offender(entity_id=ip_or_id, entity_type="requester")
                self._entities[entity_key] = entity

            entity.violations += 1
            entity.last_violation = time.time()
            entity.severity_history.append(severity.value)
            decay_map = {
                "low": 10.0,
                "medium": 30.0,
                "high": 70.0,
                "critical": 100.0,
            }
            entity.credit -= decay_map.get(severity.value, 20.0)
            entity.credit = max(0.0, entity.credit)

            if entity.credit <= 0:
                entity.banned = True
                self._blacklist.add(ip_or_id)
                logger.error(
                    "requester '%s' blacklisted: credit=%.1f",
                    ip_or_id,
                    entity.credit,
                )

            self._operation_log.append(
                {
                    "entity": ip_or_id,
                    "type": "requester",
                    "reason": reason,
                    "severity": severity.value,
                    "credit": round(entity.credit, 1),
                    "banned": entity.banned,
                    "time": time.time(),
                }
            )
            return entity.to_dict()

    def is_blacklisted(self, entity_id: str) -> bool:
        return entity_id in self._blacklist

    def get_prison_summary(self) -> Dict[str, Any]:
        with self._lock:
            quarantined = sum(1 for e in self._entities.values() if e.isolated)
            banned = sum(1 for e in self._entities.values() if e.banned)
            staged = (
                len(os.listdir(self.cache_dir))
                if os.path.isdir(self.cache_dir)
                else 0
            )
            return {
                "total_entities": len(self._entities),
                "quarantined": quarantined,
                "banned": banned,
                "blacklist_size": len(self._blacklist),
                "storage_dir": self.storage_dir,
                "cache_staged": staged,
                "isolate_count": (
                    len(os.listdir(self.isolate_dir))
                    if os.path.isdir(self.isolate_dir)
                    else 0
                ),
                "resource_quota_mb": self._resource_quota_mb,
                "resource_used_mb": round(self._resource_used_mb, 2),
                "recent_operations": self._operation_log[-5:],
            }


__all__ = ["IsolationPrison"]

TianlaoPrison = IsolationPrison  # [品牌兼容] 旧名别名指向同一类（新代码请用 IsolationPrison）
