# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L1_0_definitions.brand import get_logger

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
_logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# Individual — 架构演化引擎的个体 (evolver.py 使用)
# ═══════════════════════════════════════════════════════════

@dataclass
class Individual:
    config: Dict[str, Any]
    score: float = 0.0
    individual_id: str = ""
    generation: int = 0
    mutation_history: List[str] = field(default_factory=list)
    validation_result: Optional[Dict] = None

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.config, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]


# ═══════════════════════════════════════════════════════════
# ArchitectureChromosome — 架构进化引擎的染色体 (evolution.py 使用)
# ═══════════════════════════════════════════════════════════

@dataclass
class ArchitectureChromosome:
    core_version: str = "2.1"
    plugins: List[dict] = field(default_factory=list)
    pipeline_order: List[str] = field(default_factory=list)
    hyperparams: dict = field(default_factory=dict)
    fitness: float = 0.0
    stability: float = 0.0
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)
    migration_report: Optional[dict] = None

    @property
    def chromosome_id(self) -> str:
        h = hashlib.sha256()
        h.update(self.core_version.encode())
        for p in sorted(self.plugins, key=lambda x: x.get('id', '')):
            h.update(p.get('id', '').encode())
            h.update(p.get('version', '').encode())
        h.update(json.dumps(self.pipeline_order, sort_keys=True).encode())
        h.update(json.dumps(self.hyperparams, sort_keys=True).encode())
        return h.hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "core_version": self.core_version,
            "plugins": copy.deepcopy(self.plugins),
            "pipeline_order": list(self.pipeline_order),
            "hyperparams": copy.deepcopy(self.hyperparams),
            "fitness": self.fitness,
            "stability": self.stability,
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ArchitectureChromosome":
        return cls(
            core_version=data.get("core_version", "2.1"),
            plugins=copy.deepcopy(data.get("plugins", [])),
            pipeline_order=list(data.get("pipeline_order", [])),
            hyperparams=copy.deepcopy(data.get("hyperparams", {})),
            fitness=data.get("fitness", 0.0),
            stability=data.get("stability", 0.0),
            generation=data.get("generation", 0),
            parent_ids=list(data.get("parent_ids", [])),
        )

    @classmethod
    def from_current_config(cls, project_root: str = ".") -> "ArchitectureChromosome":
        try:
            from common.L4_0_engines.infra.architecture.core_weight_store import \
                get_core_model_version
            core_ver = get_core_model_version(project_root)
        except Exception as e:
            _logger.warning("from_current_config 执行失败: %s", e)
            core_ver = "2.1"

        plugins = []
        try:
            import yaml
            pcfg_path = Path(project_root) / "configs/common/plugins/plugins.yaml"
            # P327: 路由优先，路由不可用则保留原路径（降级）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                _routed = get_config_path("plugins", required=False)
                if _routed:
                    pcfg_path = Path(_routed)
            except Exception as e:
                _logger.warning("from_current_config 执行失败: %s", e)
            if pcfg_path.exists():
                with open(pcfg_path, "r", encoding="utf-8") as f:
                    pcfg = yaml.safe_load(f) or {}
                for entry in pcfg.get("plugins", []):
                    if not entry.get("enabled", True):
                        continue
                    plugins.append({
                        "id": entry.get("id", entry.get("name", "")),
                        "version": entry.get("config", {}).get(
                            "plugin_version", "1.0.0"),
                        "priority": entry.get("priority", 50),
                        "phase": entry.get("phase", "learn"),
                        "type": entry.get("type", "local"),
                        "capabilities": entry.get("capabilities", []),
                        "interface_version": entry.get("interface_version", 1),
                        "compatible_core_versions": entry.get(
                            "compatible_core_versions", [core_ver]),
                    })
        except Exception as e:
            _logger.debug("from_current_config 执行失败: %s", e)
            import logging
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            import yaml
            pipe_path = Path(project_root) / "configs/services/pipelines/default_pipeline.yaml"
            if pipe_path.exists():
                with open(pipe_path, "r", encoding="utf-8") as f:
                    pipe_cfg = yaml.safe_load(f) or {}
                order = pipe_cfg.get("execution_order", [])
            else:
                order = ["vision", "kg", "language", "physics"]
        except Exception as e:
            _logger.warning("from_current_config 执行失败: %s", e)
            order = ["vision", "kg", "language"]

        return cls(
            core_version=core_ver,
            plugins=plugins,
            pipeline_order=order,
            hyperparams={"batch_size": 32, "learning_rate": 0.001},
        )


# ═══════════════════════════════════════════════════════════
# RouteMode / ExpertSelection / TaskVector — 架构嫁接使用 (grafts.py 使用)
# ═══════════════════════════════════════════════════════════

class RouteMode(Enum):
    TOP_K = "top_k"
    THRESHOLD = "threshold"
    CHAIN = "chain"
    HYBRID = "hybrid"


@dataclass
class ExpertSelection:
    expert_name: str
    activation: float
    weight: float
    cumulative: float = 0.0
    is_primary: bool = False


@dataclass
class TaskVector:
    name: str
    vector: np.ndarray
    description: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.vector))

    @property
    def sparsity(self) -> float:
        total = self.vector.size
        if total == 0:
            return 1.0
        return 1.0 - float(np.count_nonzero(self.vector)) / total
