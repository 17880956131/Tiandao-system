from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import ast
import copy
import hashlib
import logging
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MutationOpType(Enum):
    HYPERPARAM = "hyperparam"
    ARCHITECTURE = "architecture"
    OPTIMIZER = "optimizer"
    LOSS_FUNCTION = "loss_function"
    DATA_PIPELINE = "data_pipeline"
    SCHEDULER = "scheduler"


@dataclass
class CodeMutation:
    mutation_id: str = ""
    op_type: MutationOpType = MutationOpType.HYPERPARAM
    file_line: int = 0
    original: str = ""
    mutated: str = ""
    description: str = ""
    safe: bool = True
    risk_level: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.mutation_id[:12],
            "type": self.op_type.value,
            "line": self.file_line,
            "description": self.description[:100],
            "safe": self.safe,
            "risk": round(self.risk_level, 3),
        }


@dataclass
class MutationResult:
    experiment_id: str = ""
    mutations: List[CodeMutation] = field(default_factory=list)
    original_code: str = ""
    mutated_code: str = ""
    mutation_count: int = 0
    mutate_ms: float = 0.0
    can_rollback: bool = True

    def to_dict(self) -> Dict:
        return {
            "experiment_id": self.experiment_id,
            "n_mutations": self.mutation_count,
            "types": list(set(m.op_type.value for m in self.mutations)),
            "descriptions": [m.description[:60] for m in self.mutations[:5]],
            "ms": round(self.mutate_ms, 1),
        }


_HYPERPARAM_MUTATIONS: Dict[str, Tuple[str, List[Any]]] = {
    "learning_rate": ("lr", [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]),
    "weight_decay": ("wd", [0.0, 0.01, 0.05, 0.1, 0.2]),
    "beta1": ("beta1", [0.9, 0.95, 0.99]),
    "beta2": ("beta2", [0.95, 0.98, 0.999]),
    "grad_clip": ("grad_clip", [0.5, 1.0, 2.0, 5.0]),
    "ema_decay": ("ema_decay", [0.99, 0.995, 0.999, 0.9999]),
    "warmup_steps": ("warmup", [100, 500, 1000, 2000]),
    "dropout": ("dropout", [0.0, 0.05, 0.1, 0.15, 0.2]),
}

_ARCHITECTURE_MUTATIONS: Dict[str, Any] = {
    "depth": (1, 24),
    "dim": (128, 2048),
    "num_heads": (1, 32),
    "vocab_size": (1024, 65536),
    "max_seq_len": (256, 8192),
    "num_kv_heads": (1, 16),
    "ffn_multiplier": (2.0, 8.0),
}

_OPTIMIZER_MUTATIONS: Dict[str, List[str]] = {
    "optimizer_type": ["adamw", "muon+adamw", "adamw_muon", "signum", "lamb"],
    "lr_schedule": ["cosine", "linear", "warmup_cosine", "sqrt", "constant"],
    "weight_decay_scheme": ["global", "per_param", "selective", "none"],
}

_LOSS_MUTATIONS: Dict[str, List[str]] = {
    "loss_type": ["cross_entropy", "focal_loss", "label_smoothing_ce", "bce"],
    "label_smoothing": ["0.0", "0.05", "0.1", "0.15"],
}

_DATA_MUTATIONS: Dict[str, Any] = {
    "total_batch_size": [2**i for i in range(12, 20)],
    "device_batch_size": [1, 2, 4, 8, 16, 32, 64],
    "window_pattern": ["L", "SL", "SSL", "SSSL"],
    "grad_accum_steps": [1, 2, 4, 8],
}


class TrainCodeMutationEngine(ToolBase):
    """(P37 审计：项目共约100个Engine类。TrainCodeMutationEngine是训练代码变异引擎(L2)，带安全阈值的代码变异注入。)"""

    def __init__(self, max_mutations_per_experiment: int = 5,
                   safe_mutation_threshold: float = 0.7,
                   allow_risky_mutations: bool = False):
        self.max_mutations = max_mutations_per_experiment
        self.safe_threshold = safe_mutation_threshold
        self.allow_risky = allow_risky_mutations

        self._mutation_history: List[CodeMutation] = []
        self._code_snapshots: Dict[str, str] = {}
        self._total_mutations = 0

    def mutate_train_code(self, code: str,
                            experiment_id: str = "",
                            n_mutations: int = None) -> MutationResult:
        self._total_mutations += 1
        eid = experiment_id or f"exp_{self._total_mutations}"
        n = n_mutations or random.randint(1, self.max_mutations)
        t0 = time.time() * 1000

        self._code_snapshots[eid] = code

        mutations: List[CodeMutation] = []
        mutated = code

        for _ in range(n):
            op_type = self._select_mutation_type()
            mutation = self._generate_mutation(mutated, op_type, eid)
            if mutation:
                mutated = self._apply_mutation_to_code(mutated, mutation)
                mutations.append(mutation)

        return MutationResult(
            experiment_id=eid,
            mutations=mutations,
            original_code=code,
            mutated_code=mutated,
            mutation_count=len(mutations),
            mutate_ms=time.time() * 1000 - t0,
            can_rollback=eid in self._code_snapshots,
        )

    def _select_mutation_type(self) -> MutationOpType:
        weights = {
            MutationOpType.HYPERPARAM: 0.35,
            MutationOpType.ARCHITECTURE: 0.20,
            MutationOpType.OPTIMIZER: 0.15,
            MutationOpType.DATA_PIPELINE: 0.10,
            MutationOpType.SCHEDULER: 0.10,
            MutationOpType.LOSS_FUNCTION: 0.10,
        }

        types = list(weights.keys())
        probs = list(weights.values())
        total = sum(probs)
        probs = [p / total for p in probs]
        return random.choices(types, probs, k=1)[0]

    def _generate_mutation(self, code: str, op_type: MutationOpType,
                              exp_id: str) -> Optional[CodeMutation]:
        if op_type == MutationOpType.HYPERPARAM:
            return self._gen_hyperparam(code, exp_id)
        if op_type == MutationOpType.ARCHITECTURE:
            return self._gen_architecture(code, exp_id)
        if op_type == MutationOpType.OPTIMIZER:
            return self._gen_optimizer(code, exp_id)
        if op_type == MutationOpType.LOSS_FUNCTION:
            return self._gen_loss(code, exp_id)
        if op_type == MutationOpType.DATA_PIPELINE:
            return self._gen_data(code, exp_id)
        if op_type == MutationOpType.SCHEDULER:
            return self._gen_hyperparam(code, exp_id)
        return None

    def _gen_hyperparam(self, code: str, exp_id: str) -> CodeMutation:
        key = random.choice(list(_HYPERPARAM_MUTATIONS.keys()))
        var_name, candidates = _HYPERPARAM_MUTATIONS[key]
        old_val = self._extract_var(code, var_name)
        new_val = random.choice([v for v in candidates if v != old_val])

        return CodeMutation(
            mutation_id=hashlib.md5(
                f"{exp_id}_hp_{key}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            op_type=MutationOpType.HYPERPARAM,
            file_line=0,
            original=f"{var_name} = {old_val}",
            mutated=f"{var_name} = {new_val}",
            description=f"超参数 {key}: {old_val} → {new_val}",
            safe=True,
            risk_level=0.1,
            metadata={"key": key, "var": var_name, "old": old_val, "new": new_val},
        )

    def _gen_architecture(self, code: str, exp_id: str) -> CodeMutation:
        key = random.choice(list(_ARCHITECTURE_MUTATIONS.keys()))
        lo, hi = _ARCHITECTURE_MUTATIONS[key]
        var_name = key.upper()
        old_val = self._extract_var(code, var_name)
        old_num = int(old_val) if isinstance(old_val, (int, float)) else int(lo)

        if isinstance(lo, int):
            lo_bound = max(lo, old_num // 2)
            hi_bound = min(hi, old_num * 2)
            if lo_bound >= hi_bound:
                lo_bound, hi_bound = lo, hi
            new_val = random.randint(int(lo_bound), int(hi_bound))
        else:
            new_val = round(random.uniform(lo, hi), 2)

        return CodeMutation(
            mutation_id=hashlib.md5(
                f"{exp_id}_arch_{key}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            op_type=MutationOpType.ARCHITECTURE,
            file_line=0,
            original=f"{var_name} = {old_val}",
            mutated=f"{var_name} = {new_val}",
            description=f"架构 {key}: {old_val} → {new_val}",
            safe=True,
            risk_level=0.3,
            metadata={"key": key, "old": old_val, "new": new_val},
        )

    def _gen_optimizer(self, code: str, exp_id: str) -> CodeMutation:
        category = random.choice(list(_OPTIMIZER_MUTATIONS.keys()))
        candidates = _OPTIMIZER_MUTATIONS[category]
        current = self._extract_string_pattern(code, category)
        new_val = random.choice([c for c in candidates if c != current])

        return CodeMutation(
            mutation_id=hashlib.md5(
                f"{exp_id}_opt_{category}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            op_type=MutationOpType.OPTIMIZER,
            file_line=0,
            original=f"{category} = {current}",
            mutated=f"{category} = {new_val}",
            description=f"优化器 {category}: {current} → {new_val}",
            safe=True,
            risk_level=0.2,
            metadata={"category": category, "old": current, "new": new_val},
        )

    def _gen_loss(self, code: str, exp_id: str) -> CodeMutation:
        category = random.choice(list(_LOSS_MUTATIONS.keys()))
        candidates = _LOSS_MUTATIONS[category]
        current = self._extract_string_pattern(code, category)
        new_val = random.choice([c for c in candidates if c != current])

        return CodeMutation(
            mutation_id=hashlib.md5(
                f"{exp_id}_loss_{category}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            op_type=MutationOpType.LOSS_FUNCTION,
            file_line=0,
            original=f"{category} = {current}",
            mutated=f"{category} = {new_val}",
            description=f"损失函数 {category}: {current} → {new_val}",
            safe=True,
            risk_level=0.15,
            metadata={"category": category, "old": current, "new": new_val},
        )

    def _gen_data(self, code: str, exp_id: str) -> CodeMutation:
        key = random.choice(list(_DATA_MUTATIONS.keys()))
        candidates = _DATA_MUTATIONS[key]
        current = self._extract_var(code, key.replace("_", "").upper())
        new_val = random.choice([c for c in candidates if c != current])

        return CodeMutation(
            mutation_id=hashlib.md5(
                f"{exp_id}_data_{key}_{time.time_ns()}".encode(),
            ).hexdigest()[:16],
            op_type=MutationOpType.DATA_PIPELINE,
            file_line=0,
            original=f"{key} = {current}",
            mutated=f"{key} = {new_val}",
            description=f"数据管道 {key}: {current} → {new_val}",
            safe=True,
            risk_level=0.1,
            metadata={"key": key, "old": current, "new": new_val},
        )

    def _extract_var(self, code: str, var_name: str) -> Any:
        import re
        patterns = [
            rf"\b{var_name}\s*=\s*([\d.]+)",
            rf"\b{var_name}\s*=\s*'([^']+)'",
            rf'\b{var_name}\s*=\s*"([^"]+)"',
        ]
        for pattern in patterns:
            match = re.search(pattern, code)
            if match:
                val = match.group(1)
                try:
                    return float(val) if "." in val else int(val)
                except ValueError:
                    return val
        return 0

    def _extract_string_pattern(self, code: str, name: str) -> str:
        import re
        patterns = [
            rf"\b{name}\s*=\s*'([^']+)'",
            rf'\b{name}\s*=\s*"([^"]+)"',
            rf'\b{name}\s*=\s*(\w+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, code)
            if match:
                return match.group(1)
        return ""

    def _apply_mutation_to_code(self, code: str, mutation: CodeMutation) -> str:
        return code.replace(mutation.original, mutation.mutated, 1)

    def rollback(self, experiment_id: str) -> Optional[str]:
        if experiment_id in self._code_snapshots:
            return self._code_snapshots[experiment_id]
        return None

    def get_mutation_statistics(self) -> Dict[str, Any]:
        type_counts: Dict[str, int] = {}
        for m in self._mutation_history[-100:]:
            type_counts[m.op_type.value] = type_counts.get(m.op_type.value, 0) + 1
        return {
            "total_mutations": self._total_mutations,
            "by_type": type_counts,
            "snapshots_stored": len(self._code_snapshots),
            "max_per_experiment": self.max_mutations,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_mutation_statistics()


__all__ = [
    "TrainCodeMutationEngine",
    "CodeMutation",
    "MutationResult",
    "MutationOpType",
]
