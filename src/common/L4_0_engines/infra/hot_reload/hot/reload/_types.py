# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Any  # p1-cleanup auto
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class StateMigrationRule:
    old_key: str
    new_key: str
    action: str = "keep"
    target_shape: Optional[Tuple[int, ...]] = None
    pad_value: float = 0.0
    axis: int = 0
    custom_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    required: bool = True
    description: str = ""
    apply_fn: 'Any' = None
    source_version: 'Any' = None
    target_version: 'Any' = None


@dataclass
class MigrationPlan:
    version_from: str
    version_to: str
    rules: List[StateMigrationRule] = field(default_factory=list)
    pre_migrate_hook: Optional[Callable[[Dict[str, np.ndarray]], bool]] = None
    post_migrate_hook: Optional[Callable[[Dict[str, np.ndarray]], None]] = None
    description: str = ""
    dry_run: 'Any' = None

    def execute(self, weights: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], List[str]]:
        new_weights: Dict[str, np.ndarray] = {}
        logs: List[str] = [f"迁移 {self.version_from} → {self.version_to}"]

        if self.pre_migrate_hook and not self.pre_migrate_hook(weights):
            raise RuntimeError("迁移前置验证失败")

        for rule in self.rules:
            old_val = weights.get(rule.old_key)
            if old_val is None:
                if rule.required:
                    raise KeyError(f"必需的旧权重 '{rule.old_key}' 不存在")
                logs.append(f"  ⏭ 跳过 {rule.old_key}: 权重不存在")
                continue

            try:
                new_val = _apply_migration_rule(old_val, rule)
                new_weights[rule.new_key] = new_val
                old_s = "×".join(str(d) for d in old_val.shape)
                new_s = "×".join(str(d) for d in new_val.shape)
                logs.append(f"  ✓ {rule.old_key}({old_s}) → {rule.new_key}({new_s}) [{rule.action}]")
            except Exception as e:
                logs.append(f"  ✗ {rule.old_key} → {rule.new_key} 失败: {e}")
                raise

        for key, val in weights.items():
            if key not in {r.old_key for r in self.rules}:
                new_weights[key] = val
                logs.append(f"  → {key}: 保留（未在迁移规则中）")

        if self.post_migrate_hook:
            self.post_migrate_hook(new_weights)

        logs.append(f"迁移完成: {len(self.rules)} 规则, {len(new_weights)} 个权重")
        return new_weights, logs

    def validate(self, weights: Dict[str, np.ndarray]) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        for rule in self.rules:
            if not rule.required:
                continue
            if rule.old_key not in weights:
                errors.append(f"缺少必需权重: {rule.old_key}")
            elif rule.action == "shrink" and rule.target_shape:
                old_shape = weights[rule.old_key].shape
                if not all(t <= o for t, o in zip(rule.target_shape, old_shape)):
                    errors.append(
                        f"{rule.old_key}: 目标形状 {rule.target_shape} 超过源形状 {old_shape}"
                    )
        return len(errors) == 0, errors


def _apply_migration_rule(arr: np.ndarray, rule: StateMigrationRule) -> np.ndarray:
    if rule.action == "keep" or rule.action == "remap":
        return arr.copy()

    if rule.action == "pad":
        target = rule.target_shape
        if target is None:
            return arr.copy()
        result = np.full(target, rule.pad_value, dtype=arr.dtype)
        slices = tuple(slice(0, min(a, t)) for a, t in zip(arr.shape, target))
        result[slices] = arr[slices]
        return result

    if rule.action == "shrink":
        target = rule.target_shape
        if target is None:
            return arr.copy()
        slices = tuple(slice(0, t) for t in target)
        return arr[slices].copy()

    if rule.action == "merge":
        if rule.axis < 0:
            rule.axis = arr[0].ndim + rule.axis
        parts = arr if isinstance(arr, (list, tuple)) else [arr]
        return np.concatenate(parts, axis=rule.axis)

    if rule.action == "split":
        if rule.target_shape is None:
            return arr.copy()
        return arr[:rule.target_shape[0]].copy()

    if rule.action == "custom" and rule.custom_fn:
        return rule.custom_fn(arr)

    return arr.copy()
