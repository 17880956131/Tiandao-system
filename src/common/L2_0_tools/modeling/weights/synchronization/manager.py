"""
WeightSynchronizationManager — 跨模块权重同步管理器 v2.0

核心功能:
  1. 按模块ID注册 — 每个模块维护独立的权重命名空间
  2. 模块间权重同步 — copy / merge / align 三种模式
  3. 模块级权重沙箱 — 每个模块的权重在独立命名空间下隔离
  4. 同步历史 + 版本追踪
  5. 兼容性检查 — 维度不匹配时自动报告

设计准则:
  - 所有权重以 "module_id::param_name" 格式分区
  - 同步操作为显式事务，支持回滚
  - 遵循"权重与参数数据分离"的架构原则
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import copy
import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ._types import ModuleWeightNamespace, SyncEvent, SyncMode

_logger = get_logger("weight_sync")


class WeightSynchronizationManager(ToolBase):
    """
    跨模块权重同步管理器

    架构:
      ┌──────────────────────────────────────────────────────────┐
      │  WeightSynchronizationManager                           │
      │                                                        │
      │  ┌──────────┐  ┌──────────┐  ┌──────────┐             │
      │  │ vision   │  │ audio    │  │ core     │  ← 模块命名空间│
      │  │ encoder  │  │ encoder  │  │ model    │    (独立隔离) │
      │  │ {w1,w2}  │  │ {w3,w4}  │  │ {w5,w6}  │             │
      │  └────┬─────┘  └────┬─────┘  └────┬─────┘             │
      │       │             │             │                    │
      │       └─────────────┼─────────────┘                    │
      │                     │                                  │
      │          sync(COPY/MERGE/ALIGN)                        │
      │          rollback(snapshot)                            │
      │          verify(checksum)                              │
      └──────────────────────────────────────────────────────────┘
    """

    def __init__(self, snapshot_dir: str = "data/weight_snapshots"):
        self._namespaces: Dict[str, ModuleWeightNamespace] = {}
        self._sync_history: List[SyncEvent] = []
        self._snapshot_dir = snapshot_dir
        self._transaction_active = False
        os.makedirs(snapshot_dir, exist_ok=True)
        _logger.info("WeightSyncManager 初始化: snapshot_dir=%s", snapshot_dir)

    def register_module(self, module_id: str,
                        initial_weights: Dict[str, np.ndarray] = None,
                        frozen_keys: List[str] = None,
                        metadata: Dict[str, Any] = None) -> ModuleWeightNamespace:
        existing = self._namespaces.get(module_id)
        if existing is not None:
            if initial_weights:
                existing.weights.update(initial_weights)
            if frozen_keys:
                existing.frozen_keys.update(frozen_keys)
            if metadata:
                existing.metadata.update(metadata)
            existing.version += 1
            return existing

        ns = ModuleWeightNamespace(
            module_id=module_id,
            weights=initial_weights or {},
            metadata=metadata or {},
            frozen_keys=set(frozen_keys or []),
        )
        self._namespaces[module_id] = ns
        _logger.info("模块注册: %s (%d 权重, %d 冻结)",
                     module_id, len(ns.weights), len(ns.frozen_keys))
        return ns

    def unregister_module(self, module_id: str) -> bool:
        return self._namespaces.pop(module_id, None) is not None

    def get_weights(self, module_id: str) -> Dict[str, np.ndarray]:
        ns = self._namespaces.get(module_id)
        if ns is None:
            return {}
        return {k: v.copy() for k, v in ns.weights.items()
                if k not in ns.frozen_keys}

    def get_weight(self, module_id: str, key: str) -> Optional[np.ndarray]:
        ns = self._namespaces.get(module_id)
        if ns is None or key not in ns.weights:
            return None
        return ns.weights[key].copy()

    def set_weight(self, module_id: str, key: str,
                   value: np.ndarray) -> bool:
        ns = self._namespaces.get(module_id)
        if ns is None:
            _logger.warning("模块 %s 未注册", module_id)
            return False
        if key in ns.frozen_keys:
            _logger.warning("键 %s::%s 已冻结, 跳过写入", module_id, key)
            return False
        ns.weights[key] = value
        ns.version += 1
        return True

    def set_weights(self, module_id: str,
                    weights: Dict[str, np.ndarray]) -> int:
        ns = self._namespaces.get(module_id)
        if ns is None:
            return 0
        count = 0
        for k, v in weights.items():
            if k not in ns.frozen_keys:
                ns.weights[k] = v
                count += 1
        ns.version += 1
        return count

    def freeze_keys(self, module_id: str, keys: List[str]):
        ns = self._namespaces.get(module_id)
        if ns:
            ns.frozen_keys.update(keys)

    def unfreeze_keys(self, module_id: str, keys: List[str]):
        ns = self._namespaces.get(module_id)
        if ns:
            ns.frozen_keys.difference_update(keys)

    def sync_weights(self, source_module: str, target_module: str,
                     mode: SyncMode = SyncMode.MERGE,
                     alpha: float = 0.5,
                     key_filter: List[str] = None,
                     dry_run: bool = False
                     ) -> Optional[Dict[str, Any]]:
        source_ns = self._namespaces.get(source_module)
        target_ns = self._namespaces.get(target_module)

        if source_ns is None or target_ns is None:
            _logger.warning("同步失败: src=%s(%s) dst=%s(%s)",
                           source_module, source_ns is not None,
                           target_module, target_ns is not None)
            return None

        event_id = hashlib.md5(
            f"{source_module}→{target_module}_{time.time_ns()}".encode()
        ).hexdigest()[:12]

        snapshot = target_ns.snapshot() if not dry_run else {}
        keys = key_filter or list(source_ns.weights.keys())
        synced, aligned, skipped = 0, 0, 0

        for key in keys:
            if key not in source_ns.weights:
                skipped += 1
                continue
            if key in target_ns.frozen_keys:
                skipped += 1
                continue

            src_val = source_ns.weights[key]
            tgt_val = target_ns.weights.get(key)

            if mode == SyncMode.COPY:
                target_ns.weights[key] = src_val.copy()
                synced += 1

            elif mode == SyncMode.MERGE:
                if tgt_val is not None and tgt_val.shape == src_val.shape:
                    target_ns.weights[key] = (
                        alpha * src_val + (1.0 - alpha) * tgt_val
                    ).astype(tgt_val.dtype)
                    synced += 1
                else:
                    target_ns.weights[key] = src_val.copy()
                    synced += 1

            elif mode == SyncMode.ALIGN:
                if tgt_val is not None and tgt_val.shape != src_val.shape:
                    target_ns.weights[key] = self._align_shapes(
                        src_val, tgt_val)
                    aligned += 1
                else:
                    target_ns.weights[key] = src_val.copy()
                    synced += 1

        target_ns.version += 1

        event = SyncEvent(
            event_id=event_id,
            source_module=source_module,
            target_module=target_module,
            mode=mode,
            alpha=alpha,
            keys_synced=synced,
            keys_skipped=skipped,
            keys_aligned=aligned,
            timestamp=time.time(),
            snapshot_before=snapshot,
        )

        if dry_run:
            target_ns.weights = snapshot
        else:
            self._sync_history.append(event)

        _logger.info("同步 %s→%s: synced=%d aligned=%d skipped=%d mode=%s",
                     source_module, target_module, synced, aligned, skipped,
                     mode.value)

        return event.to_dict()

    def _align_shapes(self, src: np.ndarray,
                      tgt: np.ndarray) -> np.ndarray:
        if src.ndim != tgt.ndim or src.shape == tgt.shape:
            return src.copy()

        result = np.zeros_like(tgt)
        slices = tuple(slice(0, min(s, t))
                       for s, t in zip(src.shape, tgt.shape))
        result[slices] = src[slices]
        return result

    def broadcast(self, source_module: str,
                  target_modules: List[str],
                  mode: SyncMode = SyncMode.COPY,
                  alpha: float = 1.0) -> Dict[str, Any]:
        results = {}
        for tgt in target_modules:
            r = self.sync_weights(source_module, tgt, mode=mode, alpha=alpha)
            if r:
                results[tgt] = r
        return {"broadcast": results, "source": source_module,
                "targets": target_modules}

    def rollback(self, module_id: str, event_id: str) -> bool:
        for i, event in enumerate(self._sync_history):
            if event.event_id == event_id and event.target_module == module_id:
                ns = self._namespaces.get(module_id)
                if ns is None or not event.snapshot_before:
                    return False
                ns.weights = event.snapshot_before
                ns.version += 1
                _logger.info("回滚 %s → event %s", module_id, event_id)
                return True
        _logger.warning("回滚失败: 找不到 event %s for %s",
                       event_id, module_id)
        return False

    def verify_checksum(self, module_id: str) -> Optional[str]:
        ns = self._namespaces.get(module_id)
        if ns is None:
            return None
        return ns.checksum()

    def get_diff(self, source_module: str,
                 target_module: str) -> Dict[str, Any]:
        src_ns = self._namespaces.get(source_module)
        tgt_ns = self._namespaces.get(target_module)
        if src_ns is None or tgt_ns is None:
            return {}

        all_keys = set(src_ns.weights.keys()) | set(tgt_ns.weights.keys())
        diff = {"only_in_source": [], "only_in_target": [],
                "changed": [], "unchanged": []}

        for key in sorted(all_keys):
            sv = src_ns.weights.get(key)
            tv = tgt_ns.weights.get(key)
            if sv is None:
                diff["only_in_target"].append(key)
            elif tv is None:
                diff["only_in_source"].append(key)
            elif sv.shape == tv.shape and np.allclose(sv, tv, rtol=1e-6):
                diff["unchanged"].append(key)
            else:
                l2 = float(np.linalg.norm(sv.ravel()[:1024] - tv.ravel()[:1024]))
                diff["changed"].append({"key": key, "l2_delta": l2})

        return diff

    def save_snapshot(self, module_id: str = None):
        modules = ([module_id] if module_id else list(self._namespaces.keys()))
        for mid in modules:
            ns = self._namespaces.get(mid)
            if ns is None:
                continue
            path = os.path.join(self._snapshot_dir, f"{mid}_v{ns.version}.npz")
            try:
                data = {k: v for k, v in ns.weights.items()}
                data["__meta__"] = np.array([ns.version], dtype=np.int32)
                np.savez_compressed(path, **data)
                _logger.debug("快照保存: %s (%d 键)", path, len(ns.weights))
            except OSError as e:
                _logger.warning("快照保存失败 %s: %s", mid, e)

    def load_snapshot(self, module_id: str, version: int = None) -> bool:
        if version is not None:
            path = os.path.join(self._snapshot_dir,
                               f"{module_id}_v{version}.npz")
        else:
            candidates = sorted(
                [f for f in os.listdir(self._snapshot_dir)
                 if f.startswith(f"{module_id}_v") and f.endswith(".npz")],
                key=lambda x: int(x.split("_v")[1].replace(".npz", "")),
            )
            path = os.path.join(self._snapshot_dir,
                               candidates[-1]) if candidates else None

        if path is None or not os.path.exists(path):
            _logger.warning("快照加载失败: 路径不存在 for %s", module_id)
            return False

        try:
            data = np.load(path, allow_pickle=True)
            ns = self._namespaces.get(module_id)
            if ns is None:
                ns = self.register_module(module_id)
            for k in data.files:
                if k == "__meta__":
                    ns.version = int(data[k][0])
                else:
                    ns.weights[k] = data[k]
            _logger.info("快照加载: %s (%d 键)", path, len(ns.weights))
            return True
        except Exception as e:
            _logger.warning("快照加载失败 %s: %s", module_id, e)
            return False

    def get_statistics(self) -> Dict[str, Any]:
        stats = {"modules": {}}
        total_weights = 0
        total_params = 0
        for mid, ns in self._namespaces.items():
            n_weights = len(ns.weights)
            n_params = sum(w.size for w in ns.weights.values())
            stats["modules"][mid] = {
                "weights": n_weights,
                "params": n_params,
                "version": ns.version,
                "frozen": len(ns.frozen_keys),
            }
            total_weights += n_weights
            total_params += n_params
        stats["total_weights"] = total_weights
        stats["total_params"] = total_params
        stats["sync_events"] = len(self._sync_history)
        return stats

    def summary(self) -> str:
        stats = self.get_statistics()
        lines = ["=" * 60, "WeightSynchronizationManager 状态",
                 "=" * 60]
        for mid, ms in stats["modules"].items():
            lines.append(
                f"  {mid:30} {ms['weights']:>4} weights "
                f"{ms['params']:>10,} params v{ms['version']}"
            )
        lines.append(f"  {'─'*30} {'─'*14}")
        lines.append(f"  总计: {stats['total_weights']} 权重, "
                     f"{stats['total_params']:,} 参数, "
                     f"{stats['sync_events']} 次同步")
        lines.append("=" * 60)
        return "\n".join(lines)


def get_sync_manager() -> WeightSynchronizationManager:
    _global_sync_manager = None
    if "_global_sync_manager" not in get_sync_manager.__dict__:
        get_sync_manager._global_sync_manager = WeightSynchronizationManager()
    return get_sync_manager._global_sync_manager


__all__ = [
    "WeightSynchronizationManager",
    "ModuleWeightNamespace",
    "SyncEvent",
    "SyncMode",
    "get_sync_manager",
]
