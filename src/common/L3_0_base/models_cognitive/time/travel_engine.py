# -*- coding: utf-8 -*-
import numpy as np
import time
from typing import Dict, Tuple, Optional, Any, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging
from common.L1_0_definitions.brand import get_logger

from ..slice.feature import FeatureSlice, SliceStorage, SliceType

from common.L3_0_base import BaseModule


_logger = logging.getLogger(__name__)
class TravelMode(Enum):
    REPLACE = "replace"
    MERGE = "merge"
    PEEK = "peek"
    DIFF = "diff"


class RestorePoint(Enum):
    FEATURE_INTEGRAL = "feature_integral"
    GRADIENT_STATE = "gradient_state"
    DIMENSIONAL_STATE = "dimensional_state"
    HYPERPARAMS = "hyperparams"
    KNOWLEDGE_GRAPH = "knowledge_graph"
    WEIGHT_SNAPSHOT = "weight_snapshot"
    ALL = "all"


@dataclass
class TravelRecord:
    travel_id: str
    source_slice_id: str
    mode: str
    timestamp: float = 0.0
    pre_snapshot_id: Optional[str] = None
    weight_snapshot_id: Optional[str] = None
    feature_slice_id: Optional[str] = None
    kg_slice_id: Optional[str] = None
    restored_components: List[str] = field(default_factory=list)
    diff_summary: Dict[str, Any] = field(default_factory=dict)
    rolled_back: bool = False

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


class TimeTravelEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。TimeTravelEngine是时空转换引擎(L3)，支持replace/merge/peek/diff/rollback五种时间操作。)

    时空转换引擎

    功能：
    1. replace：完整恢复到历史切片认知状态
    2. merge：将历史切片与当前状态加权融合
    3. peek：只读查看历史切片状态（不回写）
    4. diff：比较当前状态与历史切片的差异
    5. auto_savepoint：切换前自动保存当前状态快照
    6. rollback：回退到切换前的状态
    """

    def __init__(
        self,
        storage=None,
        savepoint_enabled: bool = True,
        max_travel_history: int = 100,
    ):
        super().__init__(name='TimeTravelEngine')
        self.storage = storage
        self.savepoint_enabled = savepoint_enabled
        self.max_travel_history = max_travel_history

        self._travel_history: List[TravelRecord] = []
        self._savepoints: Dict[str, str] = {}
        self._restore_callbacks: Dict[RestorePoint, Callable] = {}
        self._snapshot_callbacks: Dict[RestorePoint, Callable] = {}
        self._travel_counter = 0

    def register_restore_callback(self, point: RestorePoint, callback: Callable):
        self._restore_callbacks[point] = callback

    def register_snapshot_callback(self, point: RestorePoint, callback: Callable):
        self._snapshot_callbacks[point] = callback

    def travel(
        self,
        slice_id: str,
        mode: TravelMode = TravelMode.PEEK,
        merge_weight: float = 0.3,
        components: Optional[List[RestorePoint]] = None,
    ) -> Tuple[Optional[FeatureSlice], TravelRecord]:
        slc = self.storage.load(slice_id)
        if slc is None:
            self.logger.error("时空转换失败: 切片 %s 不存在", slice_id)
            return None, TravelRecord(
                travel_id="failed",
                source_slice_id=slice_id,
                mode=mode.value,
                diff_summary={"error": "slice_not_found"},
            )

        if components is None:
            components = [RestorePoint.ALL]

        pre_snapshot_id = None
        if self.savepoint_enabled and mode in (TravelMode.REPLACE, TravelMode.MERGE):
            pre_snapshot_id = self._create_savepoint(slice_id)

        self._travel_counter += 1
        travel_id = f"travel_{self._travel_counter}_{int(time.time())}"

        if mode == TravelMode.REPLACE:
            restored = self._execute_replace(slc, components)
        elif mode == TravelMode.MERGE:
            restored = self._execute_merge(slc, merge_weight, components)
        elif mode == TravelMode.DIFF:
            restored = []
            return slc, TravelRecord(
                travel_id=travel_id,
                source_slice_id=slice_id,
                mode=mode.value,
                pre_snapshot_id=pre_snapshot_id,
                diff_summary=self._compute_diff(slc),
            )
        else:
            return slc, TravelRecord(
                travel_id=travel_id,
                source_slice_id=slice_id,
                mode=mode.value,
                diff_summary={"peek": True, "slice_duration": slc.duration()},
            )

        record = TravelRecord(
            travel_id=travel_id,
            source_slice_id=slice_id,
            mode=mode.value,
            pre_snapshot_id=pre_snapshot_id,
            restored_components=[c.value for c in restored],
        )
        self._travel_history.append(record)
        if len(self._travel_history) > self.max_travel_history:
            self._travel_history.pop(0)

        self.logger.info(
            "时空转换: %s mode=%s components=%d",
            slice_id, mode.value, len(restored)
        )
        return slc, record

    def _create_savepoint(self, for_slice_id: str) -> str:
        savepoint_id = f"savepoint_{int(time.time())}_{for_slice_id}"

        meta_state = {}
        if RestorePoint.FEATURE_INTEGRAL in self._snapshot_callbacks:
            try:
                meta_state["feature_integral"] = self._snapshot_callbacks[
                    RestorePoint.FEATURE_INTEGRAL
                ]()
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        if RestorePoint.GRADIENT_STATE in self._snapshot_callbacks:
            try:
                meta_state["gradient_state"] = self._snapshot_callbacks[
                    RestorePoint.GRADIENT_STATE
                ]()
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        if RestorePoint.DIMENSIONAL_STATE in self._snapshot_callbacks:
            try:
                meta_state["dimensional_state"] = self._snapshot_callbacks[
                    RestorePoint.DIMENSIONAL_STATE
                ]()
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        if RestorePoint.HYPERPARAMS in self._snapshot_callbacks:
            try:
                meta_state["hyperparams"] = self._snapshot_callbacks[
                    RestorePoint.HYPERPARAMS
                ]()
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        if RestorePoint.KNOWLEDGE_GRAPH in self._snapshot_callbacks:
            try:
                meta_state["kg_snapshot"] = self._snapshot_callbacks[
                    RestorePoint.KNOWLEDGE_GRAPH
                ]()
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        sp_slice = FeatureSlice(
            slice_id=savepoint_id,
            slice_type=SliceType.AUTO,
            start_time=time.time(),
            end_time=time.time(),
            label=f"Savepoint before travel to {for_slice_id}",
            metadata={"savepoint_for": for_slice_id, "components": meta_state},
        )
        self.storage.save(sp_slice)
        self._savepoints[savepoint_id] = for_slice_id
        return savepoint_id

    def _execute_replace(
        self, slc: FeatureSlice, components: List[RestorePoint]
    ) -> List[RestorePoint]:
        restored = []

        for comp in components:
            if comp == RestorePoint.ALL:
                sub = [p for p in RestorePoint if p != RestorePoint.ALL]
                return self._execute_replace(slc, sub)

            cb = self._restore_callbacks.get(comp)
            if cb is None:
                continue
            try:
                cb(slc)
                restored.append(comp)
            except Exception as e:
                self.logger.warning("恢复 %s 失败: %s", comp.value, e)

        return restored

    def _execute_merge(
        self, slc: FeatureSlice, weight: float, components: List[RestorePoint]
    ) -> List[RestorePoint]:
        restored = []
        norm_weight = max(0.0, min(1.0, weight))

        for comp in components:
            if comp == RestorePoint.ALL:
                sub = [p for p in RestorePoint if p != RestorePoint.ALL]
                return self._execute_merge(slc, norm_weight, sub)

            if comp == RestorePoint.FEATURE_INTEGRAL and slc.feature_integral is not None:
                cb = self._restore_callbacks.get(comp)
                if cb:
                    try:
                        cb(slc, norm_weight)
                        restored.append(comp)
                    except Exception as e:
                        self.logger.warning("融合 %s 失败: %s", comp.value, e)
            elif comp not in (RestorePoint.FEATURE_INTEGRAL,):
                cb = self._restore_callbacks.get(comp)
                if cb:
                    try:
                        cb(slc)
                        restored.append(comp)
                    except Exception as e:
                        self.logger.warning("恢复 %s 失败: %s", comp.value, e)

        return restored

    def _compute_diff(self, slc: FeatureSlice) -> Dict[str, Any]:
        diff = {}
        if RestorePoint.FEATURE_INTEGRAL in self._snapshot_callbacks:
            try:
                current_integ = self._snapshot_callbacks[RestorePoint.FEATURE_INTEGRAL]()
                if isinstance(current_integ, np.ndarray) and slc.feature_integral is not None:
                    min_len = min(len(current_integ), len(slc.feature_integral))
                    cosine = float(np.dot(
                        current_integ[:min_len], slc.feature_integral[:min_len]
                    ) / (np.linalg.norm(current_integ[:min_len]) * np.linalg.norm(slc.feature_integral[:min_len]) + 1e-8))
                    l2 = float(np.linalg.norm(current_integ[:min_len] - slc.feature_integral[:min_len]))
                    diff["feature_integral"] = {"cosine_sim": cosine, "l2_distance": l2}
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        if RestorePoint.HYPERPARAMS in self._snapshot_callbacks:
            try:
                current_hp = self._snapshot_callbacks[RestorePoint.HYPERPARAMS]()
                diff["hyperparams"] = {
                    "current": current_hp,
                    "slice": {
                        "learning_rate": slc.learning_rate,
                        "momentum": slc.momentum,
                        "overlay_alpha": slc.overlay_alpha,
                    },
                }
            except Exception:
                import traceback; import logging
                get_logger("time_travel_engine").debug('skip: %s', traceback.format_exc()[-120:])
        diff["slice_info"] = {
            "age": slc.age_seconds(),
            "duration": slc.duration(),
            "maturity": slc.maturity_score,
            "phase": slc.gradient_phase,
        }
        return diff

    def rollback(self, savepoint_id: Optional[str] = None) -> bool:
        if savepoint_id is None and self._travel_history:
            last = self._travel_history[-1]
            savepoint_id = last.pre_snapshot_id

        if savepoint_id is None:
            return False

        sp = self.storage.load(savepoint_id)
        if sp is None:
            self.logger.error("回退失败: 保存点 %s 不存在", savepoint_id)
            return False

        if sp.metadata and "components" in sp.metadata:
            for comp_name, comp_data in sp.metadata.get("components", {}).items():
                try:
                    pt = RestorePoint(comp_name)
                    cb = self._restore_callbacks.get(pt)
                    if cb:
                        cb(comp_data)
                except (ValueError, Exception) as e:
                    _logger.debug("rollback 操作失败: %s", e)

        if self._travel_history:
            self._travel_history[-1].rolled_back = True

        self.storage.delete(savepoint_id)
        self._savepoints.pop(savepoint_id, None)
        self.logger.info("已回退到保存点: %s", savepoint_id)
        return True

    def get_travel_history(self, n: int = 20) -> List[Dict[str, Any]]:
        return [
            {
                "travel_id": r.travel_id,
                "source_slice_id": r.source_slice_id,
                "mode": r.mode,
                "timestamp": r.timestamp,
                "restored_components": r.restored_components,
                "rolled_back": r.rolled_back,
            }
            for r in self._travel_history[-n:]
        ]

    def travel_by_time(
        self,
        target_time: float,
        mode: TravelMode = TravelMode.PEEK,
        tolerance: float = 60.0,
    ) -> Tuple[Optional[FeatureSlice], TravelRecord]:
        candidates = self.storage.search(
            time_start=target_time - tolerance,
            time_end=target_time + tolerance,
            limit=1,
        )
        if not candidates:
            return None, TravelRecord(
                travel_id="failed",
                source_slice_id="",
                mode=mode.value,
                diff_summary={"error": "no_slice_at_time", "target": target_time},
            )
        return self.travel(candidates[0].slice_id, mode)

    def atomic_restore(
        self,
        feature_slice_id: str,
        weight_snapshot_id: Optional[str] = None,
        kg_slice_id: Optional[str] = None,
        mode: TravelMode = TravelMode.PEEK,
    ) -> Tuple[Optional[FeatureSlice], TravelRecord]:
        slc, record = self.travel(feature_slice_id, mode)
        record.weight_snapshot_id = weight_snapshot_id
        record.feature_slice_id = feature_slice_id
        record.kg_slice_id = kg_slice_id
        record.restored_components = ["feature_integral"]
        if weight_snapshot_id:
            record.restored_components.append("weight_snapshot")
        if kg_slice_id:
            record.restored_components.append("knowledge_graph")
        return slc, record


__all__ = [
    "TravelMode",
    "RestorePoint",
    "TravelRecord",
    "TimeTravelEngine",
]
