# -*- coding: utf-8 -*-
import numpy as np
import time
import uuid
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
from enum import Enum
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base import BaseModule

from .feature import FeatureSlice, SliceStorage, SliceType
from ..time.travel_engine import TimeTravelEngine
from .composer import SliceComposer
from common.L1_0_definitions.constants.path_constants import resolve_rel


class AutoSlicePolicy(Enum):
    ON_PHASE_CHANGE = "on_phase_change"
    ON_MATURITY = "on_maturity"
    ON_CONCEPT_START = "on_concept_start"
    ON_ERROR = "on_error"
    PERIODIC = "periodic"
    ON_ENERGY_SURGE = "on_energy_surge"
    ON_DIMENSION_CHANGE = "on_dimension_change"


@dataclass
class SliceManagerState:
    total_slices: int = 0
    pending_compression: int = 0
    last_auto_slice_time: float = 0.0
    last_periodic_slice_time: float = 0.0
    auto_slice_count: int = 0
    compression_count: int = 0
    current_concept: Optional[str] = None
    previous_phase: str = "unknown"


class SliceManager(BaseModule):
    """
    切片自动化管理与检索

    功能：
    1. 自动创建切片（相位变化/成熟度/能量突变/维度变化时触发）
    2. 切片压缩（稳定期冗余切片合并）
    3. 多维度检索（时间/概念/能量/相位）
    4. 与元学习调制器集成
    5. 与知识图谱快照同步
    6. 与天时（历史时间轴）对齐
    """

    def __init__(
        self,
        storage=None,
        data_dir: str = None,
        periodic_interval: float = 300.0,
        auto_slice_enabled: bool = True,
        compression_enabled: bool = True,
        max_slices_before_compression: int = 500,
        compression_max_age: float = 3600.0,
    ):
        super().__init__(name='SliceManager')
        if data_dir is None:
            data_dir = resolve_rel("feature_slices", "data/slices")
        self.storage = storage
        self.data_dir = data_dir
        self.periodic_interval = periodic_interval
        self.auto_slice_enabled = auto_slice_enabled
        self.compression_enabled = compression_enabled
        self.max_slices_before_compression = max_slices_before_compression
        self.compression_max_age = compression_max_age

        self.travel_engine = TimeTravelEngine(storage)
        self.composer = SliceComposer(storage)

        self._state = SliceManagerState()
        self._state.last_auto_slice_time = time.time()

        self._kg_snapshot_callback = None
        self._weight_snapshot_callback = None
        self._chronology_callback = None
        self._web_learning_callback = None
        self._prev_integ_norm = 0.0
        self._prev_energy = 0.0
        self._prev_dim = 512

    def set_kg_snapshot_callback(self, callback):
        self._kg_snapshot_callback = callback

    def set_weight_snapshot_callback(self, callback):
        self._weight_snapshot_callback = callback

    def set_chronology_callback(self, callback):
        self._chronology_callback = callback

    def set_web_learning_callback(self, callback):
        self._web_learning_callback = callback

    def tick(
        self,
        meta_state: Any,
        features: Optional[np.ndarray] = None,
        concept_name: Optional[str] = None,
        force_slice: bool = False,
    ) -> Optional[FeatureSlice]:
        if not self.auto_slice_enabled and not force_slice:
            return None

        gs = getattr(meta_state, "gradient_state", None)
        integ_s = getattr(meta_state, "integral_state", None)
        dim_s = getattr(meta_state, "dimensional_state", None)

        if gs is None:
            return None

        current_phase = getattr(gs, "phase", "unknown")
        current_integ_norm = getattr(integ_s, "integ_norm", 0.0) if integ_s else 0.0
        current_maturity = getattr(integ_s, "maturity_score", 0.0) if integ_s else 0.0
        current_dim = getattr(dim_s, "current_dim", 512) if dim_s else 512

        energy = 0.5
        dominant_freq = None
        if hasattr(meta_state, "gradient_state") and meta_state.gradient_state is not None:
            energy = meta_state.gradient_state.gradient_norm % 1.0

        trigger = None

        if force_slice:
            trigger = SliceType.MANUAL
        elif current_phase != self._state.previous_phase:
            trigger = SliceType.PHASE_TRANSITION
        elif concept_name is not None and concept_name != self._state.current_concept:
            trigger = SliceType.CONCEPT_START
        elif current_maturity > 0.7 and self._state.previous_phase != "maturity":
            trigger = SliceType.MATURITY
        elif abs(energy - self._prev_energy) > 0.3:
            trigger = SliceType.AUTO
        elif current_dim != self._prev_dim:
            trigger = SliceType.AUTO
        else:
            now = time.time()
            if now - self._state.last_periodic_slice_time > self.periodic_interval:
                trigger = SliceType.PERIODIC

        if trigger is None:
            self._state.previous_phase = current_phase
            self._prev_integ_norm = current_integ_norm
            self._prev_energy = energy
            self._prev_dim = current_dim
            self._state.current_concept = concept_name
            self._check_active_learning(meta_state, concept_name)
            return None

        slice_id = f"slice_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"

        feature_integral = None
        feature_integral_weighted = None
        if integ_s is not None:
            feature_integral = getattr(integ_s, "z_integ", None)
            feature_integral_weighted = getattr(integ_s, "z_weighted_integ", None)
            if feature_integral is not None:
                feature_integral = np.asarray(feature_integral, dtype=np.float32).copy()
            if feature_integral_weighted is not None:
                feature_integral_weighted = np.asarray(
                    feature_integral_weighted, dtype=np.float32
                ).copy()

        feature_avg = np.asarray(features, dtype=np.float32).copy() if features is not None else None

        eigenvalue_spectrum = None
        if integ_s is not None:
            eigenvalue_spectrum = getattr(integ_s, "eigenvalue_spectrum", None)
            if eigenvalue_spectrum is not None:
                eigenvalue_spectrum = np.asarray(eigenvalue_spectrum, dtype=np.float32).copy()

        dim_importance = None
        dim_energy = None
        if dim_s is not None:
            dim_importance = getattr(dim_s, "dim_importance", None)
            dim_energy = getattr(dim_s, "dim_energy", None)
            if dim_importance is not None:
                dim_importance = np.asarray(dim_importance, dtype=np.float32).copy()
            if dim_energy is not None:
                dim_energy = np.asarray(dim_energy, dtype=np.float32).copy()

        kg_id = None
        if self._kg_snapshot_callback:
            try:
                kg_id = self._kg_snapshot_callback()
            except Exception:
                import traceback; import logging
                get_logger("slice_manager").debug('skip: %s', traceback.format_exc()[-120:])
        weight_id = None
        if self._weight_snapshot_callback:
            try:
                weight_id = self._weight_snapshot_callback()
            except Exception:
                import traceback; import logging
                get_logger("slice_manager").debug('skip: %s', traceback.format_exc()[-120:])
        now = time.time()
        jdn = 0.0
        if self._chronology_callback:
            try:
                jdn = self._chronology_callback()
            except Exception:
                import traceback; import logging
                get_logger("slice_manager").debug('skip: %s', traceback.format_exc()[-120:])
        concepts = []
        if concept_name:
            concepts.append(concept_name)
        if gs and hasattr(gs, "phase"):
            pass

        slice_label = ""
        if trigger == SliceType.PHASE_TRANSITION:
            slice_label = f"{self._state.previous_phase} → {current_phase}"
        elif trigger == SliceType.CONCEPT_START and concept_name:
            slice_label = f"概念开始: {concept_name}"
        elif trigger == SliceType.MATURITY:
            slice_label = f"成熟度达标: {current_maturity:.2f}"

        tags = []
        if concept_name:
            tags.append(concept_name)
        if current_phase:
            tags.append(current_phase)

        slc = FeatureSlice(
            slice_id=slice_id,
            slice_type=trigger,
            start_time=self._state.last_auto_slice_time,
            end_time=now,
            ts_start_jdn=0.0,
            ts_end_jdn=jdn,
            feature_integral=feature_integral,
            feature_integral_weighted=feature_integral_weighted,
            feature_avg=feature_avg,
            integ_norm=current_integ_norm,
            energy_profile=energy,
            gradient_norm=gs.gradient_norm if gs else 0.0,
            gradient_phase=current_phase,
            learning_rate=getattr(meta_state, "learning_rate", 0.01),
            momentum=getattr(meta_state, "momentum", 0.9),
            overlay_alpha=getattr(meta_state, "overlay_alpha", 0.3),
            current_dim=current_dim,
            effective_dim=getattr(integ_s, "effective_dim", 0) if integ_s else 0,
            explained_variance=getattr(integ_s, "explained_variance", 0.0) if integ_s else 0.0,
            eigenvalue_spectrum=eigenvalue_spectrum,
            dominant_freq=dominant_freq,
            key_concepts=concepts,
            kg_snapshot_id=kg_id,
            weight_snapshot_id=weight_id,
            dim_importance_snapshot=dim_importance,
            dim_energy_snapshot=dim_energy,
            maturity_score=current_maturity,
            label=slice_label,
            tags=tags,
        )

        success = self.storage.save(slc)

        self._state.previous_phase = current_phase
        self._state.prev_integ_norm = current_integ_norm
        self._state.prev_energy = energy
        self._state.prev_dim = current_dim
        self._state.current_concept = concept_name
        self._state.last_auto_slice_time = now
        self._state.total_slices = self.storage.count()
        self._state.auto_slice_count += 1

        if trigger == SliceType.PERIODIC:
            self._state.last_periodic_slice_time = now

        if self.compression_enabled:
            self._maybe_compress()

        if success:
            self.logger.debug(
                "自动切片: %s type=%s concepts=%s",
                slice_id, trigger.value, concepts
            )

        return slc if success else None

    def _maybe_compress(self):
        total = self.storage.count()
        if total < self.max_slices_before_compression:
            return

        candidates = self.storage.search(
            gradient_phase="consolidation",
            max_maturity=0.3,
            limit=50,
        )

        if len(candidates) < 5:
            return

        candidates.sort(key=lambda s: s.created_at)
        stale = [s for s in candidates if s.age_seconds() > self.compression_max_age]

        if len(stale) >= 5:
            stale.sort(key=lambda s: s.start_time)
            group = stale[:5]
            composite, _ = self.composer.concatenate([s.slice_id for s in group])

            for s in group:
                self.storage.delete(s.slice_id)

            self._state.compression_count += 1
            self.logger.info(
                "压缩 %d 个切片 → 复合切片 %s", len(group),
                composite.slice_id if composite else "failed"
            )

    def _check_active_learning(self, meta_state: Any, concept_name: Optional[str] = None):
        if self._web_learning_callback is None:
            return
        integ_s = getattr(meta_state, "integral_state", None)
        if integ_s is None:
            return
        if not hasattr(integ_s, "should_trigger_active_learning"):
            return
        if not integ_s.should_trigger_active_learning():
            return
        if not concept_name:
            return
        try:
            self._web_learning_callback(concept_name, "active_learning_triggered", meta_state)
        except Exception as e:
            self.logger.warning("联网学习回调失败: %s", e)

    def create_snapshot(
        self,
        meta_state: Any,
        features: Optional[np.ndarray] = None,
        concept_name: Optional[str] = None,
        label: str = "",
    ) -> Optional[str]:
        slc = self.tick(meta_state, features, concept_name, force_slice=True)
        if slc is None:
            return None
        if label:
            slc.label = label
            slc.slice_type = SliceType.MANUAL
            self.storage.save(slc)
        return slc.slice_id

    def query_slices(
        self,
        time_start: Optional[float] = None,
        time_end: Optional[float] = None,
        concept: Optional[str] = None,
        phase: Optional[str] = None,
        min_maturity: Optional[float] = None,
        min_energy: Optional[float] = None,
        limit: int = 100,
    ) -> List[FeatureSlice]:
        concepts = [concept] if concept else None
        return self.storage.search(
            time_start=time_start,
            time_end=time_end,
            concepts=concepts,
            min_maturity=min_maturity,
            min_energy=min_energy,
            gradient_phase=phase,
            limit=limit,
        )

    def get_concept_trajectory(self, concept_name: str) -> List[Dict[str, Any]]:
        slices = self.storage.search(concepts=[concept_name], limit=500)
        slices.sort(key=lambda s: s.start_time)
        return [
            {
                "time": s.start_time,
                "integ_norm": s.integ_norm,
                "maturity": s.maturity_score,
                "gradient_norm": s.gradient_norm,
                "phase": s.gradient_phase,
                "dim": s.current_dim,
            }
            for s in slices
        ]

    def get_state_summary(self) -> Dict[str, Any]:
        stats = self.storage.get_statistics()
        return {
            "storage": stats,
            "manager": {
                "total_slices": self._state.total_slices,
                "auto_slice_count": self._state.auto_slice_count,
                "compression_count": self._state.compression_count,
                "current_concept": self._state.current_concept,
                "previous_phase": self._state.previous_phase,
                "auto_slice_enabled": self.auto_slice_enabled,
                "periodic_interval": self.periodic_interval,
            },
            "travel_history": self.travel_engine.get_travel_history(10),
        }


__all__ = [
    "AutoSlicePolicy",
    "SliceManagerState",
    "SliceManager",
]
