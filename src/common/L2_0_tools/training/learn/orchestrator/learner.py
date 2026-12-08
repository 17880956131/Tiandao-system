from __future__ import annotations

import json
import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L2_0_tools.training.learn.orchestrator.sensory import SensoryMixin
from common.L1_0_definitions.types.learn.orchestrator.types import LearnPhase, LearnTrace
from common.L3_0_base.base.module.system_registry import get_system

_logger = get_logger("learn_orchestrator")
_l = logging.getLogger(__name__)


def config_get(section: str, key: str, default: Any = None) -> Any:
    """从 L1 ConfigManager 获取配置（避免 L2→L5 反向依赖）"""
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config(section)
        if isinstance(cfg, dict):
            if section in cfg and isinstance(cfg[section], dict):
                return cfg[section].get(key, default)
            return cfg.get(key, default)
        return default
    except Exception:
        return default


class LearnerMixin(SensoryMixin):
    _trainer: Any
    _unified_training: Any
    _continuous_learner: Any
    _auto_train_thread: Optional[threading.Thread]
    _auto_train_running: bool
    _closed_loop_orchestrator: Any
    _auto_cycles: int

    def get_trainer_state(self) -> Dict[str, Any]:
        if self._trainer is not None and hasattr(self._trainer, "get_state"):
            return self._trainer.get_state()
        return {"step": 0, "is_learning": False}

    def get_continuous_learner(self):
        return self._continuous_learner

    def start_auto_train(self, interval_s: float = None):
        if interval_s is None:
            interval_s = config_get('training', 'learn_orchestrator_interval_s', default=5.0)
        if self._auto_train_running:
            return
        self._auto_train_running = True
        self._auto_train_thread = threading.Thread(
            target=self._auto_train_loop,
            args=(interval_s,),
            daemon=True,
        )
        self._auto_train_thread.start()
        _logger.info("[learn] 后台自动训练启动 interval=%.1fs", interval_s)

        if self._closed_loop_orchestrator is not None:
            try:
                self._closed_loop_orchestrator._system = self
                self._closed_loop_orchestrator.start(interval_s=max(3.0, interval_s * 0.8))
                _logger.info("[learn] 闭环编排器已启动 — 四环统一调度运行中")
            except Exception as e:
                _logger.debug("[learn] 闭环编排器启动跳过: %s", e)

    def _auto_train_loop(self, interval_s: float):
        while self._auto_train_running:
            try:
                sensory = self._get_real_sensory()
                if sensory is not None and not np.all(sensory == 0):
                    if self._trainer is not None:
                        self._trainer.train_step(sensory)
                    if self._unified_training is not None:
                        self._unified_training.unified_train_step(sensory)
                goals = self.pop_emerging_goals()
                if goals:
                    self.run_batch(goals, cycles_per_goal=1)
                else:
                    env_sensory = self._get_real_sensory()
                    if env_sensory is not None:
                        self._phase_consciousness("auto_train", env_sensory, None)
                self._maybe_apply_meta_learning()
                self._maybe_reflect()
            except Exception as e:
                _logger.debug("[auto_train] 周期异常: %s", e)
            # [P515] 活动层降频门控：任务存在时学习循环间隔放大（可降频，不杀）
            try:
                from common.L4_0_engines.infra.activity_task_scheduler import (
                    get_activity_task_scheduler,
                )
                _scale = get_activity_task_scheduler().interval_scale("learn")
            except Exception:  # noqa: BLE001 — L8 降级：调度器不可用不阻断学习循环
                _scale = 1.0
            time.sleep(interval_s * _scale)

    def _stop_auto_train(self):
        self._auto_train_running = False
        if self._auto_train_thread is not None:
            self._auto_train_thread.join(timeout=2)
        _logger.info("[learn] 后台自动训练已停止")

    def _retrain_from_verification_failure(self, sensory_input, consistency: float):
        if self._trainer is None or sensory_input is None:
            return
        try:
            severity = 1.0 - max(0.0, min(1.0, consistency))
            boost_lr = self._trainer._lr * (1.0 + severity * 2.0)
            original_lr = self._trainer._lr
            self._trainer._lr = min(boost_lr, 0.05)
            for _ in range(max(1, int(severity * 5))):
                self._trainer.train_step(sensory_input)
            self._trainer._lr = original_lr
            _logger.debug("[learn] 验证失败重训: consistency=%.3f severity=%.2f steps=%d",
                          consistency, severity, max(1, int(severity * 5)))
        except Exception as e:
            _logger.warning("_retrain_from_verification_failure 操作失败: %s", e)

    def _maybe_apply_meta_learning(self):
        try:
            sys = get_system()
            if sys is None:
                return
            meta = getattr(sys, 'meta_modulator', None)
            if meta is None:
                return
            if not hasattr(meta, 'step'):
                return
            sensory = self._get_real_sensory()
            if sensory is not None:
                meta.step(sensory)
        except Exception as e:
            _logger.warning("_maybe_apply_meta_learning 操作失败: %s", e)

    def _maybe_reflect(self):
        try:
            sys = get_system()
            if sys is None:
                return
            reflection = getattr(sys, 'reflection_engine', None)
            if reflection is None:
                return
            if not hasattr(reflection, 'reflect'):
                return
            if self._trainer is not None and hasattr(self._trainer, 'last_train_error'):
                err = self._trainer.last_train_error
                if err and getattr(err, 'get', lambda *a: 0)('loss', 0) > 0.5:
                    reflection.reflect(error=err,
                                       context=f"auto_train_cycle_{self._auto_cycles}")
        except Exception as e:
            _logger.warning("_maybe_reflect 操作失败: %s", e)

    def _extract_attention_from_model(self) -> Optional[np.ndarray]:
        try:
            if self._trainer is None:
                return None
            model = getattr(self._trainer, '_core_model', None)
            if model is None:
                return None
            la = getattr(model, 'last_attention', None)
            if not la:
                return None
            aw = la.get("weights")
            if aw is None:
                return None
            aw_np = aw.detach().cpu().numpy()
            aw_flat = aw_np.mean(axis=(0, 1)).flatten()
            target_dim = 128
            if len(aw_flat) > target_dim:
                aw_flat = aw_flat[:target_dim]
            else:
                aw_flat = np.pad(aw_flat, (0, target_dim - len(aw_flat)))
            return aw_flat.astype(np.float32)
        except Exception:
            return None

    def _get_verification_stability(self) -> float:
        try:
            if self._trainer is None:
                return 0.5
            model = getattr(self._trainer, '_core_model', None)
            if model is None:
                return 0.5
            lv = getattr(model, 'last_verification', None)
            if not lv:
                return 0.5
            return float(lv.get('stability_index', 0.5))
        except Exception:
            return 0.5

    def _get_beta_coefficient(self) -> float:
        try:
            if self._trainer is None:
                return 1.0
            model = getattr(self._trainer, '_core_model', None)
            if model is None:
                return 1.0
            lv = getattr(model, 'last_verification', None)
            if not lv:
                return 1.0
            return float(lv.get('beta_coefficient', 1.0))
        except Exception:
            return 1.0

    def run_batch(self, goals: List[str], cycles_per_goal: int = 1) -> List[LearnTrace]:
        traces = []
        for goal in goals:
            for i in range(cycles_per_goal):
                src = "explore" if i == 0 else "deepen"
                trace = self.run_learn_cycle(goal, source_type=src)
                traces.append(trace)
                self.save_trace(trace)
                time.sleep(1.0)
        return traces

    def save_trace(self, trace: LearnTrace, path: Optional[str] = None) -> str:
        import os
        if path is None:
            out_dir = os.path.join(self._data_dir, "learn")
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"learn_trace_{int(time.time())}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(trace.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    def _collect_trace_stats(self, trace: LearnTrace):
        for phase in trace.phases:
            if phase.name == "FETCH" and "triples" in phase.output:
                trace.total_triples_injected += phase.output["triples"]
            if phase.name == "FETCH" and "concepts" in phase.output:
                trace.total_concepts_learned += len(phase.output["concepts"])
            if phase.name == "PERCEPTION" and "concepts" in phase.output:
                trace.total_concepts_learned += len(phase.output["concepts"])
            if phase.name == "CONSCIOUSNESS" and "energy" in phase.output:
                trace.consciousness_energy = phase.output["energy"]
        if self._integrated_consciousness is not None:
            try:
                trace.memory_narrative = self._integrated_consciousness.get_memory_narrative() or ""
            except Exception as e:
                _l.debug("learn-8: %s", e)
        if self._kg is not None:
            try:
                trace.kg_nodes = self._kg.get_entity_count() if hasattr(self._kg, "get_entity_count") else 0
                trace.kg_edges = self._kg.get_edge_count() if hasattr(self._kg, "get_edge_count") else 0
            except Exception as e:
                _l.debug("learn-9: %s", e)

    def shutdown(self):
        self._stop_auto_train()
        if self._tianshu is not None:
            try:
                self._tianshu.snapshot()
                self._tianshu.shutdown()
            except Exception as e:
                _l.debug("learn-10: %s", e)
        if self._web_storage is not None:
            try:
                pass
            except Exception as e:
                _l.debug("learn-11: %s", e)
        _logger.info("[learn] 学习编排器已关闭")

    def get_kg_stats(self) -> Dict[str, Any]:
        stats = {}
        if self._kg is not None:
            try:
                stats["kg"] = {
                    "entities": self._kg.get_entity_count() if hasattr(self._kg, "get_entity_count") else "?",
                    "relations": self._kg.get_edge_count() if hasattr(self._kg, "get_edge_count") else "?",
                }
            except Exception:
                stats["kg"] = {"status": "query_failed"}
        if self._tianshu is not None:
            try:
                stats["tianshu"] = self._tianshu.get_stats()
            except Exception:
                stats["tianshu"] = {"status": "query_failed"}
        if self._web_storage is not None:
            try:
                stats["web_events"] = self._web_storage.get_statistics()
            except Exception:
                stats["web_events"] = {"status": "query_failed"}
        return stats
