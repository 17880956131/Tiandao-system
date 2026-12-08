from __future__ import annotations
from common.L3_0_base import BaseModule
import json
import logging
import os
import shutil
import tempfile
import time
import zipfile
from typing import Any, Dict, List, Optional

import numpy as np
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .offspring_hatchery import gene_sequence_to_dna
inject_locals(globals(), "core.offspring_hatchery", "gene_sequence_to_dna")
from .environment_health_monitor import EnvironmentHealthMonitor
inject_locals(globals(), "core.environment_health_monitor", "EnvironmentHealthMonitor")

logger = logging.getLogger(__name__)


class ReproductionDesireManager(BaseModule):
    def __init__(self, cognitive_matrix: Optional[Dict[str, Any]] = None,
                 experience_pool: Optional[Dict[str, Any]] = None):
        self._active = True
        self._cognitive = cognitive_matrix or {}
        self._experience = experience_pool or {}
        self._desire_value = 0.0
        self._last_reproduction = 0.0
        self._cooldown_seconds = 5.0
        self._threshold = 0.7
        self._iteration = 0
        self._stagnation_counter = 0
        self._best_accuracy = 0.0
        self._cognitive_reports: List[Dict[str, Any]] = []
        self._offspring_pool_dir = os.path.join(
            tempfile.gettempdir(), "tiandao_offspring")
        self.execution_dir = os.path.join(
            tempfile.gettempdir(), "tiandao_exec")
        os.makedirs(self._offspring_pool_dir, exist_ok=True)
        os.makedirs(self.execution_dir, exist_ok=True)
        self._env = EnvironmentHealthMonitor()

    @property
    def desire_value(self) -> float:
        return self._desire_value

    @property
    def last_reproduction(self) -> float:
        return self._last_reproduction

    @last_reproduction.setter
    def last_reproduction(self, value: float) -> None:
        self._last_reproduction = value

    @property
    def current_iteration(self) -> int:
        return self._iteration

    # ════════════════════════════════════════════════════════
    # 状态控制
    # ════════════════════════════════════════════════════════

    def set_active_state(self, active: bool) -> None:
        self._active = active
        logger.info("reproduction state: %s", "active" if active else "dormant")

    def reset(self) -> None:
        self._desire_value = 0.0
        self._last_reproduction = 0.0
        self._iteration = 0
        self._stagnation_counter = 0
        self._best_accuracy = 0.0
        self._cognitive_reports.clear()
        logger.info("reproduction manager reset")

    # ════════════════════════════════════════════════════════
    # 繁衍欲望量化
    # ════════════════════════════════════════════════════════

    def update_desire(self, cognitive_matrix: Optional[Dict[str, Any]] = None) -> float:
        if cognitive_matrix is not None:
            self._cognitive = cognitive_matrix
        self._iteration += 1

        env_health = self._env.get_health()

        energy_factor = self._calc_energy_factor()
        novelty_factor = self._calc_novelty_factor()
        stagnation_factor = self._calc_stagnation_factor()
        cycle_factor = 0.05

        raw_desire = (
            0.35 * energy_factor +
            0.25 * novelty_factor +
            0.25 * stagnation_factor +
            0.15 * cycle_factor
        )

        self._desire_value = raw_desire * env_health

        if self._env.in_survival_mode or env_health < 0.2:
            self._desire_value = 0.0
            self._run_survival_maintenance()

        in_cooldown = (time.time() - self._last_reproduction) < self._cooldown_seconds
        if in_cooldown:
            self._desire_value *= 0.1
        if not self._active:
            self._desire_value *= 0.0

        self._desire_value = max(0.0, min(1.0, self._desire_value))
        return self._desire_value

    def check_reproduction_condition(self,
                                     cognitive_matrix: Optional[Dict[str, Any]] = None
                                     ) -> bool:
        self.update_desire(cognitive_matrix)
        if not self._active:
            return False
        return self._desire_value > self._threshold

    def _calc_energy_factor(self) -> float:
        if not self._cognitive:
            return 0.5
        energies = None
        if isinstance(self._cognitive, dict):
            en = self._cognitive.get('energies', None)
            if en and isinstance(en, dict):
                energies = en
        if energies is None:
            return 0.5
        vals = [v for v in energies.values() if isinstance(v, (int, float))]
        if not vals:
            return 0.5
        avg = sum(vals) / len(vals)
        return min(1.0, avg / 10.0)

    def _calc_novelty_factor(self) -> float:
        if isinstance(self._experience, dict):
            return float(self._experience.get('novelty_ratio', 0.0))
        return 0.0

    def _calc_stagnation_factor(self) -> float:
        factor = min(1.0, self._stagnation_counter / 50.0)
        return factor

    def report_performance(self, accuracy: float) -> None:
        if accuracy > self._best_accuracy + 0.001:
            self._best_accuracy = accuracy
            self._stagnation_counter = 0
        else:
            self._stagnation_counter += 1

    # ════════════════════════════════════════════════════════
    # 环境健康 + 生存模式
    # ════════════════════════════════════════════════════════

    def _run_survival_maintenance(self) -> None:
        if self._env.survival_mode_duration > 60 and self._env.survival_mode_duration % 30 < 5:
            self._env.run_maintenance()

    def get_environment_health(self) -> float:
        return self._env.get_health()

    def get_environment_metrics(self) -> Dict[str, Any]:
        return self._env.get_raw_metrics()

    @property
    def in_survival_mode(self) -> bool:
        return self._env.in_survival_mode

    # ════════════════════════════════════════════════════════
    # 认知冲突解决
    # ════════════════════════════════════════════════════════

    def _calculate_cognitive_conflict(self,
                                       matrix: Dict[str, Any]) -> float:
        energies = matrix.get('energies', {})
        if not energies:
            return 0.0
        vals = [v for v in energies.values() if isinstance(v, (int, float))]
        if len(vals) < 2:
            return 0.0
        arr = np.array(vals)
        normalized = arr / (np.max(arr) + 1e-8)
        conflict = float(np.std(normalized))
        return round(conflict, 4)

    def resolve_cognitive_conflict(self,
                                    parent_matrix: Dict[str, Any],
                                    child_matrix: Dict[str, Any]
                                    ) -> Dict[str, Any]:
        resolved = {}

        p_energies = parent_matrix.get('energies', {})
        c_energies = child_matrix.get('energies', {})
        all_keys = set(p_energies.keys()) | set(c_energies.keys())
        merged = {}
        for k in all_keys:
            pv = float(p_energies.get(k, 0))
            cv = float(c_energies.get(k, 0))
            merged[k] = round(0.6 * pv + 0.4 * cv, 4)
        resolved['energies'] = merged

        p_conflict = self._calculate_cognitive_conflict(parent_matrix)
        c_conflict = self._calculate_cognitive_conflict(child_matrix)
        if c_conflict < p_conflict:
            resolved['structure'] = child_matrix.get('structure',
                                                      parent_matrix.get('structure', 'merged'))
        else:
            resolved['structure'] = parent_matrix.get('structure', 'flat')

        return resolved

    # ════════════════════════════════════════════════════════
    # 认知摘要提取
    # ════════════════════════════════════════════════════════

    def _extract_cognitive_summary(self,
                                    matrix: Dict[str, Any]
                                    ) -> Dict[str, Any]:
        energies = matrix.get('energies', {})
        energy_history = matrix.get('energy_history', [])
        if not energy_history:
            energy_history = list(energies.values())

        dominant_freq = 0.0
        if len(energy_history) >= 8:
            arr = np.array(energy_history[-128:], dtype=np.float32)
            fft = np.abs(np.fft.rfft(arr))
            if len(fft) > 0:
                dominant_freq = float(np.argmax(fft))

        kg = matrix.get('knowledge_graph', {})
        base_concepts = []
        if isinstance(kg, dict):
            root_n = kg.get('root_nodes', 3)
            for i in range(min(root_n, 5)):
                base_concepts.append(f"concept_{i}")

        return {
            'dominant_freq': dominant_freq,
            'energy_history': energy_history[-100:],
            'base_concepts': base_concepts,
            'mean_energy': float(np.mean(list(energies.values()))) if energies else 0.0,
            'structure': matrix.get('structure', 'flat'),
        }

    # ════════════════════════════════════════════════════════
    # 认知报告接收
    # ════════════════════════════════════════════════════════

    def receive_cognitive_report(self, report: Dict[str, Any]) -> None:
        report['_received_at'] = time.time()
        self._cognitive_reports.append(report)
        if len(self._cognitive_reports) > 100:
            self._cognitive_reports = self._cognitive_reports[-50:]

        acc = None
        metrics = report.get('performance_metrics', {})
        if isinstance(metrics, dict):
            acc = metrics.get('accuracy', None)
        if acc is not None:
            self.report_performance(float(acc))

        logger.info("cognitive report received: model=%s reports=%d",
                     report.get('model_name', '?'),
                     len(self._cognitive_reports))

    # ════════════════════════════════════════════════════════
    # 模型打包为隔离压缩包
    # ════════════════════════════════════════════════════════

    def package_model(self, model: Any,
                      name: str,
                      cognitive_matrix: Optional[Dict[str, Any]] = None,
                      dna_only: bool = True
                      ) -> str:
        cog = cognitive_matrix or self._cognitive

        gene_seq = []
        weights = []
        if hasattr(model, 'encode'):
            gene_seq = model.encode()
        if hasattr(model, 'get_weights'):
            weights = model.get_weights()
        elif hasattr(model, 'gene_sequence'):
            gene_seq = model.gene_sequence

        arch_type = getattr(model, 'arch_type', 'mlp')

        if dna_only and gene_seq:
            return self._package_dna_offspring(
                gene_seq, name, arch_type, cog,
                getattr(model, 'input_shape', (16, 16, 3)),
                getattr(model, 'output_classes', 10))

        return self._package_full_offspring(
            gene_seq, weights, name, arch_type, cog,
            getattr(model, 'input_shape', (16, 16, 3)),
            getattr(model, 'output_classes', 10))

    def _package_dna_offspring(self, gene_seq: List[Dict],
                                name: str,
                                arch_type: str,
                                cog: Dict[str, Any],
                                input_shape: tuple,
                                output_classes: int) -> str:
        dna = gene_sequence_to_dna(gene_seq, arch_type)

        tmpdir = tempfile.mkdtemp(prefix=f"offspring_dna_{name}_")

        dna_path = os.path.join(tmpdir, "dna.json")
        with open(dna_path, 'w', encoding='utf-8') as f:
            json.dump(dna, f, default=str, ensure_ascii=False)

        summary = self._extract_cognitive_summary(cog)
        seed_path = os.path.join(tmpdir, "cognitive_seed.json")
        with open(seed_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, default=str, ensure_ascii=False)

        config = {
            'name': name, 'timestamp': time.time(),
            'arch_type': arch_type,
            'input_shape': list(input_shape),
            'output_classes': output_classes,
            'parent_desire': self._desire_value,
            'dna_size': dna.get('metadata', {}).get('dna_size', '?'),
            'packaging': 'dna_only',
        }
        config_path = os.path.join(tmpdir, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, default=str, ensure_ascii=False)

        zip_path = os.path.join(self._offspring_pool_dir, f"{name}.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(dna_path, "dna.json")
            zf.write(seed_path, "cognitive_seed.json")
            zf.write(config_path, "config.json")

        shutil.rmtree(tmpdir, ignore_errors=True)
        size_kb = os.path.getsize(zip_path) / 1024
        logger.info("offspring DNA packaged: '%s' → %s (%.2f KB, weights excluded)",
                     name, zip_path, size_kb)
        return zip_path

    def _package_full_offspring(self, gene_seq: List[Dict],
                                 weights: list, name: str,
                                 arch_type: str, cog: Dict,
                                 input_shape: tuple,
                                 output_classes: int) -> str:
        tmpdir = tempfile.mkdtemp(prefix=f"offspring_{name}_")

        gene_path = os.path.join(tmpdir, "gene_sequence.json")
        with open(gene_path, 'w', encoding='utf-8') as f:
            json.dump(gene_seq, f, default=str, ensure_ascii=False)

        weight_path = os.path.join(tmpdir, "weights.npy")
        if weights:
            np.save(weight_path, np.concatenate(
                [np.asarray(w).ravel() for w in weights])
                if isinstance(weights, (list, tuple)) else np.asarray(weights))
        else:
            np.save(weight_path, np.zeros(1, dtype=np.float32))

        summary = self._extract_cognitive_summary(cog)
        seed_path = os.path.join(tmpdir, "cognitive_seed.json")
        with open(seed_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, default=str, ensure_ascii=False)

        config = {
            'name': name, 'timestamp': time.time(),
            'arch_type': arch_type,
            'input_shape': list(input_shape),
            'output_classes': output_classes,
            'parent_desire': self._desire_value,
            'packaging': 'full',
        }
        config_path = os.path.join(tmpdir, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, default=str, ensure_ascii=False)

        zip_path = os.path.join(self._offspring_pool_dir, f"{name}.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(gene_path, "gene_sequence.json")
            zf.write(weight_path, "weights.npy")
            zf.write(seed_path, "cognitive_seed.json")
            zf.write(config_path, "config.json")

        shutil.rmtree(tmpdir, ignore_errors=True)
        size_kb = os.path.getsize(zip_path) / 1024
        logger.info("offspring full packaged: '%s' → %s (%.1f KB)",
                     name, zip_path, size_kb)
        return zip_path

    # ════════════════════════════════════════════════════════
    # 传输 + 隔离执行
    # ════════════════════════════════════════════════════════

    def transfer_and_execute(self, zip_path: str,
                             exec_env: str) -> Dict[str, Any]:
        exec_dir = os.path.join(self.execution_dir, exec_env)
        os.makedirs(exec_dir, exist_ok=True)

        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(exec_dir)
        except Exception as e:
            return {'success': False, 'error': str(e)}

        is_dna = os.path.exists(os.path.join(exec_dir, "dna.json"))

        cognitive_seed = {}
        seed_path = os.path.join(exec_dir, "cognitive_seed.json")
        if os.path.exists(seed_path):
            with open(seed_path, 'r') as f:
                cognitive_seed = json.loads(f.read())

        weights_loaded = False
        weight_size = 0
        if not is_dna:
            weights_filename = "weights.npy"
            try:
                from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
                wr = WeightRegistry()
                wr.load()
                path = wr.resolve_data("reproduction_weights")
                if path:
                    weights_filename = os.path.basename(path)
            except Exception as e:
                logger.warning("transfer_and_execute 执行失败: %s", e)
            weights_path = os.path.join(exec_dir, weights_filename)
            weights_loaded = os.path.exists(weights_path)
            weight_size = os.path.getsize(weights_path) if weights_loaded else 0

        return {
            'success': True,
            'exec_dir': exec_dir,
            'cognitive_seed': cognitive_seed,
            'is_dna_package': is_dna,
            'weights_loaded': weights_loaded,
            'weight_size': weight_size,
        }

    def test_model_performance(self, exec_dir: str) -> Dict[str, Any]:
        gene_path = os.path.join(exec_dir, "gene_sequence.json")
        layers_count = 0
        if os.path.exists(gene_path):
            with open(gene_path, 'r') as f:
                gene = json.loads(f.read())
                layers_count = len([g for g in gene
                                   if isinstance(g, dict) and 'type' in g])

        weights_path = os.path.join(exec_dir, "weights.npy")
        params = 0
        if os.path.exists(weights_path):
            w = np.load(weights_path)
            params = len(w)

        latency = 1.0 + layers_count * 0.1
        accuracy = 0.5 + min(layers_count * 0.03, 0.4) + np.random.random() * 0.1

        return {
            'success': True,
            'layers': layers_count,
            'params': params,
            'latency_ms': round(latency, 2),
            'accuracy_estimate': round(accuracy, 4),
            'exec_dir': exec_dir,
        }

    # ════════════════════════════════════════════════════════
    # 状态摘要
    # ════════════════════════════════════════════════════════

    def get_status(self) -> Dict[str, Any]:
        in_cooldown = (time.time() - self._last_reproduction) < self._cooldown_seconds
        env_metrics = self._env.get_raw_metrics()
        return {
            'active': self._active,
            'desire_value': self._desire_value,
            'threshold': self._threshold,
            'is_in_cooldown': in_cooldown,
            'cooldown_remaining': max(0.0, self._cooldown_seconds -
                                       (time.time() - self._last_reproduction)),
            'iteration': self._iteration,
            'stagnation_counter': self._stagnation_counter,
            'best_accuracy': self._best_accuracy,
            'reports_received': len(self._cognitive_reports),
            'offspring_pool_dir': self._offspring_pool_dir,
            'execution_dir': self.execution_dir,
            'should_reproduce': (self._desire_value > self._threshold and
                                 not in_cooldown and self._active),
            'environment_health': env_metrics.get('available', True),
            'in_survival_mode': self._env.in_survival_mode,
            'survival_duration': self._env.survival_mode_duration,
        }
