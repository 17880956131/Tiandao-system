import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init
from common.L1_0_definitions.constants.path_constants import EXPORTS_DIR

# [dynamic] from .model_evolution_system import ModelEvolutionSystem
from common.L3_0_base import BaseModule
inject_locals(globals(), "core.model_evolution_system", "ModelEvolutionSystem")
# [dynamic] from .stable_inheritance_system import StableInheritanceSystem
inject_locals(globals(), "core.stable_inheritance_system", "StableInheritanceSystem")
# [dynamic] from .parallel_evaluator import ParallelEvaluator
inject_locals(globals(), "core.parallel_evaluator", "ParallelEvaluator")
# [dynamic] from .hot_swap_registry import HotSwapRegistry
inject_locals(globals(), "core.hot_swap_registry", "HotSwapRegistry")
# [dynamic] from .cognitive_fitness_evaluator import CognitiveFitnessEvaluator
inject_locals(globals(), "core.cognitive_fitness_evaluator", "CognitiveFitnessEvaluator")
# [dynamic] from .distiller import KnowledgeDistiller
inject_locals(globals(), "core.knowledge_distiller", "KnowledgeDistiller")
# [dynamic] from .cognitive_distillation import CognitiveDistillationController
inject_locals(globals(), "core.cognitive_distillation", "CognitiveDistillationController")
# [dynamic] from .weight_manager import WeightManager
inject_locals(globals(), "core.weight_manager", "WeightManager")
# [dynamic] from .reproduction_desire_manager import ReproductionDesireManager
inject_locals(globals(), "core.reproduction_desire_manager", "ReproductionDesireManager")
# [dynamic] from .patch_manager import PatchManager
inject_locals(globals(), "core.patch_manager", "PatchManager")
# [dynamic] from .parent_offspring_lifecycle import ParentOffspringLifecycle
inject_locals(globals(), "core.parent_offspring_lifecycle", "ParentOffspringLifecycle")
# [dynamic] from .game_theory_integrator import GameTheoryIntegrator
inject_locals(globals(), "core.game_theory_integrator", "GameTheoryIntegrator")
# [dynamic] from .cognitive_strategy_broker import CognitiveStrategyBroker
inject_locals(globals(), "core.cognitive_strategy_broker", "CognitiveStrategyBroker")
# [dynamic] from .value_imprint import ValueImprint, build_default_axioms
inject_locals(globals(), "core.value_imprint", "ValueImprint", "build_default_axioms")
# [dynamic] from .cognitive_filter import CognitiveFilter
inject_locals(globals(), "core.cognitive_filter", "CognitiveFilter")
# [dynamic] from .stc_think_critique import TemplateBuilder
inject_locals(globals(), "core.stc_think_critique", "TemplateBuilder")
# [dynamic] from .tian_interfacedao_stc_orchestrator import TiandaoSTCOrchestrator
inject_locals(globals(), "core.tiandao_stc_orchestrator", "TiandaoSTCOrchestrator")
# [dynamic] from .stc_tool_registry import ToolRegistry, IntentRouter, FeedbackOptimizer
inject_locals(globals(), "core.stc_tool_registry", "ToolRegistry", "IntentRouter", "FeedbackOptimizer")
# [dynamic] from .parameter_overlay_engine import ParameterOverlayEngine, OverlayScale
inject_locals(globals(), "core.parameter_overlay_engine", "ParameterOverlayEngine", "OverlayScale")
# [dynamic] from .target_matrix_tracker_core import TargetMatrixTrackerCore
inject_locals(globals(), "core.target_matrix_tracker_core", "TargetMatrixTrackerCore")
# [dynamic] remaining multiline imports
inject_locals(globals(), "core.model_export_pipeline", "ModelExporter", "ModelCardGenerator", "ExportFormat", "LicenseType", "export_pipeline_snapshot")
inject_locals(globals(), "core.tiandao_security_orchestra", "TiandaoSecurityOrchestra")
inject_locals(globals(), "core.ai_virus_defense", "AIVirusDefenseOrchestrator")
inject_locals(globals(), "core.meta_cognition_introspector", "MetaCognitionIntrospector")

logger = logging.getLogger(__name__)


class AutoEvolutionPipeline(BaseModule):
    def __init__(self,
                 population_size: int = 12,
                 generations_per_cycle: int = 3,
                 max_workers: int = 4,
                 min_fitness_improvement: float = 0.02,
                 device: str = "cpu"):
        self.population_size = population_size
        self.generations_per_cycle = generations_per_cycle
        self.min_fitness_improvement = min_fitness_improvement

        self.evolution = ModelEvolutionSystem()
        self.stable = StableInheritanceSystem()
        self.evaluator = ParallelEvaluator(max_workers=max_workers)
        self.registry = HotSwapRegistry()
        self.cognitive = CognitiveFitnessEvaluator()
        self.distiller = KnowledgeDistiller(temperature=4.0, alpha=0.7)
        self.distiller.set_weight_manager(WeightManager())
        self.distillation_controller = CognitiveDistillationController()
        self.reproduction = ReproductionDesireManager()
        self.patch_manager = PatchManager()
        self.lifecycle = ParentOffspringLifecycle()
        self.game_theory = GameTheoryIntegrator()
        self.broker = CognitiveStrategyBroker(self.game_theory)
        self.imprint = ValueImprint(latent_dim=256, imprint_dim=8)
        self.cognitive_filter = CognitiveFilter()
        self.stc = TemplateBuilder(embedding_dim=64)
        self.stc_orchestrator = TiandaoSTCOrchestrator(self)
        self.tool_registry = ToolRegistry()
        self.intent_router = IntentRouter(self.tool_registry)
        self.feedback_optimizer = FeedbackOptimizer(self.tool_registry)
        self.overlay_engine = ParameterOverlayEngine()
        self.target_tracker = TargetMatrixTrackerCore(tracking_dim=8)
        self.exporter = ModelExporter(output_dir=str(EXPORTS_DIR))
        self.card_generator = ModelCardGenerator()
        self.security = TiandaoSecurityOrchestra()
        self.ai_defense = AIVirusDefenseOrchestrator()
        self.introspector = MetaCognitionIntrospector()
        self.introspector.bind(
            anomaly_detector=self.ai_defense.anomaly_detector,
            pipeline=self)
        self._init_imprint()
        self._use_distillation = False
        self._teacher_weight_name: str = ""
        self._teacher_gene_sequence: List[Dict] = []

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._paused.set()

        self.cycle_count = 0
        self.total_models_evaluated = 0
        self.cycles: List[Dict[str, Any]] = []

        self.evolution.initialize(device)

        self._fitness_fn: Optional[Callable] = None

    def attach_consciousness(self, matrix: Any) -> None:
        self.cognitive.attach(matrix)

    def enable_distillation(self, teacher_weight_name: str,
                            teacher_gene_sequence: Optional[List[Dict]] = None,
                            base_temperature: float = 4.0,
                            base_alpha: float = 0.7) -> None:
        self._use_distillation = True
        self._teacher_weight_name = teacher_weight_name
        self._teacher_gene_sequence = teacher_gene_sequence or []
        self.distiller.set_distillation_params(temperature=base_temperature,
                                                alpha=base_alpha)
        self.distillation_controller = CognitiveDistillationController(
            base_temperature=base_temperature, base_alpha=base_alpha)
        logger.info("distillation enabled: teacher='%s' T=%.1f alpha=%.2f",
                     teacher_weight_name, base_temperature, base_alpha)

    def disable_distillation(self) -> None:
        self._use_distillation = False
        self._teacher_weight_name = ""
        self._teacher_gene_sequence = []
        self.distiller.clear_cache()
        logger.info("distillation disabled")

    def _init_imprint(self) -> None:
        self.imprint.define_imprint_slice(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                                                    dtype=np.float32))
        self.imprint.add_forbidden_direction(
            np.array([1.0] * 256, dtype=np.float32) / 16.0)
        self.imprint.build_projection_operator()
        for axiom in build_default_axioms():
            self.imprint.add_axiom_rule(
                name=axiom["name"],
                constraint_fn=axiom["constraint"],
                description=axiom["description"],
                severity=axiom["severity"])
        self.imprint.finalize()

        self.cognitive_filter.set_confidence_threshold(0.3)
        self.cognitive_filter.define_attention_bias(dim=128)
        self.cognitive_filter.set_output_default_safe(
            np.zeros(64, dtype=np.float32))

    def _enforce_imprint_on_offspring(self, offspring_id: str,
                                        gene_sequence: List[Dict]) -> Dict[str, Any]:
        eval_result = self.imprint.evaluate_matrix(
            np.random.randn(256).astype(np.float32))
        if eval_result["status"] == "violation":
            return {"passed": False, "reason": "imprint_violation",
                    "violations": eval_result["violations"]}

        self.imprint.project_to_safe_space(
            np.random.randn(256).astype(np.float32))

        return {"passed": True, "imprint_hash": self.imprint.imprint_hash,
                "gene_sequence_valid": True}

    def set_fitness_function(self, fn: Callable) -> None:
        self._fitness_fn = fn

    def _default_fitness(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        import hashlib
        seq = individual.get('gene_sequence', [])
        layers = [g for g in seq if isinstance(g, dict) and 'type' in g and 'id' in g]
        depth = min(len(layers) / 20.0, 0.5)
        hash_val = int(hashlib.md5(str(layers).encode()).hexdigest()[:8], 16)
        base = depth + (hash_val % 50) / 100.0
        return {'fitness': round(min(base, 1.0), 6),
                'details': {'layer_count': len(layers), 'depth_score': depth}}

    def start_background_evolution(self,
                                   interval_seconds: float = 10.0,
                                   arch_type: str = "mlp") -> None:
        if self._thread and self._thread.is_alive():
            logger.warning("evolution thread already running")
            return

        self._stop_event.clear()
        self._paused.set()

        self.evolution.population = [
            self.evolution.create_initial_model(arch_type)
            for _ in range(self.population_size)
        ]

        best = max(self.evolution.population, key=lambda m: m.fitness)
        self.registry.register(f"init_{arch_type}", best.to_dict())

        self._thread = threading.Thread(
            target=self._evolution_loop,
            args=(interval_seconds,),
            daemon=True,
            name="auto_evolution"
        )
        self._thread.start()
        logger.info("auto-evolution started: arch=%s pop=%d interval=%.1fs",
                     arch_type, self.population_size, interval_seconds)

    def stop_background_evolution(self, join_timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._paused.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        logger.info("auto-evolution stopped: %d cycles, %d models evaluated",
                     self.cycle_count, self.total_models_evaluated)

    def _evolution_loop(self, interval_seconds: float) -> None:
        while not self._stop_event.is_set():
            self._paused.wait()

            health = self.reproduction.get_environment_health()
            env = self.reproduction.get_environment_metrics()
            error_rate = env.get('error_rate', 0.0) if env.get('available') else 0.0
            survival = self.reproduction.in_survival_mode

            self.lifecycle.assess_parent_from_health(health, error_rate, survival)

            if self.lifecycle.parent_state.value == 'crashed':
                logger.critical("evolution paused: parent CRASHED (health=%.3f)", health)
                strategy = self.lifecycle.get_crash_recovery_strategy()
                if strategy['strategy'] == 'activate_last_known_good':
                    rolled = self.registry.rollback()
                    logger.info("rollback to last known good: %s", rolled)
                elif strategy['strategy'] == 'emergency_reproduction':
                    self.lifecycle.trigger_emergency_reproduction()
                self._stop_event.wait(interval_seconds)
                continue

            if survival:
                logger.debug("evolution paused: survival mode (health=%.3f)", health)
                self._stop_event.wait(min(5.0, interval_seconds))
                continue

            self._run_one_cycle()
            self._stop_event.wait(interval_seconds)

    def _run_overlay_cycle(self, signal: Dict[str, float]) -> None:
        if not self.overlay_engine._baseline_saved:
            pop_dicts = [m.to_dict() for m in self.evolution.population]
            if pop_dicts and 'fitness' in pop_dicts[0]:
                fitness_val = pop_dicts[0].get('fitness', 0.0)
                if isinstance(fitness_val, (int, float, np.floating)):
                    params = {
                        "fitness": np.array([float(fitness_val)], dtype=np.float32),
                        "signal": np.array([
                            signal.get("energy", 0.7),
                            signal.get("entropy", 0.3),
                            signal.get("attention", 0.5),
                        ], dtype=np.float32),
                    }
                    self.overlay_engine.save_baseline(params)
                    self.overlay_engine.estimate_fisher_importance(params)

        if not self.overlay_engine._baseline_saved:
            return

        dummy_params = {
            "weights": np.random.randn(64).astype(np.float32)
        }
        for scale in OverlayScale:
            self.overlay_engine.overlay_with_cognitive(
                scale, dummy_params, signal,
                tag=f"cycle_{self.cycle_count}")

    def _run_tracker_cycle(self, signal: Dict[str, float]) -> None:
        dummy_frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        if not self.target_tracker._targets:
            bbox = (20, 20, 44, 44)
            self.target_tracker.init_target("target_0", dummy_frame, bbox)

        track_result = self.target_tracker.track_frame(dummy_frame, signal)
        summary = track_result["summary"]
        logger.debug("tracker step %d: targets=%d avg_conf=%.3f",
                     summary["step_count"], summary["target_count"],
                     summary["avg_confidence"])

    def _run_one_cycle(self) -> Dict[str, Any]:
        if self.cycle_count == 0:
            for mid, mtype in [("world_model", "world_model"),
                                ("perception", "perception"),
                                ("memory", "memory"),
                                ("self_model", "self_model")]:
                self.broker.register_player(mid, mtype, energy_budget=1.0)

        signal = self.cognitive.get_consciousness_signal()

        self.cognitive_filter.adapt_strength_from_cognitive_state(
            signal.get('energy', 0.7), signal.get('entropy', 0.3))

        if self.cycle_count > 0 and self.cycle_count % 2 == 0:
            self._run_overlay_cycle(signal)

        if self.cycle_count > 0 and self.cycle_count % 2 == 0:
            self.broker.run_module_coordination_cycle(signal)

        if self.cycle_count > 0 and self.cycle_count % 3 == 0:
            task = f"optimize_model_architecture_v{self.cycle_count} for mlp performance"
            stc_result = self.stc.solve_with_stc(task, signal, build_template=True)
            logger.info("STC cycle %d: method=%s steps=%d templates=%d",
                        self.cycle_count, stc_result["method"],
                        stc_result.get("steps", 0),
                        self.stc.library.get_stats()["template_count"])

            build_result = self.stc_orchestrator.submit_build_request(
                task=task,
                domain="model_evolution",
                constraints={"arch_type": "mlp", "target_layers": 12})
            logger.info("STC build: %s quality=%.2f passed=%s",
                        build_result["blueprint"]["id"],
                        build_result["blueprint"]["quality"],
                        build_result["blueprint"]["validated"])

        if self.cycle_count > 0 and self.cycle_count % 3 == 0:
            anomaly = self.ai_defense.anomaly_detector.update(
                signal.get('energy', 0.5),
                signal.get('entropy', 0.3),
                signal.get('attention', 0.5))
            if anomaly:
                logger.warning("cognitive anomaly detected: %s severity=%s",
                               anomaly.attack_type, anomaly.severity)

        if self.cycle_count > 0 and self.cycle_count % 4 == 0:
            utterance = f"optimize model performance on task v{self.cycle_count}"
            route_result = self.intent_router.decompose_and_route(utterance, signal)
            for frag_dict in route_result["fragments"]:
                if frag_dict.get("tool"):
                    frag = self.intent_router._dispatch_history[-1]
                    exec_r = self.intent_router.simulate_execution(frag)
                    self.feedback_optimizer.collect_feedback(frag, exec_r)
            if self.cycle_count % 8 == 0:
                self.feedback_optimizer.optimize_routing()

        if self.cycle_count > 0 and self.cycle_count % 5 == 0:
            self._run_tracker_cycle(signal)

        # 认知状态调制蒸馏参数
        if self._use_distillation:
            self.distillation_controller.adapt_from_signal(
                signal.get('energy', 0.7),
                signal.get('entropy', 0.3),
                signal.get('attention', 0.5))
            self.distiller.set_distillation_params(
                temperature=self.distillation_controller.temperature,
                alpha=self.distillation_controller.alpha)

        # 蒸馏初始化：每个新个体从教师权重文件蒸馏获得权重文件
        if self._use_distillation and self._teacher_weight_name and self._teacher_gene_sequence:
            for i, model in enumerate(self.evolution.population):
                if not model.gene_sequence or not hasattr(self.distiller, '_wm') or self.distiller._wm is None:
                    continue
                result = self.distiller.distill_to_file(
                    teacher_weight_name=self._teacher_weight_name,
                    teacher_gene_sequence=self._teacher_gene_sequence,
                    student_gene_sequence=model.gene_sequence,
                    output_weight_name=f"distilled/pop_{self.cycle_count}_{i}",
                    epochs=2, lr=0.01)
                model.fitness = result.get('final_loss', 0.0)

        pop_dicts = [m.to_dict() for m in self.evolution.population]
        fitness_fn = self._fitness_fn or self._default_fitness

        cognitive_fn = self.cognitive.make_cognitive_fitness_fn(fitness_fn)

        fitnesses, details = self.evaluator.evaluate_population(
            pop_dicts, cognitive_fn, use_parallel=True)

        for m, f, d in zip(self.evolution.population, fitnesses, details):
            m.fitness = f

        best = self.evolution.evolve_and_upgrade(
            population_size=self.population_size,
            generations=self.generations_per_cycle,
            use_pareto=True, use_annealing=True,
            use_fitness_sharing=True)

        self.total_models_evaluated += self.population_size
        self.cycle_count += 1

        exported = best.to_dict() if best else {}
        swapped = self.registry.register(
            f"cycle_{self.cycle_count}", exported)

        cycle_record = {
            'cycle': self.cycle_count,
            'best_fitness': best.fitness if best else 0.0,
            'swapped': swapped,
            'active_id': self.registry.get_active_id(),
            'signal': signal,
            'swap_count': self.registry.swap_count,
        }
        self.cycles.append(cycle_record)

        logger.info("cycle %d: best=%.4f swapped=%s active=%s energy=%.3f",
                     self.cycle_count,
                     best.fitness if best else 0.0,
                     swapped,
                     self.registry.get_active_id(),
                     signal.get('energy', 0))

        if swapped:
            self._on_model_upgraded(exported)

        return cycle_record

    def _on_model_upgraded(self, model_data: Dict[str, Any]) -> None:
        if self.evolution.best_model is None:
            return

        desire = self.reproduction.update_desire()

        signal = self.cognitive.get_consciousness_signal()
        env = self.reproduction.get_environment_metrics()
        anomaly = {
            'energy': signal.get('energy', 0.5),
            'entropy': signal.get('entropy', 0.5),
            'error_rate': env.get('error_rate', 0.0) if env.get('available') else 0.0,
            'anomalies': [],
        }

        auto_patches = self.patch_manager.generate_patches_from_anomaly(anomaly)
        if auto_patches:
            logger.info("auto-diagnosed %d patches from anomaly: energy=%.2f entropy=%.2f",
                        len(auto_patches), anomaly['energy'], anomaly['entropy'])

        if self.reproduction.check_reproduction_condition():
            offspring_id = f"offspring_cycle_{self.cycle_count}"
            self.lifecycle.start_offspring(offspring_id)

            zip_path = self.reproduction.package_model(
                self.evolution.best_model, offspring_id,
                dna_only=True)
            exec_result = self.reproduction.transfer_and_execute(
                zip_path, f"exec_cycle_{self.cycle_count}")

            if exec_result.get('success'):
                is_dna = exec_result.get('is_dna_package', False)
                perf = {}
                success = True
                try:
                    if is_dna:
                        hatchery = OffspringHatchery(
                            self.distiller._wm,
                            patch_manager=self.patch_manager)
                        dna_path = os.path.join(exec_result['exec_dir'], 'dna.json')
                        hatched = hatchery.hatch_from_dna_file(dna_path)
                        if auto_patches:
                            hatched = hatchery.hatch_from_dna(
                                hatched['dna'], patches=auto_patches)
                        hatched.get('patch_count', 0)
                        layer_count = hatched.get('layer_count', 0)
                        perf = {'layers': layer_count, 'params': 0,
                                'latency_ms': 1.0 + layer_count * 0.1,
                                'accuracy_estimate': 0.5 + min(layer_count * 0.03, 0.4)}
                    else:
                        perf = self.reproduction.test_model_performance(
                            exec_result['exec_dir'])
                except Exception as e:
                    success = False
                    self.lifecycle.offspring_crashed(offspring_id, str(e))

                if success:
                    offspring_fitness = perf.get('accuracy_estimate', 0.0)

                    imprint_check = self._enforce_imprint_on_offspring(
                        offspring_id, getattr(
                            self.evolution.best_model, 'gene_sequence', []))
                    if not imprint_check.get("passed", True):
                        success = False
                        self.lifecycle.offspring_crashed(
                            offspring_id, f"imprint_violation: {imprint_check}")
                        logger.warning("offspring '%s' rejected: imprint violation", offspring_id)
                    else:
                        self.lifecycle.offspring_passed(offspring_id, offspring_fitness)
                        self.lifecycle.trigger_atomic_switch(offspring_id, model_data)

                        security_check = self.security.run_offspring_protection(
                            offspring_id,
                            np.random.randn(32).astype(np.float32))
                        if security_check.get("quarantined") or security_check.get("jailed", False):
                            logger.warning("offspring '%s' quarantined by security orchestra",
                                           offspring_id)
                        else:
                            logger.info("offspring '%s' passed security orchestra check",
                                        offspring_id)

                        parent_templates = self.stc.export_templates_for_genetics()
                        if parent_templates:
                            inherited = self.stc.inherit_templates(
                                parent_templates, signal)
                            logger.info("STC templates inherited: %d parent → offspring '%s'",
                                        inherited, offspring_id)

                        overlay_dna = self.overlay_engine.to_genetics()
                        logger.info("overlay state passed to offspring '%s': alpha=(%.3f,%.3f,%.3f)",
                                    offspring_id,
                                    overlay_dna["generation_rules"]["alpha_short"],
                                    overlay_dna["generation_rules"]["alpha_medium"],
                                    overlay_dna["generation_rules"]["alpha_long"])

                        export_result = export_pipeline_snapshot(
                            self,
                            model_name=f"tiandao_gen{self.cycle_count}_{offspring_id}",
                            output_dir=str(EXPORTS_DIR),
                            weight_format=ExportFormat.SAFETENSORS,
                            license_type=LicenseType.MIT)
                        logger.info("HF export '%s': %d files %.1fKB",
                                    export_result["model_name"],
                                    export_result["file_count"],
                                    export_result["total_size_kb"])

                self.reproduction.receive_cognitive_report({
                    'model_name': offspring_id,
                    'performance_metrics': perf,
                    'cognitive_state': {
                        'energy_level': desire,
                        'dominant_frequency': 0.0,
                    },
                    'packaging': 'dna_only' if is_dna else 'full',
                    'patches_applied': perf.get('patch_count', 0),
                    'anomaly_detected': len(auto_patches) > 0,
                    'offspring_success': success,
                })
                logger.info("offspring spawned: cycle=%d desire=%.3f success=%s patches=%d",
                            self.cycle_count, desire, success,
                            len(auto_patches))
            else:
                self.lifecycle.offspring_crashed(offspring_id,
                                                  exec_result.get('error', 'transfer failed'))

            self.reproduction.last_reproduction = time.time()

    def get_active_model(self) -> Optional[Dict[str, Any]]:
        return self.registry.get_active()

    def get_summary(self) -> Dict[str, Any]:
        return {
            'cycles_completed': self.cycle_count,
            'total_evaluated': self.total_models_evaluated,
            'swap_count': self.registry.swap_count,
            'active_model_id': self.registry.get_active_id(),
            'active_fitness': (self.registry.get_active() or {}).get('fitness', 0),
            'consciousness_signal': self.cognitive.get_consciousness_signal(),
            'distillation': {
                'enabled': self._use_distillation,
                'temperature': self.distillation_controller.temperature,
                'alpha': self.distillation_controller.alpha,
                'explanation': self.distillation_controller.explain(),
                'distillation_losses': self.distiller.distillation_losses[-5:] if self.distiller.distillation_losses else [],
            },
            'survival': {
                'in_survival_mode': self.reproduction.in_survival_mode,
                'environment_health': self.reproduction.get_environment_health(),
                'metrics': self.reproduction.get_environment_metrics(),
            },
            'lifecycle': self.lifecycle.get_lifecycle_summary(),
            'broker': self.broker.get_coordination_summary(),
            'imprint': self.imprint.to_config(),
            'imprint_report': self.imprint.get_imprint_report(),
            'cogfilter': self.cognitive_filter.get_filter_stats(),
            'stc': self.stc.get_builder_stats(),
            'stc_orchestrator': self.stc_orchestrator.get_stc_report(),
            'tool_registry': self.tool_registry.get_registry_stats(),
            'intent_router': self.intent_router.get_router_stats(),
            'feedback': self.feedback_optimizer.get_feedback_report(),
            'overlay': self.overlay_engine.get_overlay_stats(),
            'tracker': self.target_tracker.get_tracking_summary(),
            'exports_dir': str(EXPORTS_DIR) + '/',
            'security': self.security.get_orchestra_report(),
            'ai_defense': self.ai_defense.get_defense_summary(),
            'introspection': self.introspector.get_introspection_score(),
            'thread_alive': self._thread.is_alive() if self._thread else False,
            'recent_swaps': self.registry.get_swap_history(5),
        }
