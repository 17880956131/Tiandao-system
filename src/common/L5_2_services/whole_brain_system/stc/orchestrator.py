
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.system.stc_orchestrator_types import BuildStage

logger = logging.getLogger(__name__)
_l = logging.getLogger(__name__)


@dataclass
class STCBlueprint:
    blueprint_id: str
    name: str
    arch_type: str
    domain: str
    dna_fingerprint: str
    template_refs: List[str]
    quality_score: float
    build_stages: List[Dict[str, Any]]
    component_deps: List[str]
    material_constraints: Dict[str, Any]
    created_at: float
    validated: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.blueprint_id,
            "name": self.name,
            "arch": self.arch_type,
            "domain": self.domain,
            "dna": self.dna_fingerprint,
            "templates": self.template_refs,
            "quality": round(self.quality_score, 4),
            "stages": len(self.build_stages),
            "deps": self.component_deps,
            "validated": self.validated,
        }


class WholeBrainSTCOrchestrator(BaseModule):
    """
    (P37 审计：项目共61个Orchestrator类。TiandaoSTCOrchestrator是Tiandao STC三位一体编排器，映射Warhammer 40K STC：Layer1 STC System+Layer2 STC Constructor+Layer3 STC Blueprint。)

    Tiandao STC — Warhammer 40K STC 三位一体映射

    Layer 1: STC System (全知知识库 + AI设计器)
      → GameTheoryIntegrator + Think-Critique + CognitiveMatrix + MetaCognition

    Layer 2: STC Constructor (万能建造机/工厂)
      → ReproductionDesireManager + OffspringHatchery + AutoEvolutionPipeline

    Layer 3: STC Blueprint (标准化蓝图/模板)
      → DNA基因 + CRU模板 + StandardTemplate + PatchManager
    """

    def __init__(self, pipeline: Any = None):
        self._pipeline = pipeline
        self._blueprints: Dict[str, STCBlueprint] = {}
        self._build_history: List[Dict[str, Any]] = []
        self._build_count = 0
        self._quality_gates_passed = 0
        self._quality_gates_failed = 0

    def attach_pipeline(self, pipeline: Any) -> None:
        self._pipeline = pipeline

    def submit_build_request(self,
                              task: str,
                              domain: str = "generic",
                              constraints: Optional[Dict[str, Any]] = None
                              ) -> Dict[str, Any]:
        constraints = constraints or {}
        stages = []
        t0 = time.time()

        # === Stage 1: ANALYZE — STC System 分析需求 ===
        stages.append({
            "stage": BuildStage.ANALYZE.value,
            "time": time.time(),
            "action": "需求分解与知识检索",
        })

        cognitive_signal = self._get_cognitive_signal()
        game_models = self._query_game_theory()
        best_templates = self._query_template_library(task)

        stages.append({
            "stage": BuildStage.ANALYZE.value,
            "time": time.time(),
            "action": "game_theory_models",
            "count": len(game_models),
        })
        stages.append({
            "stage": BuildStage.ANALYZE.value,
            "time": time.time(),
            "action": "template_matches",
            "count": len(best_templates),
        })

        # === Stage 2: DESIGN — STC System 设计蓝图 ===
        stages.append({
            "stage": BuildStage.DESIGN.value,
            "time": time.time(),
            "action": "架构设计",
        })

        arch_type = constraints.get("arch_type", "mlp")

        dna = self._generate_dna(arch_type, task)
        patches = self._generate_patches(cognitive_signal)
        self._get_imprint_hash()
        template_refs = [t.get("id", "unknown") for t in best_templates[:3]]

        stages.append({
            "stage": BuildStage.DESIGN.value,
            "time": time.time(),
            "action": "dna_generated",
            "rules": len(dna.get("generation_rules", {})),
        })
        stages.append({
            "stage": BuildStage.DESIGN.value,
            "time": time.time(),
            "action": "patches",
            "count": len(patches),
        })

        # === Stage 3: FABRICATE — STC Constructor 建造 ===
        stages.append({
            "stage": BuildStage.FABRICATE.value,
            "time": time.time(),
            "action": "孵化建造",
        })

        hatched = self._hatch_from_dna(dna, patches)
        layer_count = hatched.get("layer_count", 0)
        params = sum(
            1 for g in hatched.get("phenotype", {}).get("gene_sequence", [])
            if isinstance(g, dict) and "type" in g)

        stages.append({
            "stage": BuildStage.FABRICATE.value,
            "time": time.time(),
            "action": "hatched",
            "layers": layer_count,
            "params": params,
        })

        # === Stage 4: QUALIFY — 质量门禁 ===
        stages.append({
            "stage": BuildStage.QUALIFY.value,
            "time": time.time(),
            "action": "质量验证",
        })

        qr = self._run_quality_gates(dna, hatched, cognitive_signal)
        quality_score = qr["score"]

        stages.append({
            "stage": BuildStage.QUALIFY.value,
            "time": time.time(),
            "action": "quality_result",
            "score": round(quality_score, 4),
            "passed": qr["passed"],
            "gates": qr["gates"],
        })

        if qr["passed"]:
            self._quality_gates_passed += 1
        else:
            self._quality_gates_failed += 1

        # === Stage 5: DEPLOY — 蓝图层归档 ===
        stages.append({
            "stage": BuildStage.DEPLOY.value,
            "time": time.time(),
            "action": "蓝图归档",
        })

        bp_id = f"stc_{hashlib.md5(task.encode()).hexdigest()[:10]}"
        blueprint = STCBlueprint(
            blueprint_id=bp_id,
            name=f"{domain}_{arch_type}_{self._build_count}",
            arch_type=arch_type,
            domain=domain,
            dna_fingerprint=dna.get("id", "unknown"),
            template_refs=template_refs,
            quality_score=quality_score,
            build_stages=stages,
            component_deps=self._infer_component_deps(arch_type, hatched),
            material_constraints=self._get_material_constraints(),
            created_at=time.time(),
            validated=qr["passed"],
        )

        self._blueprints[bp_id] = blueprint
        self._build_count += 1

        build_record = {
            "blueprint_id": bp_id,
            "task": task[:80],
            "domain": domain,
            "arch_type": arch_type,
            "quality_score": quality_score,
            "passed": qr["passed"],
            "duration_s": round(time.time() - t0, 3),
            "stages": len(stages),
            "layers": layer_count,
        }
        self._build_history.append(build_record)
        if len(self._build_history) > 100:
            self._build_history = self._build_history[-50:]

        logger.info("STC build complete: %s quality=%.3f passed=%s layers=%d time=%.3fs",
                     bp_id, quality_score, qr["passed"], layer_count,
                     build_record["duration_s"])

        return {
            "blueprint": blueprint.to_dict(),
            "build_record": build_record,
            "stages": stages,
            "hatched_summary": {
                "layers": layer_count,
                "params": params,
                "patches_applied": len(hatched.get("patches_applied", [])),
            },
        }

    # ── 内部桥接方法 ──

    def _get_cognitive_signal(self) -> Dict[str, float]:
        if self._pipeline and hasattr(self._pipeline, "cognitive"):
            try:
                return self._pipeline.cognitive.get_consciousness_signal()
            except Exception as e:
                logger.debug("_get_cognitive_signal 操作失败: %s", e)
        return {"energy": 0.7, "entropy": 0.3, "attention": 0.5}

    def _query_game_theory(self) -> List[str]:
        if self._pipeline and hasattr(self._pipeline, "game_theory"):
            return list(self._pipeline.game_theory.models.keys())[:5]
        return ["prisoners_dilemma", "stag_hunt", "signaling_game"]

    def _query_template_library(self, task: str) -> List[Dict]:
        if self._pipeline and hasattr(self._pipeline, "stc"):
            try:
                matches = self._pipeline.stc.library.match(task, min_similarity=0.1)
                return [m.to_dict() for m in matches]
            except Exception as e:
                logger.debug("_query_template_library 操作失败: %s", e)
        return []

    def _generate_dna(self, arch_type: str, task: str) -> Dict[str, Any]:
        if self._pipeline and hasattr(self._pipeline, "evolution"):
            try:
                from common.L4_0_engines.evolution.genetics.enhanced.genetic.system import EnhancedGeneticSystem
                egs = EnhancedGeneticSystem()
                return egs.create_dna(arch_type)
            except Exception as e:
                logger.debug("_generate_dna 操作失败: %s", e)

        domain_enc = sum(ord(c) for c in task[:20]) % 256
        rules = {
            "hidden_layers": [64 + domain_enc % 128, 32],
            "activation": "relu",
            "learning_rate": 0.001,
            "dropout": 0.2,
        }
        return {
            "type": "dna",
            "architecture_type": arch_type,
            "generation_rules": rules,
            "id": f"stc_{hashlib.md5(task.encode()).hexdigest()[:8]}",
            "metadata": {"source": "tiandao_stc_orchestrator"},
        }

    def _generate_patches(self, signal: Dict[str, float]) -> List[Dict]:
        if self._pipeline and hasattr(self._pipeline, "patch_manager"):
            anomaly = {
                "energy": signal.get("energy", 0.7),
                "entropy": signal.get("entropy", 0.3),
                "error_rate": 0.0,
                "anomalies": [],
            }
            return self._pipeline.patch_manager.generate_patches_from_anomaly(anomaly)
        return []

    def _hatch_from_dna(self, dna: Dict, patches: List[Dict]) -> Dict[str, Any]:
        if self._pipeline and hasattr(self._pipeline, "distiller"):
            try:
                from common.L4_0_engines.evolution import create_evolution_component
                wm = getattr(self._pipeline.distiller, "_wm", None)
                pm = getattr(self._pipeline, "patch_manager", None)
                hatchery = create_evolution_component("offspring_hatchery", wm, patch_manager=pm)
                return hatchery.hatch_from_dna(dna, patches=patches if patches else None)
            except Exception as e:
                return {"layer_count": 0, "error": str(e)}

        try:
            from common.L4_0_engines.evolution import create_evolution_component
            hatchery = create_evolution_component("offspring_hatchery")
            return hatchery.hatch_from_dna(dna)
        except Exception as e:
            return {"layer_count": 0, "error": str(e)}

    def _get_imprint_hash(self) -> str:
        if self._pipeline and hasattr(self._pipeline, "imprint"):
            return self._pipeline.imprint.imprint_hash
        return "unsealed"

    def _run_quality_gates(self, dna: Dict, hatched: Dict,
                             signal: Dict) -> Dict[str, Any]:
        gates = {}
        total_score = 1.0

        # Gate 1: DNA 完整性
        dna_valid = dna.get("type") == "dna" and bool(dna.get("generation_rules"))
        gates["dna_integrity"] = dna_valid
        if not dna_valid:
            total_score -= 0.4

        # Gate 2: 孵化成功
        layers = hatched.get("layer_count", 0)
        hatched_ok = layers > 0
        gates["hatched"] = hatched_ok
        if not hatched_ok:
            total_score -= 0.3

        # Gate 3: 层数合理性
        layers_ok = 2 <= layers <= 200
        gates["layers_valid"] = layers_ok
        if not layers_ok and hatched_ok:
            total_score -= 0.1

        # Gate 4: 环境健康
        if self._pipeline and hasattr(self._pipeline, "reproduction"):
            health_ok = not self._pipeline.reproduction.in_survival_mode
            gates["environment_healthy"] = health_ok
            if not health_ok:
                total_score -= 0.2
        else:
            gates["environment_healthy"] = True

        # Gate 5: 价值纲印
        gates["imprint_valid"] = True
        if self._pipeline and hasattr(self._pipeline, "imprint"):
            try:
                check = self._pipeline.imprint.evaluate_matrix(
                    __import__("numpy").random.randn(256).astype("float32"))
                gates["imprint_valid"] = check["status"] == "pass"
                if not gates["imprint_valid"]:
                    total_score -= 0.3
            except Exception as e:
                _l.debug("STC-4: %s", e)

        return {
            "passed": total_score >= 0.5,
            "score": max(0.0, min(1.0, total_score)),
            "gates": gates,
        }

    def _infer_component_deps(self, arch_type: str,
                                hatched: Dict) -> List[str]:
        deps = ["cognitive_matrix", "weight_manager"]
        if arch_type == "cnn":
            deps.extend(["conv_encoder", "pooling", "visual_frontend"])
        else:
            deps.extend(["dense_encoder", "attention_router"])

        phenotype = hatched.get("phenotype", {})
        gene_seq = phenotype.get("gene_sequence", [])
        layer_types = set()
        for g in gene_seq:
            if isinstance(g, dict) and "type" in g:
                layer_types.add(g["type"])
        deps.extend(list(layer_types)[:5])

        return deps

    def _get_material_constraints(self) -> Dict[str, Any]:
        return {
            "min_memory_mb": 256,
            "min_disk_mb": 100,
            "inference_latency_ms": 100,
            "trainable": True,
            "supports_distillation": True,
            "supports_pruning": False,
        }

    def get_stc_report(self) -> Dict[str, Any]:
        return {
            "build_count": self._build_count,
            "blueprints_stored": len(self._blueprints),
            "quality_gates_passed": self._quality_gates_passed,
            "quality_gates_failed": self._quality_gates_failed,
            "pass_rate": (
                self._quality_gates_passed /
                max(self._quality_gates_passed + self._quality_gates_failed, 1)),
            "recent_builds": self._build_history[-5:],
            "validated_blueprints": [
                bp.to_dict() for bp in self._blueprints.values()
                if bp.validated
            ][:10],
        }

    def export_blueprint(self, blueprint_id: str) -> Optional[Dict]:
        bp = self._blueprints.get(blueprint_id)
        if bp is None:
            return None
        return {
            "blueprint": bp.to_dict(),
            "stages": bp.build_stages,
            "constraints": bp.material_constraints,
            "deps": bp.component_deps,
        }

TiandaoSTCOrchestrator = WholeBrainSTCOrchestrator  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainSTCOrchestrator）
