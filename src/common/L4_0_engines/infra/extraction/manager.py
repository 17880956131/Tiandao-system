"""集成管理器 — A类接线型（保留：集成编排）

接线模式: 集成编排
保留原因: 含检测→提取→清洗→推广完整管线，编排多个子系统集成

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.extraction_types import (
    ModelFramework, IntegrationResult, EXTRACTION_DATA_DIR,
)
from common.L4_0_engines.infra.extraction.detector import ModelDetector
from common.L4_0_engines.infra.extraction.factory import ExtractorFactory
from common.L2_0_tools.sanitizer.pipeline import SanitizeAndPromotePipeline

logger = logging.getLogger(__name__)


class ExtractionIntegrationMgr(BaseModule):
    def __init__(self):
        self._detector = ModelDetector()
        self._factory = ExtractorFactory()
        self._integration_log: List[IntegrationResult] = []
        self._lock = threading.RLock()

    def process_and_integrate(self, model_path: str,
                               target_arch: str = "language_decoder",
                               label: str = "",
                               auto_promote: bool = True,
                               vocab_manager: Optional[Any] = None,
                               weight_manager: Optional[Any] = None,
                               model_registry: Optional[Any] = None
                               ) -> IntegrationResult:
        start = time.time()
        errors: List[str] = []

        identity = self._detector.detect(model_path)
        if identity.framework == ModelFramework.UNKNOWN:
            return IntegrationResult(
                success=False, stage="detect",
                errors=[f"Unknown model format at {model_path}"])

        extractor = self._factory.create_or_fallback(identity, model_path)
        result = extractor.extract_all()
        if not result.success and len(result.weights) == 0 and len(result.vocab) == 0:
            return IntegrationResult(
                success=False, stage="extract",
                model_id=result.model_id,
                errors=result.errors,
                elapsed_seconds=round(time.time() - start, 2))

        pipeline = SanitizeAndPromotePipeline(target_arch=target_arch)

        raw_dir = os.path.join(
            EXTRACTION_DATA_DIR, f"extract_{result.model_id}")
        os.makedirs(raw_dir, exist_ok=True)
        raw_w = os.path.join(raw_dir, "raw_weights")
        raw_p = os.path.join(raw_dir, "raw_params")
        raw_v = os.path.join(raw_dir, "raw_vocab")
        os.makedirs(raw_w, exist_ok=True)
        os.makedirs(raw_p, exist_ok=True)
        os.makedirs(raw_v, exist_ok=True)

        for key, val in result.weights.items():
            safe_key = key.replace("/", "_").replace("\\", "_").replace(".", "_")
            np.save(os.path.join(raw_w, f"{safe_key}.npy"), val)

        with open(os.path.join(raw_p, "config.json"), "w") as f:
            json.dump(result.params, f, indent=2, ensure_ascii=False)

        with open(os.path.join(raw_v, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(result.vocab, f, indent=2, ensure_ascii=False)

        vocab_size = result.params.get("vocab_size", len(result.vocab))

        pl_result = pipeline.run_full_pipeline(
            str(raw_w), os.path.join(raw_p, "config.json"), str(raw_v),
            model_source=identity.framework.value,
            model_name=os.path.basename(model_path) or identity.framework.value,
            vocab_size=vocab_size,
            label=label or f"{identity.framework.value}_{int(time.time())}")

        if not pl_result.get("success", False):
            return IntegrationResult(
                success=False, stage="pipeline",
                model_id=result.model_id,
                errors=[pl_result.get("report", {}).get("status", "unknown")],
                report=pl_result.get("report", {}),
                elapsed_seconds=round(time.time() - start, 2))

        weights_imported = pl_result.get("adapted_count", 0)
        vocab_merged = 0
        params_saved = pipeline._cleaned_params.get("vocab_size", 0)
        registry_id = ""

        if vocab_manager is not None and result.vocab:
            try:
                from common.L4_0_engines.infra.unified.vocabulary.manager import VocabConflictResolution
                tokens = list(result.vocab.keys())
                emb_matrix = None
                if result.weights:
                    for key, val in result.weights.items():
                        if val.ndim == 2 and val.shape[0] >= len(tokens):
                            if val.shape[1] >= 16:
                                emb_matrix = val[:len(tokens), :128]
                                break
                merge_stats = vocab_manager.merge_from_extracted(
                    tokens,
                    source=f"extracted_{identity.framework.value}",
                    embeddings=emb_matrix,
                    resolution=VocabConflictResolution.MERGE_EMBEDDINGS,
                )
                vocab_merged = merge_stats["added"] + merge_stats["merged"]
            except Exception as e:
                errors.append(f"vocab merge failed: {e}")

        if weight_manager is not None:
            try:
                combined = pipeline.adapter.adapt(
                    pipeline._cleaned_weights, vocab_size)
                weight_manager.save(
                    f"imported_{identity.framework.value}",
                    combined)
            except Exception as e:
                errors.append(f"weight manager save failed: {e}")

        if model_registry is not None:
            try:
                registry_id = model_registry.register(
                    source=identity.framework.value,
                    name=os.path.basename(model_path) or "unknown",
                    language="unknown",
                    vocab_size=len(result.vocab),
                    embed_dim=result.params.get("hidden_size", 0),
                    weight_count=sum(
                        np.prod(v.shape) for v in result.weights.values()),
                    weight_size_mb=identity.total_weight_size_mb,
                    tags=[identity.framework.value],
                )
            except Exception as e:
                errors.append(f"registry failed: {e}")

        elapsed = round(time.time() - start, 2)
        integ_result = IntegrationResult(
            success=True,
            stage="integrated",
            model_id=result.model_id,
            weights_imported=weights_imported,
            vocab_merged=vocab_merged,
            params_saved=params_saved,
            registry_id=registry_id,
            report={
                "framework": identity.framework.value,
                "variant": identity.variant,
                "extract_stats": {
                    "weights": len(result.weights),
                    "params": len(result.params),
                    "vocab_size": len(result.vocab),
                },
                "pipeline": pl_result,
                "total_weight_mb": round(identity.total_weight_size_mb, 1),
            },
            errors=errors,
            elapsed_seconds=elapsed,
        )

        with self._lock:
            self._integration_log.append(integ_result)

        logger.info(
            "Integrated %s: %d weights, %d vocab, %ds",
            identity.framework.value, weights_imported,
            vocab_merged, int(elapsed))
        return integ_result

    def get_supported_frameworks(self) -> List[str]:
        return self._factory.supported_frameworks()

    def get_integration_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "success": r.success,
                    "stage": r.stage,
                    "model_id": r.model_id,
                    "weights": r.weights_imported,
                    "vocab": r.vocab_merged,
                    "framework": r.report.get("framework", "unknown"),
                    "elapsed_s": r.elapsed_seconds,
                }
                for r in self._integration_log
            ]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self._integration_log)
            succeed = sum(1 for r in self._integration_log if r.success)
            return {
                "total_integrations": total,
                "successful": succeed,
                "failure": total - succeed,
                "supported_frameworks": self._factory.supported_frameworks(),
                "last": self._integration_log[-1].model_id if self._integration_log else None,
            }


__all__ = []
