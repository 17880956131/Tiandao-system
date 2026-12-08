from __future__ import annotations
from common.L3_0_base import BaseModule
import os
import threading
from typing import Any, Dict, List, Tuple

from common.L1_0_definitions.types.extraction_types import (
    ModelFramework, ModelIdentity, SIGNATURES, FRAMEWORK_META,
)
import logging
_logger = logging.getLogger(__name__)


class ModelDetector(BaseModule):
    def __init__(self):
        self._signatures = dict(SIGNATURES)
        self._lock = threading.RLock()

    def detect(self, path: str) -> ModelIdentity:
        if not os.path.exists(path):
            return ModelIdentity(
                framework=ModelFramework.UNKNOWN,
                confidence=0.0,
                extra_files=[])

        files = os.listdir(path) if os.path.isdir(path) else [os.path.basename(path)]
        file_set = set(files)
        parent_path = os.path.dirname(path) if not os.path.isdir(path) else path

        variants: List[Tuple[str, float, Dict[str, Any]]] = []
        for sig_name, markers in self._signatures.items():
            matched = 0
            for marker in markers:
                if marker.startswith("."):
                    matches = [f for f in file_set if f.endswith(marker)]
                    if matches:
                        matched += 1
                else:
                    if marker in file_set or any(
                            marker in f for f in file_set):
                        matched += 1
            if matched > 0:
                score = matched / max(1, len(markers))
                meta = FRAMEWORK_META.get(sig_name, {})
                variants.append((sig_name, score, meta))

        if not variants:
            return ModelIdentity(
                framework=ModelFramework.UNKNOWN,
                confidence=0.0,
                extra_files=list(file_set)[:20])

        variants.sort(key=lambda x: -x[1])
        best_variant, confidence, meta = variants[0]

        framework = ModelFramework.UNKNOWN
        for fw in ModelFramework:
            if fw.value in best_variant or best_variant in fw.value:
                framework = fw
                break
        if framework == ModelFramework.UNKNOWN:
            fw_map = {
                "huggingface": ModelFramework.HUGGINGFACE,
                "huggingface_safetensors": ModelFramework.HUGGINGFACE,
                "pytorch": ModelFramework.PYTORCH,
                "tensorflow": ModelFramework.TENSORFLOW,
                "llama": ModelFramework.LLAMA,
                "llama_single": ModelFramework.LLAMA,
                "gguf": ModelFramework.GGUF,
            }
            framework = fw_map.get(best_variant, ModelFramework.UNKNOWN)

        config_path = ""
        for candidate in ["config.json", "params.json"]:
            cp = os.path.join(parent_path, candidate)
            if os.path.exists(cp):
                config_path = cp
                break

        weight_paths = [os.path.join(parent_path, f) for f in file_set
                         if any(f.endswith(ext) for ext in
                                [".bin", ".safetensors", ".pth", ".pt", ".h5",
                                 ".gguf"])]

        total_mb = 0.0
        for wp in weight_paths:
            try:
                total_mb += os.path.getsize(wp) / (1024 * 1024)
            except OSError as e:
                _logger.debug("detect 执行失败: %s", e)

        vocab_paths = [os.path.join(parent_path, f) for f in file_set
                        if any(kw in f.lower() for kw in
                               ["tokenizer", "vocab", "spm", "merges"])]

        return ModelIdentity(
            framework=framework,
            variant=best_variant,
            config_path=config_path,
            weight_paths=weight_paths,
            vocab_paths=vocab_paths,
            total_weight_size_mb=total_mb,
            extra_files=list(file_set)[:20],
            confidence=confidence,
        )

    def guess_from_single_file(self, filepath: str) -> ModelIdentity:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in (".pth", ".pt"):
            return ModelIdentity(
                framework=ModelFramework.PYTORCH,
                weight_paths=[filepath],
                confidence=0.7)
        elif ext == ".h5":
            return ModelIdentity(
                framework=ModelFramework.TENSORFLOW,
                weight_paths=[filepath],
                confidence=0.7)
        elif ext == ".gguf":
            return ModelIdentity(
                framework=ModelFramework.GGUF,
                weight_paths=[filepath],
                confidence=0.9)
        elif ext == ".bin" or ext == ".safetensors":
            return ModelIdentity(
                framework=ModelFramework.HUGGINGFACE,
                weight_paths=[filepath],
                confidence=0.5)
        return ModelIdentity(
            framework=ModelFramework.UNKNOWN, confidence=0.0)


__all__ = ["ModelDetector"]
