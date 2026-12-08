from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ._types import InferenceResult

logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from safetensors.numpy import load_file as load_safetensors
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


class InferenceRuntime(ToolBase):
    """
    推理运行时引擎

    将 config.json + model.safetensors + gene_sequence.json 组装成可推理的模型，
    执行前向传播并输出结果。不涉及训练，不修改权重。
    """

    def __init__(self):
        self._model_layers: List[Dict[str, Any]] = []
        self._weights: Dict[str, np.ndarray] = {}
        self._config: Dict[str, Any] = {}
        self._initialized = False
        self._model_name = "unknown"
        self._arch_type = "mlp"
        self._request_count = 0

    def load_from_dir(self, model_dir: str) -> bool:
        config_path = os.path.join(model_dir, "config.json")
        gene_path = os.path.join(model_dir, "gene_sequence.json")

        if not os.path.exists(config_path):
            logger.error("config.json not found: %s", config_path)
            return False

        with open(config_path, "r", encoding="utf-8") as f:
            self._config = json.load(f)

        self._model_name = self._config.get("model_type", os.path.basename(model_dir))
        self._arch_type = self._config.get("arch_type", "mlp")

        if os.path.exists(gene_path):
            with open(gene_path, "r", encoding="utf-8") as f:
                gene_data = json.load(f)
            self._model_layers = gene_data.get("layers", [])
            if not self._model_layers and "generation_rules" in self._config:
                rules = self._config["generation_rules"]
                if "hidden_layers" in rules:
                    for i, units in enumerate(rules["hidden_layers"]):
                        self._model_layers.append({
                            "type": "dense", "id": f"l{i}",
                            "parameters": {"units": units},
                        })
        else:
            self._build_layers_from_config()

        self._load_weights_from_dir(model_dir)
        self._initialized = True
        logger.info("loaded '%s': %d layers, %d weight keys",
                     model_dir, len(self._model_layers), len(self._weights))
        return True

    def _build_layers_from_config(self) -> None:
        hidden_units = self._config.get("hidden_layers",
                       self._config.get("layers", [128, 64]))
        if isinstance(hidden_units, list):
            for i, units in enumerate(hidden_units):
                self._model_layers.append({
                    "type": "dense", "id": f"layer_{i}",
                    "parameters": {"units": units},
                })

    def _load_weights_from_dir(self, model_dir: str) -> None:
        safetensors_path = os.path.join(model_dir, "model.safetensors")
        pytorch_path = os.path.join(model_dir, "pytorch_model.bin")
        npy_path = os.path.join(model_dir, "model_weights.npy")
        npy_index_path = os.path.join(model_dir, "weight_index.json")

        if os.path.exists(safetensors_path) and HAS_SAFETENSORS:
            self._weights = load_safetensors(safetensors_path)
            logger.info("weights loaded: safetensors (%d keys)", len(self._weights))

        elif os.path.exists(pytorch_path) and HAS_TORCH:
            state_dict = torch.load(pytorch_path, map_location="cpu",
                                     weights_only=True)
            self._weights = {
                k: v.numpy() for k, v in state_dict.items()}
            logger.info("weights loaded: pytorch (%d keys)", len(self._weights))

        elif os.path.exists(npy_path):
            full = np.load(npy_path)
            if os.path.exists(npy_index_path):
                with open(npy_index_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
                for key, (offset, size) in index.items():
                    self._weights[key] = full[offset:offset + size]
            else:
                self._weights = {"_full": full}
            logger.info("weights loaded: npy (%d keys)", len(self._weights))

        if not self._weights:
            logger.warning("no weight file found in %s, generating random weights", model_dir)
            for i, layer in enumerate(self._model_layers):
                units = layer.get("parameters", {}).get("units", 32)
                if isinstance(units, list):
                    units = units[0]
                self._weights[f"layer_{i}"] = np.random.randn(
                    units).astype(np.float32) * 0.02

    def run(self, input_data: np.ndarray,
            cognitive_input: Optional[Dict[str, float]] = None) -> InferenceResult:
        if not self._initialized:
            raise RuntimeError("InferenceRuntime not initialized. Call load_from_dir() first.")

        t0 = time.time()
        self._request_count += 1
        cognitive = cognitive_input or {"energy": 0.5, "entropy": 0.3, "attention": 0.5}

        x = np.asarray(input_data, dtype=np.float32)
        x_flat = x.ravel()

        for i, layer in enumerate(self._model_layers):
            ltype = layer.get("type", "dense")
            w_key = f"layer_{i}"
            w = self._weights.get(w_key)

            if ltype == "dense":
                if w is not None:
                    min_len = min(len(x_flat), len(w))
                    x_flat = x_flat[:min_len] * w[:min_len] * (1.0 / max(min_len, 1))
                x_flat = np.maximum(0, x_flat)

            elif ltype == "relu":
                x_flat = np.maximum(0, x_flat)

            elif ltype == "softmax":
                exp = np.exp(x_flat - np.max(x_flat))
                x_flat = exp / (np.sum(exp) + 1e-8)

        confidence = min(1.0, float(np.abs(x_flat).mean()) * 10.0 + 0.3)

        elapsed = (time.time() - t0) * 1000

        return InferenceResult(
            request_id=f"inf_{self._request_count}",
            output=x_flat,
            confidence=confidence,
            latency_ms=elapsed,
            model_name=self._model_name,
            arch_type=self._arch_type,
            layer_count=len(self._model_layers),
            cognitive_snapshot=cognitive,
            metadata={
                "gene_sequence_len": len(self._model_layers),
                "weight_keys": len(self._weights),
                "fitness": self._config.get("fitness", 0),
            },
        )

    def get_architecture_summary(self) -> Dict[str, Any]:
        hidden = []
        for layer in self._model_layers:
            ltype = layer.get("type", "?")
            units = layer.get("parameters", {}).get("units", "?")
            hidden.append(f"{ltype}({units})")

        return {
            "model_name": self._model_name,
            "arch_type": self._arch_type,
            "layers": hidden,
            "total_layers": len(self._model_layers),
            "weight_keys": len(self._weights),
            "weight_total_params": sum(w.size for w in self._weights.values()),
            "fitness": self._config.get("fitness", 0),
            "generation": self._config.get("generation", 0),
            "dna_fingerprint": self._config.get("dna_fingerprint", "unknown"),
            "imprint_hash": self._config.get("imprint_hash", "unknown"),
        }

    def get_loading_summary(self) -> Dict[str, Any]:
        if self._weights:
            first_key = list(self._weights.keys())[0]
            if first_key.startswith("layer_"):
                wf = "struct_weights"
            else:
                wf = "flat_weights"
        else:
            wf = "none"

        return {
            "initialized": self._initialized,
            "model_name": self._model_name,
            "arch_type": self._arch_type,
            "layers_from_gene_sequence": len(self._model_layers),
            "weight_format": wf,
            "weight_keys": list(self._weights.keys())[:5],
            "config_keys": list(self._config.keys()),
            "requests_processed": self._request_count,
        }

    def release(self) -> None:
        self._weights.clear()
        self._model_layers.clear()
        self._config.clear()
        self._initialized = False
        self._request_count = 0
        logger.info("inference runtime released")


def run_inference_from_dir(model_dir: str,
                            input_data: Optional[np.ndarray] = None,
                            cognitive_input: Optional[Dict[str, float]] = None,
                            verbose: bool = True) -> Dict[str, Any]:
    runtime = InferenceRuntime()
    if not runtime.load_from_dir(model_dir):
        return {"status": "error", "error": f"failed to load from {model_dir}"}

    if input_data is None:
        hidden_units = []
        for layer in runtime._model_layers:
            units = layer.get("parameters", {}).get("units", 32)
            hidden_units.append(units if isinstance(units, int) else units[0])

        input_dim = hidden_units[0] if hidden_units else 32
        input_data = np.random.randn(input_dim).astype(np.float32)

    result = runtime.run(input_data, cognitive_input)

    if verbose:
        arch = runtime.get_architecture_summary()
        print(f"\n{'=' * 60}")
        print(f"  Inference Complete: {runtime._model_name}")
        print(f"{'=' * 60}")
        print(f"  Architecture: {' → '.join(arch['layers'])}")
        print(f"  Layers: {arch['total_layers']} | Params: {arch['weight_total_params']}")
        print(f"  Fitness: {arch['fitness']:.4f} | Gen: {arch['generation']}")
        print(f"  DNA: {arch['dna_fingerprint']}")
        print(f"  Imprint: {arch['imprint_hash']}")
        print(f"{'=' * 60}")
        print(f"  Output norm: {result.to_dict()['output_norm']:.4f}")
        print(f"  Confidence:  {result.confidence:.4f}")
        print(f"  Latency:     {result.latency_ms:.2f} ms")
        print(f"  Energy:      {result.cognitive_snapshot.get('energy', 0):.3f}")
        print(f"  Entropy:     {result.cognitive_snapshot.get('entropy', 0):.3f}")
        print(f"{'=' * 60}")

    runtime.release()
    return {
        "status": "success",
        "architecture": runtime._arch_type,
        "result": result.to_dict(),
    }
