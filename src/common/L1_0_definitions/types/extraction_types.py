from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

_EXTRACTION_DATA_DIR: Optional[str] = None
_LICENSE_COMPLIANCE: Optional[Dict[str, Any]] = None
_initialized = False

def _init_extraction_paths():
    global _EXTRACTION_DATA_DIR, _LICENSE_COMPLIANCE, _initialized
    if not _initialized:
        from common.L2_0_tools.path.canon import path_canon
        _EXTRACTION_DATA_DIR = str(path_canon.get_data_dir("extraction"))
        os.makedirs(_EXTRACTION_DATA_DIR, exist_ok=True)
        audit_dir = os.path.join(_EXTRACTION_DATA_DIR, "audit")
        os.makedirs(audit_dir, exist_ok=True)
        _LICENSE_COMPLIANCE = {
            "description": (
                "本模块仅提取开源模型的元信息（配置、词表结构、权重统计），"
                "不提取完整权重文件作为系统推理依赖。所有引用模型必须遵守其许可证条款。"
                "详细记录见项目根目录 PRETRAINED_MODELS.md。"
            ),
            "allowed_licenses": ["Apache-2.0", "MIT", "BSD-3-Clause", "Llama Community", "RAIL v1.0"],
            "forbidden_sources": ["chatgpt", "gpt-4", "claude", "gemini", "openai-api"],
            "extraction_policy": "metadata_only",
            "audit_log_enabled": True,
            "audit_log_dir": audit_dir,
        }
        _initialized = True

def _get_extraction_data_dir() -> str:
    _init_extraction_paths()
    return _EXTRACTION_DATA_DIR

def _get_license_compliance() -> Dict[str, Any]:
    _init_extraction_paths()
    return _LICENSE_COMPLIANCE

def __getattr__(name: str):
    if name == "EXTRACTION_DATA_DIR":
        return _get_extraction_data_dir()
    if name == "LICENSE_COMPLIANCE":
        return _get_license_compliance()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

PROJECT_ROOT = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))

SIGNATURES = {
    "huggingface": ["config.json", "pytorch_model.bin"],
    "huggingface_safetensors": ["config.json", "model.safetensors"],
    "pytorch": [".pth", ".pt"],
    "tensorflow_h5": [".h5"],
    "tensorflow_savedmodel": ["saved_model.pb", "variables"],
    "llama": ["params.json", "tokenizer.model"],
    "llama_single": ["consolidated.00.pth", "tokenizer.model"],
    "gguf": [".gguf"],
}

FRAMEWORK_META = {
    "huggingface": {"framework": "transformers", "loader": "AutoModel"},
    "huggingface_safetensors": {"framework": "transformers", "loader": "AutoModel",
                                  "format": "safetensors"},
    "pytorch": {"framework": "pytorch", "loader": "torch.load"},
    "tensorflow_h5": {"framework": "tensorflow", "loader": "tf.keras"},
    "tensorflow_savedmodel": {"framework": "tensorflow", "loader": "tf.saved_model"},
    "llama": {"framework": "llama", "loader": "torch.load"},
    "llama_single": {"framework": "llama", "loader": "torch.load"},
    "gguf": {"framework": "gguf", "loader": "gguf"},
}


class ModelFramework(Enum):
    HUGGINGFACE = "huggingface"
    PYTORCH = "pytorch"
    TENSORFLOW = "tensorflow"
    LLAMA = "llama"
    GGUF = "gguf"
    UNKNOWN = "unknown"


@dataclass
class ModelIdentity:
    framework: ModelFramework
    variant: str = ""
    config_path: str = ""
    weight_paths: List[str] = field(default_factory=list)
    vocab_paths: List[str] = field(default_factory=list)
    metadata_path: str = ""
    total_weight_size_mb: float = 0.0
    extra_files: List[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "framework": self.framework.value,
            "variant": self.variant,
            "config_path": self.config_path,
            "weight_count": len(self.weight_paths),
            "vocab_count": len(self.vocab_paths),
            "total_mb": round(self.total_weight_size_mb, 1),
            "confidence": self.confidence,
        }


@dataclass
class ExtractResult:
    model_id: str
    source: str
    framework: str
    weights: Dict[str, np.ndarray]
    params: Dict[str, Any]
    vocab: Dict[str, int]
    metadata: Dict[str, Any] = field(default_factory=dict)
    tokenizer_config: Dict[str, Any] = field(default_factory=dict)
    generation_config: Dict[str, Any] = field(default_factory=dict)
    preprocessor_config: Dict[str, Any] = field(default_factory=dict)
    training_meta: Dict[str, Any] = field(default_factory=dict)
    model_card: Dict[str, Any] = field(default_factory=dict)
    aux_files: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def success(self) -> bool:
        return len(self.errors) == 0 and (
            len(self.weights) > 0 or len(self.vocab) > 0)

    @property
    def has_tokenizer_meta(self) -> bool:
        return bool(self.tokenizer_config)

    @property
    def has_preprocessor(self) -> bool:
        return bool(self.preprocessor_config)

    @property
    def has_generation(self) -> bool:
        return bool(self.generation_config)

    @property
    def has_training_meta(self) -> bool:
        return bool(self.training_meta)

    @property
    def has_model_card(self) -> bool:
        return bool(self.model_card)


@dataclass
class IntegrationResult:
    success: bool
    stage: str
    model_id: str = ""
    weights_imported: int = 0
    vocab_merged: int = 0
    params_saved: int = 0
    registry_id: str = ""
    report: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    confidence: 'Any' = None
    error: 'Any' = None
    latency_ms: 'Any' = None
    metadata: 'Any' = None
    output: 'Any' = None
    task_id: 'Any' = None


__all__ = [
    "PROJECT_ROOT",
    "SIGNATURES", "FRAMEWORK_META", "ModelFramework", "ModelIdentity",
    "ExtractResult", "IntegrationResult",
    "ExtractionIntegrationResult",
]


# 域前缀别名 — 消除与 integration_types 的命名歧义
ExtractionIntegrationResult = IntegrationResult
