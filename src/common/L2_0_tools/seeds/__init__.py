# -*- coding: utf-8 -*-
"""种子模型子包 — extractors + model_adapter。

通过 __getattr__ 懒加载，按需导入子模块。
"""
from __future__ import annotations

from typing import Any

_LAZY_MAP = {
    "SeedModelAdapter": ".model_adapter:SeedModelAdapter",
    "extract_huggingface": ".extractors:extract_huggingface",
    "extract_gguf": ".extractors:extract_gguf",
    "extract_pytorch": ".extractors:extract_pytorch",
    "extract_numpy": ".extractors:extract_numpy",
    "adapt_to_tiandao": ".extractors:adapt_to_tiandao",
    "EXTRACTOR_REGISTRY": ".extractors:EXTRACTOR_REGISTRY",
    # ---- Self-Assembling Phase 1 (2026-08-01) ----
    "ArchitectureFingerprint": ".arch_fingerprint:ArchitectureFingerprint",
    "identify_architecture": ".arch_fingerprint:identify_architecture",
    "split_gpt2_merged_qkv": ".qkv_splitter:split_gpt2_merged_qkv",
    "split_gpt2_merged_bias": ".qkv_splitter:split_gpt2_merged_bias",
    # ---- Self-Assembling Phase 2 (2026-08-01) ----
    "CrossArchitectureProjection": ".cross_arch_proj:CrossArchitectureProjection",
    "build_universal_mapping": ".pretrained_inject:build_universal_mapping",
    "build_qwen_to_tiandao_mapping": ".pretrained_inject:build_qwen_to_tiandao_mapping",
    "gguf_to_state_dict": ".pretrained_inject:gguf_to_state_dict",
    "inject_pretrained_weights": ".pretrained_inject:inject_pretrained_weights",
    "inject_mmproj_weights": ".pretrained_inject:inject_mmproj_weights",
    "extract_model_spec": ".pretrained_inject:extract_model_spec",
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAP.get(name)
    if target is None:
        raise AttributeError(f"module 'common.L2_0_tools.seeds' has no attribute {name!r}")
    module_path, _, attr_name = target.partition(":")
    import importlib
    mod = importlib.import_module(module_path, __name__)
    return getattr(mod, attr_name)


__all__ = list(_LAZY_MAP.keys())
