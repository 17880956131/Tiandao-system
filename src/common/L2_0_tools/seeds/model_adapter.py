# -*- coding: utf-8 -*-
"""种子模型适配器 - Seed Model Adapter

统一将外部模型格式（GGUF, SafeTensors, PyTorch Checkpoint, etc.）
加载为天道系统的种子权重，自动完成:
  1. 格式检测与提取器创建
  2. 许可证合规检查
  3. 权重提取、清洗、适配
  4. 归属声明生成
  5. 来源追溯注册
  6. 生命周期注册

支持格式:
  - HuggingFace (config.json + pytorch_model.bin / model.safetensors)
  - GGUF (llama-cpp-python 加载)
  - PyTorch Checkpoint (.pt / .pth)
  - NumPy Archive (.npz) — 天道原生格式

使用方式:
  adapter = SeedModelAdapter()
  result = adapter.import_model(
      model_path="/models/Qwen2.5-7B-Instruct",
      model_name="Qwen2.5-7B",
      label="primary_seed",
      commercial_use=True,
  )
  if result.success:
      weights = result.weights
      # 开始在天道系统中持续训练...
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.strict_init import handle_init_error
import os
import time
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.licensing.compliance import (
    LicenseCompliance, LicenseInfo, ComplianceResult,
)
from common.L2_0_tools.weights.provenance import (
    ProvenanceTracker, ProvenanceNode, DerivationMethod,
)
from common.L2_0_tools.seeds.extractors import (
    extract_huggingface,
    extract_gguf,
    extract_pytorch,
    extract_numpy,
    adapt_to_tiandao,
    EXTRACTOR_REGISTRY,
)

logger = get_logger("seed_adapter")

SUPPORTED_FORMATS = ["huggingface", "gguf", "pytorch", "numpy", "safetensors"]


@dataclass
class SeedImportResult:
    """种子导入结果"""
    success: bool
    model_name: str = ""
    node_id: str = ""
    weights: Dict[str, np.ndarray] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    vocab: Dict[str, int] = field(default_factory=dict)
    compliance: Optional[ComplianceResult] = None
    provenance_node: Optional[ProvenanceNode] = None
    attribution_file: str = ""
    provenance_report: str = ""
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    weight_count: int = 0
    total_params: int = 0


class SeedModelAdapter(ToolBase):
    """种子模型适配器 — 外部模型到天道系统的统一入口

    完整流程:
      detect_format → check_license → extract_weights →
      adapt_to_tiandao → register_provenance → register_lifecycle →
      generate_attribution → finalize
    """

    def __init__(self, storage_dir: str = ""):
        super().__init__()
        if not storage_dir:
            base = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            storage_dir = os.path.join(base, "data", "seeds")
        self._storage_dir = os.path.abspath(storage_dir)
        os.makedirs(self._storage_dir, exist_ok=True)

        self._license_checker = LicenseCompliance()
        self._provenance = ProvenanceTracker()

        try:
            from common.L2_0_tools.pretrained_lifecycle import (
                PretrainedLifecycleManager)
            self._lifecycle = PretrainedLifecycleManager()
        except ImportError:
            self._lifecycle = None

        self._import_count = 0
        self._import_history: List[SeedImportResult] = []

    def detect_format(self, model_path: str) -> Tuple[str, Dict[str, Any]]:
        """检测模型格式

        Returns:
            (format_name, metadata_dict)
        """
        p = Path(model_path)
        metadata: Dict[str, Any] = {
            "path": str(p.absolute()),
            "size_mb": 0,
            "files": [],
        }

        if p.is_dir():
            files = list(p.rglob("*"))
            metadata["files"] = [f.name for f in files[:200]]
            metadata["file_count"] = len(files)
            for f in files:
                try:
                    metadata["size_mb"] += f.stat().st_size
                except OSError as e:
                    logger.debug("detect_format 操作失败: %s", e)
            metadata["size_mb"] = round(metadata["size_mb"] / (1024 * 1024), 2)

            has_config = any(f.name == "config.json" for f in files if f.is_file())
            has_safetensors = any(f.suffix == ".safetensors" for f in files)
            has_pt_bin = any("pytorch_model" in f.name and f.suffix == ".bin" for f in files)
            has_gguf = any(f.suffix == ".gguf" for f in files)

            if has_config and (has_safetensors or has_pt_bin):
                return "huggingface", metadata
            if has_gguf:
                return "gguf", metadata
            if has_safetensors and not has_config:
                return "safetensors", metadata
            if has_pt_bin and not has_config:
                return "pytorch", metadata
        else:
            ext = p.suffix.lower()
            try:
                metadata["size_mb"] = round(p.stat().st_size / (1024 * 1024), 2)
            except OSError as e:
                logger.debug("detect_format 操作失败: %s", e)
            metadata["files"] = [p.name]

            if ext == ".gguf":
                return "gguf", metadata
            if ext in (".safetensors",):
                return "safetensors", metadata
            if ext in (".pt", ".pth", ".bin"):
                return "pytorch", metadata
            if ext == ".npz":
                return "numpy", metadata

        return "unknown", metadata

    def import_model(self, model_path: str, model_name: str = "",
                     label: str = "", commercial_use: bool = False,
                     explicit_license: str = "", attribution: str = "",
                     license_url: str = "", target_dim: Optional[int] = None,
                     skip_compliance: bool = False) -> SeedImportResult:
        """导入外部模型作为天道种子

        完整导入流程。

        Args:
            model_path: 模型路径或目录
            model_name: 模型名称（用于元数据记录）
            label: 标签
            commercial_use: 是否用于商业用途
            explicit_license: 显式指定许可证类型
            attribution: 原始归属信息
            license_url: 许可证 URL
            target_dim: 目标维度（可选，留空则不改变）
            skip_compliance: 跳过合规检查（用于非商业用途的快速测试）

        Returns:
            SeedImportResult
        """
        start_time = time.time()
        errors: List[str] = []
        warnings: List[str] = []

        if not model_name:
            model_name = Path(model_path).stem

        fmt, metadata = self.detect_format(model_path)
        logger.info("检测到格式: %s (model=%s)", fmt, model_name)

        if fmt == "unknown":
            return SeedImportResult(
                success=False,
                model_name=model_name,
                errors=[f"无法识别模型格式: {model_path}"],
            )

        compliance = None
        if not skip_compliance:
            compliance = self._license_checker.verify(
                model_name=model_name,
                license_type=explicit_license,
                attribution=attribution,
                commercial_use=commercial_use,
            )
            warnings.extend(compliance.warnings)
            if not compliance.allowed:
                errors.append(f"许可证合规检查失败: {'; '.join(compliance.required_actions)}")
                return SeedImportResult(
                    success=False,
                    model_name=model_name,
                    compliance=compliance,
                    errors=errors,
                    warnings=warnings,
                )
            logger.info("许可证合规检查通过: %s", compliance.license_info.license_type.value)

        extractor = EXTRACTOR_REGISTRY.get(fmt)
        if extractor is None:
            return SeedImportResult(
                success=False,
                model_name=model_name,
                errors=[f"格式 {fmt} 暂不支持"],
            )

        try:
            weights, config, vocab = extractor(model_path)
        except Exception as e:  # noqa: BLE001
            handle_init_error("seed_model_adapter", e, logger=logger)
            errors.append(f"权重提取失败: {e}")
            return SeedImportResult(
                success=False,
                model_name=model_name,
                compliance=compliance,
                errors=errors,
                warnings=warnings,
            )

        if not weights:
            errors.append("未提取到任何权重")
            return SeedImportResult(
                success=False,
                model_name=model_name,
                compliance=compliance,
                errors=errors,
                warnings=warnings,
            )

        adapted_weights = adapt_to_tiandao(weights, target_dim)

        node_id = f"seed_{model_name}_{int(time.time())}"
        weight_count = len(adapted_weights)
        total_params = sum(np.prod(w.shape) for w in adapted_weights.values())

        lic_type = ""
        lic_url = license_url
        attr = attribution
        if compliance and compliance.license_info:
            lic_type = compliance.license_info.license_type.value
            if not lic_url and compliance.license_info.license_url:
                lic_url = compliance.license_info.license_url
            if not attr and compliance.attribution_text:
                attr = compliance.attribution_text

        try:
            provenance_node = self._provenance.register_seed(
                node_id=node_id,
                source_model=model_name,
                license_type=lic_type,
                license_url=lic_url,
                attribution=attr,
                weights=adapted_weights,
                metadata={
                    "format": fmt,
                    "original_path": str(Path(model_path).absolute()),
                    "weight_count": weight_count,
                    "total_params": int(total_params),
                    "config_summary": {k: str(v)[:100] for k, v in config.items()},
                },
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("seed_model_adapter", e, logger=logger)
            provenance_node = None
            warnings.append(f"来源追溯注册失败: {e}")

        attribution_file = ""
        try:
            attribution_file = self._license_checker.generate_attribution_file(
                model_name=model_name,
                license_type=lic_type,
                attribution=attr,
                output_dir=os.path.join(self._storage_dir, node_id),
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("seed_model_adapter", e, logger=logger)
            warnings.append(f"归属文件生成失败: {e}")

        provenance_report = ""
        if provenance_node:
            try:
                provenance_report = self._provenance.generate_provenance_report(node_id)
                self._provenance.save_report_to_file(node_id)
            except Exception as e:  # noqa: BLE001
                handle_init_error("seed_model_adapter", e, logger=logger)
                logger.debug("import_model 操作失败: %s", e)

        if self._lifecycle is not None:
            try:
                extracted_paths = {"weights": f"seeds/{node_id}/weights"}
                self._lifecycle.register_extraction(
                    model_id=node_id,
                    model_source=model_name,
                    license_tier=lic_type,
                    label=label or f"seed_{model_name}",
                    extracted_paths=extracted_paths,
                    extracted_summary={
                        "license_type": lic_type,
                        "attribution": attr,
                        "license_url": lic_url,
                        "commercial_use_allowed": compliance.license_info.commercial_use_allowed if compliance else False,
                        "format": fmt,
                        "weight_count": weight_count,
                        "total_params": int(total_params),
                    },
                )
                self._lifecycle.mark_integrated(
                    node_id, weight_names=[f"seed_{model_name}"])
            except Exception as e:  # noqa: BLE001
                handle_init_error("seed_model_adapter", e, logger=logger)
                warnings.append(f"生命周期注册失败: {e}")

        self._import_count += 1
        elapsed = time.time() - start_time

        result = SeedImportResult(
            success=True,
            model_name=model_name,
            node_id=node_id,
            weights=adapted_weights,
            config=config,
            vocab=vocab,
            compliance=compliance,
            provenance_node=provenance_node,
            attribution_file=attribution_file,
            provenance_report=provenance_report,
            warnings=warnings,
            elapsed_seconds=elapsed,
            weight_count=weight_count,
            total_params=int(total_params),
        )
        self._import_history.append(result)
        return result

    def quick_import(self, model_path: str, model_name: str = "",
                     commercial_use: bool = False,
                     skip_compliance: bool = False) -> SeedImportResult:
        """快速导入（自动检测所有信息）"""
        return self.import_model(
            model_path=model_path,
            model_name=model_name,
            commercial_use=commercial_use,
            skip_compliance=skip_compliance,
        )

    def get_import_history(self, limit: int = 10) -> List[SeedImportResult]:
        return self._import_history[-limit:]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_imports": self._import_count,
            "license_checks": self._license_checker.get_stats(),
            "provenance": self._provenance.get_stats(),
            "storage_dir": self._storage_dir,
        }
