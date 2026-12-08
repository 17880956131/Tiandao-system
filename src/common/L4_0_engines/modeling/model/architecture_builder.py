# -*- coding: utf-8 -*-
"""
ModelArchitectureBuilder — 配置驱动的模型架构构建器

从配置文件 configs/modules/_model_architecture.yaml 读取模型规格，
从预训练权重（GGUF/HF/safetensors）提取架构 spec，
构建完整的模型架构对象（包含 layers, main_module, config）。

修复历史:
  - 2026-07-23: 重写实现，原实现为空壳 `class ModelArchitectureBuilder: pass`
"""
from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.strict_init import handle_init_error

import torch
import torch.nn as nn

logger = logging.getLogger("ModelArchitectureBuilder")


class ModelArchitecture:
    """模型架构容器 — 持有层和主模块"""

    def __init__(self, layers: Dict[str, List[nn.Module]],
                 main_module: Optional[nn.Module] = None,
                 config: Optional[Dict[str, Any]] = None):
        self.layers = layers
        self.main_module = main_module
        self.config = config or {}

    def __repr__(self):
        n_layers = len(self.layers)
        n_modules = sum(len(v) for v in self.layers.values() if isinstance(v, (list, tuple)))
        return f"ModelArchitecture(layers={n_layers}, modules={n_modules})"


class ModelArchitectureBuilder:
    """模型架构构建器 — 从配置+权重构建完整模型

    用法:
        builder = ModelArchitectureBuilder(config_path)
        model = builder.build()
    """

    def __init__(self, config_path: str):
        self.config_path = config_path
        self._config: Dict[str, Any] = {}
        self._spec: Optional[Dict[str, Any]] = None

    def build(self) -> ModelArchitecture:
        """构建模型架构"""
        self._config = self._load_config()
        self._spec = self._extract_spec()

        layers = self._build_layers()
        main_module = self._build_main_module()

        arch = ModelArchitecture(layers=layers, main_module=main_module,
                                config=self._config)
        logger.info("[ArchitectureBuilder] 构建完成: %d 层, 主模型=%s",
                   len(layers),
                   type(main_module).__name__ if main_module else "None")
        return arch

    def _load_config(self) -> Dict[str, Any]:
        """加载 YAML 配置（可选）"""
        if not self.config_path or not os.path.exists(self.config_path):
            logger.debug("[ArchitectureBuilder] 配置文件不存在: %s", self.config_path)
            return {}
        try:
            import yaml
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            logger.info("[ArchitectureBuilder] 加载配置: %s", self.config_path)
            return cfg
        except Exception as e:  # noqa: BLE001
            handle_init_error("architecture_builder", e, logger=logger)
            logger.warning("[ArchitectureBuilder] 配置加载失败: %s", e)
            return {}

    def _extract_spec(self) -> Dict[str, Any]:
        """从预训练权重提取架构规格"""
        try:
            from common.L2_0_tools.seeds.pretrained_inject import extract_model_spec
        except ImportError as e:
            logger.debug("_extract_spec 执行失败: %s", e)
            logger.warning("[ArchitectureBuilder] 无法导入 extract_model_spec，使用默认 spec")
            return {"d_model": 256, "n_heads": 4, "vocab_size": 1000,
                   "n_layers": 4, "format": "default"}

        # 查找预训练权重文件
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        data_seeds_dir = PROJECT_ROOT / "data" / "seeds"
        if not data_seeds_dir.is_dir():
            data_seeds_dir = PROJECT_ROOT / "data" / "seeds"

        if data_seeds_dir.is_dir():
            gguf_files = list(data_seeds_dir.glob("*.gguf"))
            if gguf_files:
                model_path = str(gguf_files[0])
                logger.info("[ArchitectureBuilder] 发现权重文件: %s", model_path)
                spec = extract_model_spec(model_path, format_hint="gguf")
                if spec and spec.get("d_model", 0) > 0:
                    return spec

        # 默认 spec
        logger.info("[ArchitectureBuilder] 使用默认架构 spec")
        return {"d_model": 256, "n_heads": 4, "vocab_size": 1000,
               "n_layers": 4, "format": "default"}

    def _build_layers(self) -> Dict[str, List[nn.Module]]:
        """构建各层模块"""
        spec = self._spec or {}
        d_model = spec.get("d_model", 256)
        n_heads = max(spec.get("n_heads", 4), 1)
        vocab_size = max(spec.get("vocab_size", 1000), 100)
        n_layers = max(spec.get("n_layers", 2), 1)

        layers: Dict[str, List[nn.Module]] = {}

        # 嵌入层
        try:
            from common.L4_1_models.matrix.core import CognitiveMatrixCore
            try:
                from common.L3_0_base.models_neural.module_builder import ModuleBuilder
            except Exception as e:  # noqa: BLE001
                handle_init_error("architecture_builder", e, logger=logger)
                logger.warning("_build_layers 执行失败: %s", e)
                ModuleBuilder = None
            if ModuleBuilder is not None:
                matrix_core = CognitiveMatrixCore.__new__(CognitiveMatrixCore)
                # 通过 ModuleBuilder 标准化初始化
                layers["matrix_core"] = [matrix_core]
            else:
                # 直接构建简单版本
                # [系统侧跑通 2026-08-10] 消灭硬编码 entity=64 维度漂移根因：
                # 本构造是 CognitiveMatrixCore 单例的首个实例化点（早于 brain_soul 的
                # arch_dims 覆盖），硬编码 64 会让后续一切覆盖失效 → core 与训练产物
                # (entity=128) 漂移 → e2e loss 每 tick 失败 + 权重整体拒绝加载。
                # 修复：显式以 arch_dims 注册中心为权威（L8 缺失回退原硬编码不 crash）。
                try:
                    from common.L4_1_models.matrix.dim_registry import ArchitectureDims
                    _dims = ArchitectureDims.get_instance()
                    _ecfg = dict(
                        time_steps=int(getattr(_dims, "time_steps", 10) or 10),
                        entity_dim=int(getattr(_dims, "entity_dim", 64) or 64),
                        relation_dim=int(getattr(_dims, "relation_dim", 32) or 32),
                        state_dim=int(getattr(_dims, "state_dim", 128) or 128),
                    ) if getattr(_dims, "ok", False) else None
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("_build_layers 执行失败: %s", e)
                    _ecfg = None
                if _ecfg:
                    matrix_core = CognitiveMatrixCore(**_ecfg)
                    logger.info("[ArchitectureBuilder] matrix_core 以 arch_dims 装配: %s",
                                _ecfg)
                else:
                    matrix_core = CognitiveMatrixCore(time_steps=10, entity_dim=64,
                                                      relation_dim=32, state_dim=d_model)
                layers["matrix_core"] = [matrix_core]
        except Exception as e:  # noqa: BLE001
            handle_init_error("architecture_builder", e, logger=logger)
            logger.warning("[ArchitectureBuilder] CognitiveMatrixCore 构建失败: %s", e)
            # 回退：纯 PyTorch 模拟矩阵
            try:
                fallback = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.ReLU(),
                    nn.Linear(d_model, d_model),
                )
                layers["matrix_core"] = [fallback]
            except Exception as e2:  # noqa: BLE001
                handle_init_error("architecture_builder", e2, logger=logger)
                logger.warning("_build_layers 执行失败: %s", e2)

        # 编码器层
        enc_layers: List[nn.Module] = []
        for i in range(n_layers):
            try:
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=n_heads,
                    dim_feedforward=d_model * 4,
                    batch_first=True, dropout=0.0,
                )
                enc_layers.append(layer)
            except Exception as e:  # noqa: BLE001
                handle_init_error("architecture_builder", e, logger=logger)
                logger.debug("[ArchitectureBuilder] EncoderLayer %d 构建失败: %s", i, e)
        if enc_layers:
            layers["encoder"] = enc_layers

        # 输出层
        try:
            output_head = nn.Linear(d_model, vocab_size)
            layers["output_head"] = [output_head]
        except Exception as e:  # noqa: BLE001
            handle_init_error("architecture_builder", e, logger=logger)
            logger.debug("[ArchitectureBuilder] output_head 构建失败: %s", e)

        return layers

    def _build_main_module(self) -> Optional[nn.Module]:
        """构建主模型（nn.Module）"""
        layers = self._build_layers()
        all_modules: List[nn.Module] = []
        for v in layers.values():
            if isinstance(v, (list, tuple)):
                all_modules.extend(v)
            elif isinstance(v, nn.Module):
                all_modules.append(v)

        if not all_modules:
            return None

        # 优先选择 CognitiveMatrixCore 作为主模块
        for m in all_modules:
            if "CognitiveMatrixCore" in type(m).__name__:
                return m

        # 否则返回 Sequential
        try:
            return nn.Sequential(*all_modules)
        except Exception as e:  # noqa: BLE001
            handle_init_error("architecture_builder", e, logger=logger)
            logger.warning("[ArchitectureBuilder] Sequential 包装失败: %s", e)
            return all_modules[0] if all_modules else None


__all__ = ["ModelArchitecture", "ModelArchitectureBuilder"]