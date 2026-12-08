# -*- coding: utf-8 -*-
"""
统一训练配置加载器 — TrainingConfigLoader

唯一训练配置权威来源。所有训练代码通过此入口读取配置。

配置文件结构：
  configs/services/training/unified_training.yaml → 主配置（优化器/调度器/阶段/组件）
  configs/services/training/train_topology.yaml   → DAG拓扑（节点/条件/反馈）
  configs/services/training/default_train_config.json → 训练超参数

设计原则：
  1. 配置驱动，禁止硬编码
  2. 统一入口，分散读取
  3. 懒加载，按需读取
  4. 配置验证，早失败
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L1_0_definitions.strict_init import handle_init_error
import yaml
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field

from common.L5_2_services.orchestrators.unified.training._types import OrchestratorConfig

_logger = logging.getLogger("TrainingConfigLoader")

PROJECT_ROOT = Path(__file__).resolve().parents[4]


def _resolve_train_topology_path() -> Path:
    """P327 路由优先：优先从配置路由获取 train_topology 路径，失败回退旧路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("train_topology", required=False)
        if routed and Path(routed).exists():
            return Path(routed)
    except Exception as e:  # noqa: BLE001
        handle_init_error("config_loader", e, logger=_logger)
        _logger.warning("_resolve_train_topology_path 操作失败: %s", e)
    return PROJECT_ROOT / "configs" / "train_topology.yaml"



@dataclass
class OptimizerConfig:
    kind: str = "AdamW"
    base_lr: float = 0.001
    base_weight_decay: float = 1e-5
    betas: Tuple[float, float] = (0.9, 0.999)


from common.L4_0_engines.infra.training._types import SchedulerConfig


@dataclass
class PhaseConfig:
    name: str = ""
    description: str = ""
    steps_per_epoch: int = 50
    loss_weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class ComponentConfig:
    name: str = ""
    class_path: str = ""
    enabled: bool = True
    priority: int = 50
    lr_scale: float = 1.0
    weight_decay: Optional[float] = None
    init_kwargs: Dict[str, Any] = field(default_factory=dict)


class TrainingConfigLoader:
    """
    统一训练配置加载器

    提供：
    - 优化器配置
    - 调度器配置
    - 训练阶段配置
    - 可训练组件配置
    - DAG拓扑配置
    - 自动验证配置有效性
    """

    _instance: Optional['TrainingConfigLoader'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
            cls._instance._config_cache = {}
        return cls._instance

    def initialize(self):
        if self._initialized:
            return
        self._load_all_configs()
        self._initialized = True

    def _load_all_configs(self):
        self._config_cache = {}
        self._load_unified_training()
        self._load_train_topology()
        self._merge_assembly_components()
        self._load_layer_configs()

    def _load_unified_training(self):
        """[P360] 用配置路由加载 unified_training（不再硬编码路径）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_training") or {}
            self._config_cache["unified"] = cfg
            _logger.info("加载 unified_training 配置成功（配置路由）")
        except Exception as e:  # noqa: BLE001
            handle_init_error("config_loader", e, logger=_logger)
            _logger.warning(f"配置路由加载 unified_training 失败({e})，使用默认配置")
            self._config_cache["unified"] = self._get_default_unified_config()

    def _merge_assembly_components(self):
        """从 cognitive_matrix_assembly.yaml 联动提取可训练组件
        
        消除配置孤岛：unified_training 的 components 不再硬编码，
        而是从 assembly 配置中自动发现 nn.Module 组件。
        """
        unified = self._config_cache.get("unified", {})
        assembly_ref = unified.get("assembly_ref", {})
        
        if not assembly_ref.get("enabled", False):
            return
        
        source = assembly_ref.get("source", "configs/model/cognitive/cognitive_matrix_assembly.yaml")
        # P327 路由优先：默认装配源优先经配置路由解析，失败回退 L8 旧路径
        if source == "configs/model/cognitive/cognitive_matrix_assembly.yaml":
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("cognitive_matrix_assembly", required=False)
                if routed and Path(routed).exists():
                    source = routed
            except Exception as e:  # noqa: BLE001
                handle_init_error("config_loader", e, logger=_logger)
                _logger.warning("_merge_assembly_components 操作失败: %s", e)
        assembly_path = PROJECT_ROOT / source
        
        if not assembly_path.exists():
            _logger.warning(f"assembly_ref 源文件不存在: {source}")
            return
        
        try:
            with open(assembly_path, "r", encoding="utf-8") as f:
                assembly_cfg = yaml.safe_load(f) or {}
            
            # 从 assembly 配置中提取所有组件
            assembly_components = self._extract_components_from_assembly(assembly_cfg)
            
            # 过滤 nn.Module 组件
            import importlib
            import torch.nn as nn
            
            default_lr_scale = assembly_ref.get("default_lr_scale", 0.3)
            existing_components = {c.get("name"): c for c in unified.get("components", [])}
            
            merged_count = 0
            for comp_name, comp_info in assembly_components.items():
                if comp_name in existing_components:
                    continue
                
                module_path = comp_info.get("class_path", "")
                full_class_path = f"{module_path}.{comp_name}"
                try:
                    module = importlib.import_module(module_path)
                    cls = getattr(module, comp_name, None)
                    if cls is not None and issubclass(cls, nn.Module):
                        new_comp = {
                            "name": comp_name,
                            "class": full_class_path,
                            "enabled": True,
                            "priority": comp_info.get("priority", 50),
                            "lr_scale": default_lr_scale,
                            "init_kwargs": comp_info.get("default_config", {}),
                        }
                        unified.setdefault("components", []).append(new_comp)
                        merged_count += 1
                except Exception as e:  # noqa: BLE001
                    handle_init_error("config_loader", e, logger=_logger)
                    _logger.warning("_merge_assembly_components 操作失败: %s", e)
            
            if merged_count > 0:
                _logger.info(f"从 assembly 联动合并 {merged_count} 个可训练组件")
                self._config_cache["unified"] = unified
                
        except Exception as e:  # noqa: BLE001
            handle_init_error("config_loader", e, logger=_logger)
            _logger.error(f"合并 assembly 组件失败: {e}")

    def _extract_components_from_assembly(self, assembly_cfg: Dict[str, Any]) -> Dict[str, Any]:
        """从 assembly 配置中递归提取所有组件"""
        components = {}
        
        def _extract(node, priority_base=50):
            if isinstance(node, dict):
                if "class_name" in node and "class_path" in node:
                    name = node["class_name"]
                    components[name] = {
                        "class_path": node["class_path"],
                        "default_config": node.get("default_config", {}),
                        "priority": priority_base,
                    }
                for key, val in node.items():
                    if isinstance(val, (dict, list)):
                        _extract(val, priority_base)
            elif isinstance(node, list):
                for idx, item in enumerate(node):
                    _extract(item, priority_base + idx)
        
        for section_name, section in assembly_cfg.items():
            if isinstance(section, dict):
                _extract(section)
        
        return components

    def _load_layer_configs(self):
        """加载层配置注册表，供组件初始化时注入 layer_config"""
        unified = self._config_cache.get("unified", {})
        layer_ref = unified.get("layer_config_ref", {})
        
        if not layer_ref.get("enabled", False):
            self._config_cache["layer_configs"] = {}
            return
        
        source = layer_ref.get("source", "configs/services/training/component_layer_configs.yaml")
        layer_path = PROJECT_ROOT / source
        
        if not layer_path.exists():
            _logger.warning(f"layer_config_ref 源文件不存在: {source}")
            self._config_cache["layer_configs"] = {}
            return
        
        try:
            with open(layer_path, "r", encoding="utf-8") as f:
                layer_cfg = yaml.safe_load(f) or {}
            self._config_cache["layer_configs"] = layer_cfg
            component_count = len([k for k in layer_cfg.keys() if k != "version"])
            _logger.info(f"加载层配置注册表成功: {component_count} 个组件")
        except Exception as e:  # noqa: BLE001
            handle_init_error("config_loader", e, logger=_logger)
            _logger.error(f"加载层配置注册表失败: {e}")
            self._config_cache["layer_configs"] = {}

    def _load_train_topology(self):
        cfg_path = _resolve_train_topology_path()
        if not cfg_path.exists():
            _logger.warning("train_topology.yaml 不存在")
            self._config_cache["topology"] = {}
            return

        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            self._config_cache["topology"] = cfg
            _logger.info(f"加载 train_topology.yaml 成功: {len(cfg.get('nodes', []))} 节点")
        except Exception as e:  # noqa: BLE001
            handle_init_error("config_loader", e, logger=_logger)
            _logger.error(f"加载 train_topology.yaml 失败: {e}")
            self._config_cache["topology"] = {}

    def _get_default_unified_config(self) -> Dict[str, Any]:
        return {
            "version": "3.0",
            "orchestrator": {
                "device": "auto",
                "grad_clip": 1.0,
                "checkpoint_dir": "data/checkpoints",
                "save_every_steps": 100,
                "max_checkpoints": 5,
                "enable_amp": False,
            },
            "optimizer": {
                "kind": "AdamW",
                "base_lr": 0.001,
                "base_weight_decay": 1e-5,
                "betas": [0.9, 0.999],
            },
            "scheduler": {
                "kind": "cosine_warm_restarts",
                "T_0": 400,
                "T_mult": 1,
                "eta_min_factor": 0.05,
                "warmup_steps": 50,
            },
            "phases": [
                {
                    "name": "core_language",
                    "description": "核心语言模型训练",
                    "steps_per_epoch": 100,
                    "loss_weights": {"lm_loss": 0.5, "consciousness_loss": 0.15},
                }
            ],
            "components": [],
        }

    def get_orchestrator_config(self) -> OrchestratorConfig:
        self.initialize()
        data = self._config_cache["unified"].get("orchestrator", {})
        return OrchestratorConfig(
            device=data.get("device", "auto"),
            grad_clip=data.get("grad_clip", 1.0),
            checkpoint_dir=data.get("checkpoint_dir", "data/checkpoints"),
            save_every_steps=data.get("save_every_steps", 100),
            max_checkpoints=data.get("max_checkpoints", 5),
            enable_amp=data.get("enable_amp", False),
        )

    def get_optimizer_config(self) -> OptimizerConfig:
        self.initialize()
        data = self._config_cache["unified"].get("optimizer", {})
        return OptimizerConfig(
            kind=data.get("kind", "AdamW"),
            base_lr=data.get("base_lr", 0.001),
            base_weight_decay=data.get("base_weight_decay", 1e-5),
            betas=tuple(data.get("betas", [0.9, 0.999])),
        )

    def get_scheduler_config(self) -> SchedulerConfig:
        self.initialize()
        data = self._config_cache["unified"].get("scheduler", {})
        return SchedulerConfig(
            kind=data.get("kind", "cosine_warm_restarts"),
            T_0=data.get("T_0", 400),
            T_mult=data.get("T_mult", 1),
            eta_min_factor=data.get("eta_min_factor", 0.05),
            warmup_steps=data.get("warmup_steps", 50),
        )

    def get_phases(self) -> List[PhaseConfig]:
        self.initialize()
        phases_data = self._config_cache["unified"].get("phases", [])
        return [
            PhaseConfig(
                name=p.get("name", ""),
                description=p.get("description", ""),
                steps_per_epoch=p.get("steps_per_epoch", 50),
                loss_weights=p.get("loss_weights", {}),
            )
            for p in phases_data
        ]

    def get_components(self) -> List[ComponentConfig]:
        self.initialize()
        components_data = self._config_cache["unified"].get("components", [])
        return [
            ComponentConfig(
                name=c.get("name", ""),
                class_path=c.get("class", ""),
                enabled=c.get("enabled", True),
                priority=c.get("priority", 50),
                lr_scale=c.get("lr_scale", 1.0),
                weight_decay=c.get("weight_decay"),
                init_kwargs=c.get("init_kwargs", {}),
            )
            for c in components_data
        ]

    def get_layer_config(self, component_name: str) -> Optional[List[Dict[str, Any]]]:
        """获取指定组件的层配置
        
        Args:
            component_name: 组件名称（snake_case，如 vision_encoder）
        
        Returns:
            层配置列表，若无则返回 None
        """
        self.initialize()
        layer_configs = self._config_cache.get("layer_configs", {})
        comp_cfg = layer_configs.get(component_name)
        if comp_cfg and "trainable_layers" in comp_cfg:
            return comp_cfg["trainable_layers"]
        return None

    def get_topology_nodes(self) -> List[Dict[str, Any]]:
        self.initialize()
        return self._config_cache["topology"].get("nodes", [])

    def get_topology_config(self) -> Dict[str, Any]:
        self.initialize()
        return self._config_cache["topology"].get("execution", {})

    def get_feedback_config(self) -> Dict[str, Any]:
        self.initialize()
        return self._config_cache["topology"].get("feedback", {})

    def build_optimizer(self, parameters, **kwargs) -> Any:
        """根据配置创建优化器"""
        import torch.optim as optim

        cfg = self.get_optimizer_config()
        lr = kwargs.get("lr", cfg.base_lr)
        weight_decay = kwargs.get("weight_decay", cfg.base_weight_decay)
        betas = kwargs.get("betas", cfg.betas)

        if cfg.kind == "AdamW":
            return optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, betas=betas)
        elif cfg.kind == "Adam":
            return optim.Adam(parameters, lr=lr, weight_decay=weight_decay, betas=betas)
        elif cfg.kind == "SGD":
            return optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=0.9)
        elif cfg.kind == "RMSprop":
            return optim.RMSprop(parameters, lr=lr, weight_decay=weight_decay)
        else:
            _logger.warning(f"未知优化器类型: {cfg.kind}, 使用 AdamW")
            return optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, betas=betas)

    def build_scheduler(self, optimizer, **kwargs) -> Any:
        """根据配置创建学习率调度器"""
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR, StepLR

        cfg = self.get_scheduler_config()

        if cfg.kind == "cosine_warm_restarts":
            T_0 = kwargs.get("T_0", cfg.T_0)
            T_mult = kwargs.get("T_mult", cfg.T_mult)
            eta_min = cfg.base_lr * cfg.eta_min_factor if hasattr(cfg, 'base_lr') else cfg.eta_min_factor
            return CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
        elif cfg.kind == "cosine":
            T_max = kwargs.get("T_max", cfg.T_0)
            eta_min = cfg.base_lr * cfg.eta_min_factor if hasattr(cfg, 'base_lr') else cfg.eta_min_factor
            return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        elif cfg.kind == "step":
            step_size = kwargs.get("step_size", cfg.T_0)
            gamma = kwargs.get("gamma", 0.1)
            return StepLR(optimizer, step_size=step_size, gamma=gamma)
        else:
            _logger.warning(f"未知调度器类型: {cfg.kind}, 使用 CosineAnnealingWarmRestarts")
            return CosineAnnealingWarmRestarts(optimizer, T_0=cfg.T_0)

    def validate(self) -> bool:
        """验证配置完整性"""
        self.initialize()
        errors = []

        cfg = self._config_cache["unified"]
        if "optimizer" not in cfg:
            errors.append("缺少 optimizer 配置")
        if "scheduler" not in cfg:
            errors.append("缺少 scheduler 配置")
        if "phases" not in cfg or len(cfg["phases"]) == 0:
            errors.append("缺少 phases 配置")

        for i, phase in enumerate(cfg.get("phases", [])):
            if "name" not in phase:
                errors.append(f"phase[{i}] 缺少 name")
            if "loss_weights" not in phase or not phase["loss_weights"]:
                errors.append(f"phase[{i}] 缺少 loss_weights")

        if errors:
            _logger.error("配置验证失败:")
            for e in errors:
                _logger.error(f"  - {e}")
            return False

        _logger.info("配置验证通过")
        return True

    def get_summary(self) -> str:
        """获取配置摘要（用于日志）"""
        self.initialize()
        cfg = self._config_cache["unified"]
        lines = []
        lines.append(f"版本: {cfg.get('version', 'unknown')}")
        lines.append(f"优化器: {cfg.get('optimizer', {}).get('kind', 'AdamW')}")
        lines.append(f"学习率: {cfg.get('optimizer', {}).get('base_lr', 0.001)}")
        lines.append(f"调度器: {cfg.get('scheduler', {}).get('kind', 'cosine_warm_restarts')}")
        lines.append(f"阶段数: {len(cfg.get('phases', []))}")
        lines.append(f"组件数: {len(cfg.get('components', []))}")
        return "\n".join(lines)


def get_training_config() -> TrainingConfigLoader:
    """获取全局训练配置实例（单例）"""
    return TrainingConfigLoader()


__all__ = [
    "TrainingConfigLoader",
    "OptimizerConfig",
    "SchedulerConfig",
    "PhaseConfig",
    "ComponentConfig",
    "OrchestratorConfig",
    "get_training_config",
]
