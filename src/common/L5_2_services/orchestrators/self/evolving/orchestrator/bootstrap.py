# -*- coding: utf-8 -*-
"""
天道自演化架构 — Bootstrap 初始化逻辑
SelfEvolvingOrchestratorBootstrapMixin: bootstrap() 及初始化相关方法
"""
from common.L3_0_base import BaseModule
import sys
import os
import time
import json
import random
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple, Callable
from collections import OrderedDict

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[7]

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
from common.L4_0_engines.modeling import SelfAssemblingModel
from common.L2_0_tools.connectors.bootstrap_adapter import BootstrapWiringAdapter
from common.L4_0_engines.evolution.self_evolving.self.evolving.pipeline import (
    TrainingLogReplay, WeightStackPipeline, SelfOrganizingSystem,
)

_logger = logging.getLogger("SelfEvolving")


from common.L1_0_definitions.constants import SEP

from common.L5_2_services.orchestrators.self.evolving.orchestrator.bootstrap_core import SelfEvolvingOrchestratorBootstrapCoreMixin


def _resolve_train_topology_path() -> str:
    """P327 路由优先：优先从配置路由获取 train_topology 路径，失败回退旧路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path

        routed = get_config_path("train_topology", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_train_topology_path 操作失败: %s", e)
    return str(PROJECT_ROOT / "configs" / "train_topology.yaml")


class SelfEvolvingOrchestratorBootstrapMixin(SelfEvolvingOrchestratorBootstrapCoreMixin, BaseModule):
    """
    Bootstrap 初始化逻辑 Mixin
    包含: __init__, _load_yaml_config, _get_topology_executor, bootstrap, _unified_init_optimizer
    """

    def __init__(self, load_existing: bool = True, mode: str = "language_understanding"):
        self.hardware = SelfAssemblingModel._detect_hardware()
        self.model: Optional[SelfAssemblingModel] = None
        self.replay = TrainingLogReplay()
        self.stack: Optional[WeightStackPipeline] = None
        self.system: Optional[SelfOrganizingSystem] = None
        self.H = None
        self.n_concepts = 0
        self._initialized = False
        self._last_dopamine = 0.3
        self._last_bg_actions: List[str] = []
        self._last_bg_value: float = 0.0
        self._last_motor_reward: float = 0.1
        self._mode = mode
        self._yaml_config = self._load_yaml_config()
        self._phase_index = 0
        self._topology_executor = None
        self._use_topology_executor = True

    def _load_yaml_config(self) -> Dict[str, Any]:
        """[v17 合并] 读取统一训练配置（走 config_router，不硬编码路径）"""
        default_cfg = {
            "phases": [
                {"name": "core_language", "description": "核心语言模型训练",
                 "loss_weights": {"lm_loss": 0.5, "consciousness_loss": 0.15, "verification_loss": 0.1}}
            ],
            "components": [],
            "optimizer": {"kind": "AdamW", "base_lr": 0.001, "base_weight_decay": 1e-5,
                          "betas": [0.9, 0.999]},
            "scheduler": {"kind": "cosine_warm_restarts", "T_0": 400, "eta_min_factor": 0.05},
        }
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config(
                "services_training_unified_unified_training", required=False)
        except Exception as e:
            _logger.debug("读取 unified_training.yaml 失败: %s", e)
            cfg = None
        if not isinstance(cfg, dict):
            return default_cfg
        for key in ('phases', 'components', 'optimizer', 'scheduler'):
            if key not in cfg or not cfg[key]:
                cfg[key] = default_cfg[key]
        return cfg

    def _instantiate_from_config(self, comp_name: str):
        """[v18 配置驱动] 从 unified_training.yaml components 段动态实例化组件
        
        作为 try/except 硬编码块的 fallback/补充：
        - 如果硬编码块已实例化 → 跳过
        - 如果配置中有定义且代码未实例化 → 配置驱动实例化
        """
        import importlib
        components = self._yaml_config.get("components", [])
        for comp in components:
            if comp.get("name") != comp_name:
                continue
            if not comp.get("enabled", True):
                return None
            class_path = comp.get("class", "")
            if not class_path or class_path.startswith("torch.nn"):
                return None
            try:
                module_path = ".".join(class_path.split(".")[:-1])
                cls_name = class_path.split(".")[-1]
                module = importlib.import_module(module_path)
                cls = getattr(module, cls_name)
                init_kwargs = comp.get("init_kwargs", {})
                if isinstance(init_kwargs, dict):
                    instance = cls(**init_kwargs)
                elif isinstance(init_kwargs, list):
                    instance = cls(*init_kwargs)
                else:
                    instance = cls()
                return instance
            except Exception as e:
                _logger.debug("配置驱动实例化 %s 失败: %s", comp_name, e)
                return None
        return None

    def _load_hilbert_concepts_from_config(self) -> dict:
        """[v18 配置驱动] 从 hilbert_concepts.yaml 读取概念到 dict"""
        cfg_path = None
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            cfg_path = _get_cfg("hilbert_concepts", required=False)
        except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
            cfg_path = None
        if not cfg_path:
            cfg_path = PROJECT_ROOT / "configs" / "hilbert_concepts.yaml"
        cfg_path = Path(cfg_path)
        result = {"hilbert_concepts": {}, "brain_fluid_concepts": [], "hamiltonian": {}}
        if not cfg_path.exists():
            return result
        try:
            import yaml
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            hs = cfg.get("hilbert_space", {})
            for item in hs.get("concepts", []):
                result["hilbert_concepts"][item["name"]] = item.get("prior_weight", 0.5)
            ham = hs.get("hamiltonian", {})
            result["hamiltonian"] = {
                "coupling_base": ham.get("coupling_base", 0.05),
                "coupling_noise": ham.get("coupling_noise", 0.03),
            }
            result["brain_fluid_concepts"] = cfg.get("brain_fluid", {}).get("concepts", [])
        except Exception as e:
            _logger.debug("hilbert_concepts.yaml 读取失败: %s", e)
        return result

    def _get_topology_executor(self):
        """[v7 新增] 延迟初始化动态自适应拓扑执行器"""
        if self._topology_executor is None:
            try:
                from common.L4_0_engines.infra.topology.dynamic.topology.executor import DynamicTopologyExecutor
                self._topology_executor = DynamicTopologyExecutor(
                    config_path=_resolve_train_topology_path()
                )
                stats = self._topology_executor.get_stats()
                _logger.info(
                    "[TopologyExecutor] 初始化成功: %d 节点, %d 执行组",
                    stats.get("total_nodes", 0),
                    stats.get("total_groups", 0),
                )
            except FileNotFoundError:
                _logger.warning("[TopologyExecutor] 配置文件不存在, 使用硬编码逻辑")
                self._use_topology_executor = False
            except Exception as e:
                _logger.warning("[TopologyExecutor] 初始化失败: %s, 使用硬编码逻辑", e)
                self._use_topology_executor = False
                self._topology_executor = None
        return self._topology_executor

    def _auto_quantize(self) -> None:
        """[ALG-2] 自动量化——根据硬件能力自动选择精度级别

        从 unified_training.yaml 读取 quantization 配置，
        使用 LaptopOptimizer 对主模型（self.model）自动量化。

        优先级: GPU≥16GB→FP16, CPU≥16GB→INT8, 低内存→INT4
        """
        # [P696] 单实例收敛守卫：双装配路径重复触发 _auto_quantize，全局仅跑一次
        if getattr(type(self), "_p696_quantized", False):
            return
        type(self)._p696_quantized = True
        yaml = getattr(self, '_yaml_config', {})
        qcfg = yaml.get('quantization', {})
        if not qcfg.get('enabled', False):
            return

        try:
            from common.L2_0_tools.optimizer.laptop import LaptopOptimizer
            from common.L1_0_definitions.types.computing.precision_types import PrecisionLevel

            if qcfg.get('auto_detect', True):
                rec = LaptopOptimizer().get_recommendation()
                precision_map = {
                    'fp16': PrecisionLevel.FP16, 'int8': PrecisionLevel.INT8,
                    'int4': PrecisionLevel.INT4, 'mixed': PrecisionLevel.MIXED,
                }
                precision = precision_map.get(
                    rec.get('precision', qcfg.get('fallback_precision', 'fp16')),
                    PrecisionLevel.FP16,
                )
            else:
                precision = getattr(
                    PrecisionLevel, qcfg.get('fallback_precision', 'FP16').upper(),
                    PrecisionLevel.FP16,
                )

            if self.model is not None:
                opt = LaptopOptimizer(model=self.model, precision=precision)
                opt.quantize_model()
                info = opt.get_recommendation()
                print(f"  🤖 ALG-2 量化完成: {info['strategy']} "
                      f"(RAM={info['ram_mb']}MB, GPU={info['gpu_available']})")
        except Exception as e:
            # P543-包4b: 原 print —— ALG-2 量化跳过，模型保持原精度。升级为 logger.warning。
            _logger.warning(
                "[P543] ALG-2 量化跳过 degraded=skip_quantization impact=model_kept_at_original_precision err=%s",
                str(e)[:200])

    def _unified_init_optimizer(self) -> None:
        """[v17 合并] 统一训练: 所有子系统用同一个 optimizer 训练"""
        yaml = getattr(self, '_yaml_config', {})
        opt_cfg = yaml.get('optimizer', {})
        comp_cfg = yaml.get('components', [])

        scales = {}
        for entry in comp_cfg:
            if isinstance(entry, dict):
                n = entry.get('name', '')
                s = entry.get('lr_scale', 1.0)
                if n:
                    scales[n] = float(s)

        base_lr = float(opt_cfg.get('base_lr', 0.001))
        base_wd = float(opt_cfg.get('base_weight_decay', 1e-5))
        betas = tuple(opt_cfg.get('betas', [0.9, 0.999]))

        param_groups = []
        self._trainable_parts = []

        # ── 自动发现所有 nn.Module 可训练组件 ──
        # 替代原来逐个硬编码检查 model/bridge/vision_model 的方式
        candidate_modules = {}
        seen_ids = set()

        # 收集已知的关键模块（保持向后兼容）
        known_attrs = [
            ('model', 'model'),
            ('bridge', 'consciousness_bridge'),
            ('vision_model', 'vision_encoder'),
            ('audio_model', 'audio_encoder'),
            ('touch_model', 'touch_encoder'),
            ('H', 'hilbert_consciousness'),
        ]
        for attr_name, scale_key in known_attrs:
            obj = getattr(self, attr_name, None)
            if obj is not None and id(obj) not in seen_ids:
                candidate_modules[scale_key] = obj
                seen_ids.add(id(obj))

        # 收集 _extension_modules 中的所有 nn.Module
        ext = getattr(self, '_extension_modules', {})
        for ext_name, ext_obj in ext.items():
            if ext_obj is not None and isinstance(ext_obj, torch.nn.Module) and id(ext_obj) not in seen_ids:
                candidate_modules[ext_name] = ext_obj
                seen_ids.add(id(ext_obj))

        # 为每个有可训练参数的模块创建参数组
        seen_params = set()
        for name, obj in candidate_modules.items():
            if not isinstance(obj, torch.nn.Module):
                continue
            params = [p for p in obj.parameters() if p.requires_grad]
            if not params:
                continue
            lr_scale = scales.get(name, 0.3)
            unique_params = []
            for p in params:
                if not isinstance(p, torch.Tensor):
                    continue
                if p.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
                    continue
                ptr = p.data_ptr()
                if ptr not in seen_params:
                    seen_params.add(ptr)
                    unique_params.append(p)
            if unique_params:
                param_groups.append({
                    'params': unique_params,
                    'lr': float(base_lr * lr_scale),
                    'weight_decay': float(base_wd)
                })
                self._trainable_parts.append((name, obj))

        self.optimizer = torch.optim.AdamW(
            param_groups, lr=base_lr, weight_decay=base_wd, betas=betas)

        sch_cfg = yaml.get('scheduler', {})
        kind = sch_cfg.get('kind', 'cosine_warm_restarts')
        if kind == 'cosine_warm_restarts':
            T_0 = int(sch_cfg.get('T_0', 400))
            eta_min = base_lr * float(sch_cfg.get('eta_min_factor', 0.05))
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=T_0, eta_min=eta_min)
        else:
            self.scheduler = None

        total = sum(p.numel() for pg in param_groups for p in pg['params'])
        print(f"\n  ── [v17 合并] 统一训练系统 ──")
        print(f"  (yaml 驱动: base_lr={base_lr:.5f}, optimizer=AdamW, 组件={len(self._trainable_parts)}个)")
        for name, _ in self._trainable_parts:
            count = sum(p.numel() for p in _.parameters() if p.requires_grad)
            print(f"    · {name:20s}  {count:,} params")
        print(f"  总可训练参数量: {total:,}")
        print(f"  optimizer: AdamW(lr={base_lr:.5f}, wd={base_wd:.2e}, "
              f"param_groups={len(param_groups)})")


__all__ = [
    "SelfEvolvingOrchestratorBootstrapMixin",
]
