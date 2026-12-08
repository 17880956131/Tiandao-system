# -*- coding: utf-8 -*-
"""
UnifiedTrainingOrchestrator + TrainerRegistry — 统一训练编制 v1.0

核心问题:
  系统有 6 层感知-认知-执行流水线, 但训练时被拆成 8 个独立孤岛,
  各自有独立的 optimizer / scheduler / checkpoint / 训练循环。
  实际上它们应该作为一条流水线整体训练。

解决方案:
  ┌──────────────────────────────────────────────────────────────┐
  │  UnifiedTrainingOrchestrator (单一行编制节点)                  │
  │                                                              │
  │  TrainerRegistry: 注册表 — 所有可训练组件自动注册              │
  │    ├── model          (SelfAssemblingModel)                    │
  │    ├── perception     (Vision/Audio/Touch/P roj/NoiseHead)    │
  │    ├── alignment      (align_fc, fusion_weight)               │
  │    ├── consciousness  (HilbertBridge, TrainableConsciousness) │
  │    ├── verification   (TripleVerifier, DualLineOrch)          │
  │    └── knowledge      (LearnOrchestrator, KG)                 │
  │                                                              │
  │  Unified Optimizer: 单一 AdamW, 但每个组件独立 param_group    │
  │    → 不同组件可设不同 lr / weight_decay                       │
  │                                                              │
  │  Unified Forward:   感知→融合→核心→意识→验证→知识→输出        │
  │  Unified Backward:   复合 loss = Σ(w_i × loss_i) +            │
  │                      coherence_wave_delta + 三线一致性         │
  │  Unified Checkpoint: 一份 .pt 包含全部组件 state_dict          │
  └──────────────────────────────────────────────────────────────┘

使用:
  orch = UnifiedTrainingOrchestrator()
  orch.register("model", model, lr=1e-3, weight_decay=1e-5)
  orch.register("vision_proj", vp, lr=5e-4)
  orch.build_optimizer()

  for epoch in range(epochs):
      orch.train_step(sensory_batch, text_batch)
  orch.save_checkpoint("unified_system.pt")
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import inspect
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.trainer_types import TrainStepResult
import os
import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from common.L5_2_services.orchestrators.unified.training._types import (
    ComponentEntry, OrchestratorConfig, RegisteredComponent,
)
from common.L5_2_services.orchestrators.unified.training._features import (
    TrainingFeatureConfig,
)
from common.L5_2_services.orchestrators.unified.training._utils import (
    _resolve_device, _import_and_instantiate,
)
from common.L5_2_services.orchestrators.unified.training._feature_mixins import (
    QualityGateMixin,
    CheckpointRollbackMixin,
    TrainingMetricsMixin,
    FastAdaptMixin,
    TrainingLockMixin,
    AdaptiveLearningMixin,
    EWCMixin,
    ReplayMixin,
    IncrementalLearningMixin,
    MultimodalMixin,
    AuxiliaryLossMixin,
)
# [P992] 规律沉淀生产采集 Mixin（P168 扩展：窗口真实统计→候选→状态机→sqlite 记忆持久层）
from common.L5_2_services.orchestrators.unified.training.pattern_sedimentation_mixin import (
    PatternSedimentationMixin,
)

_l = logging.getLogger(__name__)
logger = get_logger("unified_orch")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class TrainerRegistry(BaseModule):
    def __init__(self):
        self._components: Dict[str, RegisteredComponent] = {}
        self._order: List[str] = []

    def register(self, name: str, module: Any,
                 lr: float = 1e-3, weight_decay: float = 1e-5,
                 lr_scale: float = 1.0,
                 priority: int = 50,
                 train_forward: Optional[Callable] = None) -> RegisteredComponent:
        comp = RegisteredComponent(
            name=name, module=module,
            param_group_config={"lr": lr * lr_scale, "weight_decay": weight_decay},
            train_forward=train_forward, priority=priority)
        self._components[name] = comp
        if name not in self._order:
            self._order.append(name)
        self._order.sort(key=lambda n: self._components[n].priority)
        return comp

    def unregister(self, name: str):
        self._components.pop(name, None)
        if name in self._order:
            self._order.remove(name)

    def get(self, name: str) -> Optional[RegisteredComponent]:
        return self._components.get(name)

    def disable(self, name: str):
        if name in self._components:
            self._components[name].enabled = False

    @property
    def components(self) -> list:
        return [(n, self._components[n]) for n in self._order if self._components[n].enabled]

    def collect_param_groups(self, default_lr: float = 1e-3,
                             default_wd: float = 1e-5,
                             trainable_groups: Optional[set] = None) -> List[dict]:
        """收集进入统一优化器的参数组。

        [P866/P0] trainable_groups 为配置驱动白名单（来自 yaml optimizer.trainable_groups，
        Python 不写死组件名）：非 None 时只收名单内组件；None = 回退现状（收全部）。
        """
        groups = []
        seen_params: set = set()
        for name, comp in self.components:
            if trainable_groups is not None and name not in trainable_groups:
                continue
            params = []
            if isinstance(comp.module, nn.Module):
                params = [p for p in comp.module.parameters() if p.requires_grad]
            elif isinstance(comp.module, nn.Parameter):
                if comp.module.requires_grad:
                    params = [comp.module]
            elif hasattr(comp.module, 'named_parameters'):
                params = [p for _, p in comp.module.named_parameters() if p.requires_grad]

            # 去重：避免同一参数出现在多个 param_group 中
            unique_params = []
            for p in params:
                pid = id(p)
                if pid not in seen_params:
                    seen_params.add(pid)
                    unique_params.append(p)

            if unique_params:
                pg = {"params": unique_params, "name": name}
                pg.update(comp.param_group_config)
                if "lr" not in pg:
                    pg["lr"] = default_lr
                if "weight_decay" not in pg:
                    pg["weight_decay"] = default_wd
                groups.append(pg)
        return groups

    def state_dict(self) -> dict:
        sd = {}
        for name, comp in self.components:
            if isinstance(comp.module, nn.Module):
                sd[name] = comp.module.state_dict()
            elif hasattr(comp.module, 'state_dict'):
                try:
                    sd[name] = comp.module.state_dict()
                except Exception as e:
                    _l.debug("TAG-UO-1: %s", e)
        return sd

    def load_state_dict(self, state: dict):
        loaded = 0
        for name, comp in self.components:
            if name in state and isinstance(comp.module, nn.Module):
                try:
                    comp.module.load_state_dict(state[name], strict=False)
                    loaded += 1
                except Exception as e:
                    _l.debug("TAG-UO-2: %s", e)
        return loaded

    def train(self):
        for _, comp in self.components:
            if isinstance(comp.module, nn.Module):
                comp.module.train()

    def eval(self):
        for _, comp in self.components:
            if isinstance(comp.module, nn.Module):
                comp.module.eval()

    def to(self, device):
        import logging
        _log = logging.getLogger(__name__)
        for name, comp in self.components:
            if isinstance(comp.module, nn.Module):
                try:
                    comp.module.to(device)
                except Exception as e:
                    _log.debug("组件 %s 迁移到设备 %s 失败，继续在当前设备运行: %s", name, device, e)

    def collect_all_params(self) -> List[Any]:
        params = []
        seen = set()
        for _, comp in self.components:
            if isinstance(comp.module, nn.Module):
                for p in comp.module.parameters():
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
            elif isinstance(comp.module, nn.Parameter) and comp.module.requires_grad:
                if id(comp.module) not in seen:
                    seen.add(id(comp.module))
                    params.append(comp.module)
        return params


def _rng_persist_enabled() -> bool:
    """[P1038] 检查点是否落 RNG 束（配置 training_generation.checkpoint_rng.persist_rng）。

    缺省 True（续跑位复现需要）；配置读取失败回退 True，不抛异常。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        _g = load_yaml_config("training_generation", required=False) or {}
        _tg = _g.get("training_generation", {}) or {}
        return bool((_tg.get("checkpoint_rng", {}) or {}).get("persist_rng", True))
    except Exception as e:  # noqa: BLE001
        logger.warning("P1038: checkpoint_rng 配置读取失败，按 persist_rng=true 处理: %s", e)
        return True


def _collect_rng_state() -> dict:
    """收集 Python/NumPy/torch RNG 状态束。

    CPU 三路必采；torch CUDA 仅在可用时采集（本机默认 CPU/Intel，不可假设 CUDA）。
    每路独立容错，单路失败不影响其余；返回 dict 可被 torch.save 序列化。
    """
    import random as _random
    state: Dict[str, Any] = {"python": _random.getstate()}
    try:
        state["numpy"] = np.random.get_state()
    except Exception as e:  # noqa: BLE001
        logger.warning("P1038: NumPy RNG 状态采集失败: %s", e)
    try:
        import torch
        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception as e:  # noqa: BLE001
        logger.warning("P1038: torch RNG 状态采集失败: %s", e)
    return state


def _restore_rng_state(state: Optional[dict]) -> None:
    """按状态束恢复 RNG（与 _collect_rng_state 对称）。

    每路独立容错，失败仅 warning、不阻断检查点恢复；CUDA 束仅在当前可用时恢复。
    """
    if not isinstance(state, dict):
        return
    import random as _random
    if "python" in state:
        try:
            _random.setstate(state["python"])
        except Exception as e:  # noqa: BLE001
            logger.warning("P1038: Python RNG 恢复失败: %s", e)
    if "numpy" in state:
        try:
            np.random.set_state(state["numpy"])
        except Exception as e:  # noqa: BLE001
            logger.warning("P1038: NumPy RNG 恢复失败: %s", e)
    if "torch_cpu" in state or "torch_cuda" in state:
        try:
            import torch
            if "torch_cpu" in state:
                torch.set_rng_state(state["torch_cpu"])
            if "torch_cuda" in state and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception as e:  # noqa: BLE001
            logger.warning("P1038: torch RNG 恢复失败: %s", e)


class UnifiedTrainingOrchestrator(
    QualityGateMixin,
    CheckpointRollbackMixin,
    TrainingMetricsMixin,
    FastAdaptMixin,
    TrainingLockMixin,
    AdaptiveLearningMixin,
    EWCMixin,
    ReplayMixin,
    IncrementalLearningMixin,
    MultimodalMixin,
    AuxiliaryLossMixin,
    PatternSedimentationMixin,  # [P992] 规律沉淀采集/状态机/记忆持久层
    BaseModule,
):
    """(P37 审计：统一训练编排器。项目共11个训练级Orchestrator，此为核心入口。)"""

    def __init__(self, device: str = "cpu",
                 feature_config: Optional["TrainingFeatureConfig"] = None,
                 config_yaml_path: Optional[str] = None):
        """初始化统一训练编排器（配置驱动 v4.0）

        Args:
            device: 训练设备
            feature_config: TrainingFeatureConfig 实例（优先）
            config_yaml_path: YAML 路径（feature_config 为 None 时使用）
        """
        self.registry = TrainerRegistry()
        self.device = device
        # [P866] 保留原始 YAML 路径，供 optimizer 段（trainable_groups/freeze_components）
        # 直接读取——TrainingFeatureConfig._from_dict 只识别已知键，会静默丢弃未知段。
        self._config_yaml_path = config_yaml_path
        self._optimizer: Optional[optim.Optimizer] = None
        self._scheduler = None
        self._amp_trainer = None

        self._step = 0
        self._epoch = 0
        self._loss_history: List[Dict[str, float]] = []
        self._controller: Optional[Any] = None

        # ── 加载配置（配置驱动，消除硬编码）──
        if feature_config is not None:
            self._cfg = feature_config
        elif config_yaml_path is not None:
            self._cfg = TrainingFeatureConfig.from_yaml(config_yaml_path)
        else:
            from common.L3_0_base.config.config_router import get_config_path
            _default_yaml = get_config_path(
                "services_training_unified_unified_training", required=True)
            self._cfg = TrainingFeatureConfig.from_yaml(_default_yaml)

        self._best_loss = self._cfg.general.best_loss_initial

        # ── 配置驱动：各训练特征通过 Mixin 基类下层初始化 ──
        self._init_quality_gate(self._cfg)
        self._init_checkpoint_rollback(self._cfg)

        self._init_training_metrics(self._cfg)
        self._init_fast_adapt(self._cfg)
        self._init_training_lock(self._cfg)
        self._init_adaptive_learning(self._cfg)

        self._init_ewc(self._cfg)
        self._init_replay(self._cfg)
        self._init_incremental_learning(self._cfg)
        self._init_multimodal(self._cfg)
        self._init_auxiliary_loss(self._cfg)
        self._init_pattern_sedimentation(self._cfg)  # [P992] 规律沉淀采集装配（失败自关）

    def register(self, name: str, module: Any, **kwargs) -> RegisteredComponent:
        return self.registry.register(name, module, **kwargs)

    def attach_pipeline_controller(self, controller: Any) -> "UnifiedTrainingOrchestrator":
        if controller is None:
            return self
        try:
            controller.attach_trainer(self)
            controller.attach_system(getattr(self, '_system', None))
            cs_bridge = getattr(self, '_consciousness_bridge', None)
            if cs_bridge is not None and hasattr(controller, 'attach_bridge'):
                controller.attach_bridge(cs_bridge)
            self._controller = controller
            logger.info("TrainingPipelineController 已集成到统一训练编排器")
        except Exception as exc:
            logger.info("TrainingPipelineController 集成跳过: %s", exc)
        return self

    def load_registry_from_config(self, config: OrchestratorConfig,
                                   existing_instances: Optional[Dict[str, Any]] = None) -> int:
        existing = existing_instances or {}
        registered = 0
        for entry in config.components:
            if not entry.enabled:
                logger.info("Skipping disabled component: %s", entry.name)
                continue

            module = existing.get(entry.name)
            if module is None and entry._class:
                try:
                    module = _import_and_instantiate(entry._class, entry.init_kwargs)
                    logger.info("Instantiated %s from %s", entry.name, entry._class)
                except Exception as e:
                    logger.warning("Failed to instantiate %s (%s): %s", entry.name, entry._class, e)
                    continue

            if module is None:
                logger.debug("No instance for %s, deferring registration", entry.name)
                self.registry.register(entry.name, None,
                                       lr=config.base_lr, weight_decay=entry.weight_decay,
                                       lr_scale=entry.lr_scale, priority=entry.priority)
                continue

            lr = config.base_lr * entry.lr_scale
            self.register(entry.name, module,
                          lr=lr, weight_decay=entry.weight_decay,
                          lr_scale=entry.lr_scale, priority=entry.priority)
            registered += 1

        self.device = _resolve_device(config.device)
        logger.info("Loaded %d components from config", registered)
        return registered

    def build_optimizer(self, lr: float = 1e-3, weight_decay: float = 1e-5,
                        betas: Tuple = (0.9, 0.999),
                        scheduler_kind: str = "cosine_warm_restarts",
                        scheduler_T_0: int = 400,
                        scheduler_eta_min_factor: float = 0.05):
        # [P866] 配置驱动的优化器治理段（trainable_groups 白名单 / freeze_components 冻结）。
        # 名单只来自 yaml，Python 不写死组件名（P363/P340）；键缺失 → 回退现状并 WARNING。
        policy = self._read_optimizer_policy()

        freeze_names = policy.get("freeze_components")
        if freeze_names:
            self._apply_freeze_list(freeze_names)
        else:
            logger.warning("optimizer.freeze_components 配置缺失/为空：未冻结组件（回退现状）")

        trainable_groups = policy.get("trainable_groups")
        if trainable_groups:
            trainable_set = set(trainable_groups)
            excluded = [n for n, _ in self.registry.components
                        if n not in trainable_set]
            if excluded:
                logger.info("P0 白名单过滤：%d 个注册组件不进入统一优化器: %s",
                            len(excluded), ", ".join(excluded))
        else:
            # 防其他构造点静默破坏：缺键显式告警，行为保持收全部。
            logger.warning("optimizer.trainable_groups 配置缺失/为空：收全部注册参数（回退现状）")
            trainable_set = None

        param_groups = self.registry.collect_param_groups(
            default_lr=lr, default_wd=weight_decay,
            trainable_groups=trainable_set)
        if not param_groups:
            self._optimizer = None
            self._scheduler = None
            if trainable_set is not None:
                # [P1043 批次七] 白名单激活但零交集：无可训参数可入组。torch Optimizer
                # 基类拒绝空参数列表（AdamW 构造抛 ValueError: optimizer got an
                # empty parameter list），不存在"空组 AdamW 占位"形态。口径与引擎侧
                # build_unified_optimizer 空组 return None
                # （whole_brain/unified_optimizer_mixin.py:287-289）及本方法 None
                # 分支一致：_optimizer=None，train_step 显式返回 not-built 错误，
                # 不伪造优化动作；本地脑区回路不受影响。
                logger.warning("P0 白名单激活但无匹配注册组件：无可训参数组，跳过优化器构建"
                               "（_optimizer=None，本地脑区回路不受影响）")
            else:
                logger.warning("No trainable parameters found in registry")
            return

        self._optimizer = None
        self._scheduler = None
        # [P874-3] P608 闸门挂起窗口（P711 同款）：本 torch 版本的 optimizer 构造会触发
        # torch._dynamo trace_rules 对候选名单（含 onnxruntime/cv2）做 find_spec 探测，
        # P608 闸门 find_spec 直接 raise → 装配失败。探测只查 spec 不装载（闸门语义=禁
        # 装载），故构造窗口临时挂起，finally 立即恢复——对真实 import 的拦截不变。
        _gates = [m for m in sys.meta_path if getattr(m, "_p608_gate", False)]
        try:
            if _gates:
                for _g in _gates:
                    sys.meta_path.remove(_g)
            self._optimizer = optim.AdamW(param_groups, lr=lr,
                                          betas=betas, weight_decay=weight_decay)

            if scheduler_kind == "cosine_warm_restarts":
                self._scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    self._optimizer, T_0=scheduler_T_0, T_mult=1,
                    eta_min=lr * scheduler_eta_min_factor)
            else:
                self._scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self._optimizer, mode='min', patience=5, factor=0.5)
        finally:
            if _gates:
                for _g in reversed(_gates):
                    sys.meta_path.insert(0, _g)

        logger.info("Optimizer built: %d param groups, total params=%d",
                     len(param_groups),
                     sum(sum(p.numel() for p in pg['params']) for pg in param_groups))

        try:
            from common.L2_0_tools.training.mixed.precision.trainer import MixedPrecisionTrainer
            self._amp_trainer = MixedPrecisionTrainer(
                model=None, optimizer=self._optimizer,
                device=torch.device(self.device),
                accumulation_steps=1, grad_clip=1.0)
        except Exception:
            self._amp_trainer = None

        # [P866 P2] 梯度检查点接线（复用既有 GradientCheckpointManager/apply_checkpointing，
        # 禁新实现）：配置门控 performance.gradient_checkpointing，幂等（_p866_gcp_applied），
        # 异常全吞降级；checkpoint_layers=[] 时 apply_checkpointing 选择性清单零命中=不包装，
        # 已构建优化器的参数张量对象不变，loss 链零影响。
        self._apply_gradient_checkpointing()

    def _read_optimizer_policy(self) -> Dict[str, Any]:
        """读取治理段（trainable_groups / freeze_components）。

        TrainingFeatureConfig._from_dict 只实例化已知键，未知段被静默丢弃，
        故此处绕过 dataclass 直接读原始文件。[P866 二次装配修复] 候选顺序：
        1) 构造时显式传入的 config_yaml_path（生产首装 _get_orchestrator 传
           training_features.yaml）；
        2) 始终追加 config_router 路由候选（懒加载 unified_training_bridge 构造时
           不传 config_yaml_path，主候选读不到治理键时由路由兜底）。
        仅当某段含治理键（trainable_groups / freeze_components）才采用，避免把
        引擎旧 optimizer 段（kind/base_lr/groups）误当治理段。异常/全缺 → 空 dict。
        """
        candidates: List[str] = []
        if self._config_yaml_path and os.path.exists(self._config_yaml_path):
            candidates.append(self._config_yaml_path)
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(
                "services_training_unified_unified_training", required=False)
            if routed and routed not in candidates:
                candidates.append(routed)
        except Exception as e:
            _l.debug("optimizer 配置路由解析失败: %s", e)

        for path in candidates:
            try:
                import yaml
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:
                _l.debug("optimizer 配置段读取失败(%s): %s", path, e)
                continue
            if not isinstance(data, dict):
                continue
            tf = data.get("training_features", {})
            opt = None
            if isinstance(tf, dict) and isinstance(tf.get("optimizer"), dict):
                opt = tf["optimizer"]
            elif isinstance(data.get("optimizer"), dict):
                opt = data["optimizer"]
            if opt and ("trainable_groups" in opt or "freeze_components" in opt):
                return opt
        return {}

    def _apply_freeze_list(self, freeze_names: List[str]) -> int:
        """按配置名单把组件参数置 requires_grad=False（照搬引擎 _freeze_components 模式，
        optimizer_utils_mixin.py:91-128）。只冻结名单内组件；不在名单的组件
        （含保留局部 Adam 回路的 world_model/jepa_encoder/spiking_cnn）绝不冻结。

        [P907§十二] offload_frozen=true 时，大冻结组件（>=offload_min_params）冻结后
        释放参数内存（p.data=torch.empty(0)）并 registry.disable——这些组件在统一训练
        train_step 中不被 forward 调用（实证：train_step 只读 batch_state 预计算的
        brain_fluid_loss float，不调用 brain_fluid.tick()），世代提交从磁盘复制（P883），
        检查点 state_dict() 跳过 disabled 组件。释放 2.1GB 常驻。

        Returns:
            冻结参数总数
        """
        frozen_total = 0
        # [P907§十二] offload 配置（同 optimizer 段，Python 不写死阈值 P363）
        _pol = self._read_optimizer_policy()
        _offload_on = bool(_pol.get("offload_frozen", False))
        _offload_min = int(_pol.get("offload_min_params", 50_000_000))
        offloaded = []
        for name in freeze_names:
            comp = self.registry.get(name)
            if comp is None or comp.module is None:
                logger.debug("冻结跳过：注册表无组件 %s", name)
                continue
            mod = comp.module
            if not (_HAS_TORCH and isinstance(mod, nn.Module)):
                logger.debug("冻结跳过：非 nn.Module: %s", name)
                continue
            n = 0
            for p in mod.parameters():
                if p.requires_grad:
                    p.requires_grad = False
                    n += p.numel()
            frozen_total += n
            total_params = sum(p.numel() for p in mod.parameters())
            logger.info("已冻结组件: %s (%d 参数)", name, total_params)

            # [P907§十二] 大冻结组件 offload：释放参数内存 + registry.disable
            if _offload_on and total_params >= _offload_min:
                try:
                    # [P995 根因闭合 2026-11-03] 跳过 bind 挂入的外部活组件参数，防 empty(0) 注入
                    _skip_off: set = set()
                    _lb_off = getattr(mod, "liquid_bridge", None)
                    for _m_off in (getattr(mod, "_bound_upper", None),
                                   getattr(mod, "_bound_lower", None),
                                   getattr(_lb_off, "_bound_concept_storage", None),
                                   getattr(_lb_off, "_bound_matrix", None),
                                   getattr(_lb_off, "_bound_hardening", None)):
                        if _m_off is not None and hasattr(_m_off, "parameters"):
                            _skip_off.update(id(p) for p in _m_off.parameters())
                    _n_off = sum(p.numel() for p in mod.parameters() if id(p) not in _skip_off)
                    for p in mod.parameters():
                        if id(p) in _skip_off:
                            continue
                        p.data = torch.empty(0, device=self.device)
                    self.registry.disable(name)
                    import gc as _gc_off
                    _gc_off.collect()
                    offloaded.append(f"{name}({total_params // 1_000_000}M)")
                    logger.info(
                        "[P907§十二] 冻结组件 offload: %s (%d 参数) 内存已释放, registry disabled",
                        name, total_params)
                except Exception as _e_off:  # noqa: BLE001 — offload 失败不阻断准入
                    logger.warning("[P907§十二] offload %s 失败(不阻断): %s", name, _e_off)
        if offloaded:
            logger.info("[P907§十二] offload 完成: %s", ", ".join(offloaded))
        if frozen_total > 0:
            logger.info("参数冻结完成: %d 参数已冻结 (%d 个组件)",
                        frozen_total, len(freeze_names))
        return frozen_total

    def _read_perf_checkpoint_cfg(self) -> Dict[str, Any]:
        """[P866 P2] 读取 performance.gradient_checkpointing 原始段。

        TrainingFeatureConfig._from_dict 不识别该键会静默丢弃，故绕过 dataclass
        直接读原始 YAML：优先构造期显式 config_yaml_path（生产传 training_features.yaml，
        该文件无 performance 段），其次 config_router 兜底 unified_training.yaml；
        兼容 training_features.performance 与顶层 performance 两种嵌套。
        任何异常/缺段 → 空 dict，调用方按 enabled=False 降级（不包装）。
        """
        candidates: List[str] = []
        if self._config_yaml_path and os.path.exists(self._config_yaml_path):
            candidates.append(self._config_yaml_path)
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(
                "services_training_unified_unified_training", required=False)
            if routed and routed not in candidates:
                candidates.append(routed)
        except Exception as e:
            _l.debug("gradient_checkpointing 配置路由解析失败: %s", e)

        for path in candidates:
            try:
                import yaml
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:
                _l.debug("gradient_checkpointing 配置读取失败(%s): %s", path, e)
                continue
            if not isinstance(data, dict):
                continue
            perf = None
            tf = data.get("training_features", {})
            if isinstance(tf, dict) and isinstance(tf.get("performance"), dict):
                perf = tf["performance"].get("gradient_checkpointing")
            elif isinstance(data.get("performance"), dict):
                perf = data["performance"].get("gradient_checkpointing")
            if isinstance(perf, dict):
                return perf
        return {}

    def _apply_gradient_checkpointing(self) -> None:
        """[P866 P2] 对已注册 nn.Module 组件按配置接线梯度检查点（幂等/门控/降级）。

        复用 L2_0_tools/training/train_system/gradient_checkpoint.py 既有机制
        （GradientCheckpointManager + apply_checkpointing），不新写包装类、不加装饰器（P340）。
        - 门控：performance.gradient_checkpointing.enabled，缺省 False；
        - checkpoint_layers 三语义（与 apply_checkpointing 契约严格对齐，禁止 falsy 折叠）：
          None → 自动扫描分支（should_checkpoint 未登记时返回全局 enabled；apply_checkpointing
                 在该分支逐层递归，故为"全层级嵌套包装"而非"仅顶层一层"，代价需评估）；
          [] → 选择性清单分支零命中 → 不包装任何层（unified_training.yaml 现状=[], 见 P1014 §十）；
          非空列表 → 仅包装指定层名（层名为组件直接子模块名，需运行期枚举，禁猜）；
        - 幂等：_p866_gcp_applied 守卫，build_optimizer 二次调用（脑区组件重建 :982）不重复包装；
        - 降级：任何异常全吞并 WARNING，不影响优化器/loss 链。
        包装只改前向重计算路径，参数张量对象不变，已构建优化器的参数引用不受影响。
        """
        if getattr(self, "_p866_gcp_applied", False):
            return
        try:
            cfg = self._read_perf_checkpoint_cfg()
            if not cfg.get("enabled", False):
                return
            raw_layers = cfg.get("checkpoint_layers")
            # 语义契约：None 必须透传 None（apply_checkpointing 自动扫描分支），
            # [] 必须透传 []（选择性清单零命中）；禁止 `or []` falsy 折叠把 None 折成 []
            # （与 unified_optimizer_mixin.py 主路径 "auto_scan if _gcp_layers is None" 对齐）。
            layers = None if raw_layers is None else list(raw_layers)
            from common.L2_0_tools.training.train_system.gradient_checkpoint import (
                GradientCheckpointManager,
                apply_checkpointing,
            )
            manager = GradientCheckpointManager()
            manager.enable()
            scanned = 0
            for _name, comp in self.registry.components:
                mod = comp.module
                if not (_HAS_TORCH and isinstance(mod, nn.Module)):
                    continue
                try:
                    apply_checkpointing(mod, manager, layers)
                    scanned += 1
                except Exception as e:
                    logger.debug("梯度检查点包装跳过组件 %s: %s", _name, e)
            self._p866_gcp_applied = True
            logger.info("[P866-P2] 梯度检查点接线完成: 扫描 %d 个 nn.Module 组件, layers=%s",
                        scanned, "auto_scan" if layers is None else (layers or "[]"))
        except Exception as e:
            logger.warning("[P866-P2] 梯度检查点接线失败(降级=不包装): %s", str(e)[:200])

    def _read_memory_reclaim(self) -> Dict[str, Any]:
        """[P866 P3] 读取 memory_reclaim 原始段（in_step_low_free_gb 阈值，缺省 6.0）。

        与路径B（training_step_mixin.py:812 load_yaml_config("unified_training")["memory_reclaim"]）
        同源：优先 config_router 路由名 unified_training；异常/缺段回退构造期显式 YAML 与
        services_training_unified_unified_training 路由原始读取；任何异常 → 空 dict（调用方走缺省 6.0）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            routed = load_yaml_config("unified_training", required=False) or {}
            mr = routed.get("memory_reclaim")
            if isinstance(mr, dict):
                return mr
        except Exception as e:
            _l.debug("memory_reclaim 路由读取失败: %s", e)

        candidates: List[str] = []
        if self._config_yaml_path and os.path.exists(self._config_yaml_path):
            candidates.append(self._config_yaml_path)
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path(
                "services_training_unified_unified_training", required=False)
            if routed and routed not in candidates:
                candidates.append(routed)
        except Exception as e:
            _l.debug("memory_reclaim 配置路由解析失败: %s", e)

        for path in candidates:
            try:
                import yaml
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:
                _l.debug("memory_reclaim 配置读取失败(%s): %s", path, e)
                continue
            if not isinstance(data, dict):
                continue
            tf = data.get("training_features", {})
            mr = None
            if isinstance(tf, dict) and isinstance(tf.get("memory_reclaim"), dict):
                mr = tf["memory_reclaim"]
            elif isinstance(data.get("memory_reclaim"), dict):
                mr = data["memory_reclaim"]
            if isinstance(mr, dict):
                return mr
        return {}

    def unified_forward(self, sensory: np.ndarray,
                        text_tokens: torch.Tensor,
                        consciousness_state: Optional[torch.Tensor] = None
                        ) -> Dict[str, Any]:
        self.registry.train()
        outputs: Dict[str, Any] = {}

        if consciousness_state is None and isinstance(sensory, np.ndarray):
            consciousness_state = self._encode_sensory_to_consciousness(sensory)

        model_comp = self.registry.get("model")
        if model_comp and isinstance(model_comp.module, nn.Module):
            model = model_comp.module
            # [P875-5] 类型防护：registry["model"] 被非语言模型组件覆盖时（历史 CompleteTrainer
            # 漂移实锤：有 vocab_size+forward 骗过属性检查，forward 内部调 train() 缺参 → 连锁
            # 异常 → loss 归零），显式跳过并告警，不硬调 forward 冒充语言建模（禁假 L6）。
            if model.__class__.__name__ != "FourHeadLanguageModel":
                _l.warning("registry['model'] 类型漂移(生产定位): %s，跳过语言前向——装配竞态需查",
                           model.__class__.__name__)
                return outputs
            with torch.set_grad_enabled(self.registry.get("model").enabled):
                # [P874] 适配 FourHeadLanguageModel 接口：(input_ids, labels, prefix) → (logits, loss, meta)
                # 历史缺陷：原实现 `model.forward(text_tokens, consciousness_state)` 把意识向量当
                # labels 传入 + 期望 2 元素返回，而 FourHeadLanguageModel.forward 签名是
                # (input_ids, labels=None, prefix=None) 返回 (logits, loss, meta) 三元素；
                # 且 `model.lm_forward` 方法不存在——unified_forward 从未真正执行成功过
                # （编排器 registry 也从未装配组件）。此处改为标准自监督语言建模：
                # labels=右移（预测下一 token）、prefix=None（纯文本先真学，感知前缀后续接入）。
                _labels = text_tokens.roll(-1, dims=1) if text_tokens.size(1) >= 2 else None
                try:
                    _fwd = model.forward(text_tokens, labels=_labels, prefix=None)
                except TypeError:
                    _fwd = model.forward(text_tokens, _labels)
                if isinstance(_fwd, (tuple, list)) and len(_fwd) == 3:
                    outputs["logits"], _lm_loss, _meta = _fwd
                    outputs["lm_loss"] = _lm_loss if _lm_loss is not None else torch.tensor(0.0, device=self.device)
                elif isinstance(_fwd, (tuple, list)) and len(_fwd) == 2:
                    outputs["logits"], _meta = _fwd
                    outputs["lm_loss"] = torch.tensor(0.0, device=self.device)
                else:
                    outputs["logits"] = _fwd
                    outputs["lm_loss"] = torch.tensor(0.0, device=self.device)

            # [P874] 模型已返回 loss 时不再重复计算 CE（防双计）；仅当无 loss 时兜底
            if outputs.get("lm_loss") is None:
                if text_tokens.size(1) >= 3:
                    lm_loss = F.cross_entropy(
                        outputs["logits"][:, :-1, :].reshape(-1, model.vocab_size),
                        text_tokens[:, 1:].reshape(-1))
                    outputs["lm_loss"] = lm_loss
                else:
                    outputs["lm_loss"] = torch.tensor(0.0, device=self.device)

            outputs["attention"] = getattr(model, "last_attention", None)
            outputs["verification"] = getattr(model, "last_verification", None)

        return outputs

    def _encode_sensory_to_consciousness(self, sensory: np.ndarray
                                          ) -> Optional[torch.Tensor]:
        touch_comp = self.registry.get("touch_encoder")
        touch_feat = None
        if touch_comp and touch_comp.module is not None and touch_comp.enabled:
            try:
                touch_t = torch.tensor(sensory[:1], device=self.device, dtype=torch.float32)
                touch_feat = touch_comp.module(touch_t).detach()
            except Exception as e:
                logger.warning("_encode_sensory_to_consciousness 操作失败: %s", e)

        vision_comp = self.registry.get("vision_encoder")
        vision_feat = None
        if vision_comp and vision_comp.module is not None and vision_comp.enabled:
            try:
                if len(sensory.shape) == 4 and sensory.shape[1] == 3:
                    vision_t = torch.tensor(sensory[:1], device=self.device, dtype=torch.float32)
                    vision_feat = vision_comp.module(vision_t).detach()
            except Exception as e:
                logger.warning("_encode_sensory_to_consciousness 操作失败: %s", e)

        audio_comp = self.registry.get("audio_encoder")
        audio_feat = None
        if audio_comp and audio_comp.module is not None and audio_comp.enabled:
            try:
                if sensory.shape[-1] >= 80:
                    audio_t = torch.tensor(sensory[:1], device=self.device, dtype=torch.float32)
                    if audio_t.dim() == 2:
                        audio_t = audio_t.unsqueeze(1)
                    audio_feat = audio_comp.module(audio_t)
            except Exception as e:
                logger.warning("_encode_sensory_to_consciousness 操作失败: %s", e)

        bridge_comp = self.registry.get("consciousness_bridge")
        if bridge_comp and bridge_comp.enabled and bridge_comp.module is not None:
            try:
                bridge_comp.module.compute_hilbert_state(sensory)
                if touch_feat is not None:
                    bridge_comp.module.inject_touch_features(touch_feat)
                if audio_feat is not None:
                    bridge_comp.module.inject_audio_features(audio_feat)
                if vision_feat is not None:
                    bridge_comp.module.inject_vision_features(vision_feat)
                return bridge_comp.module.consciousness_modulation_vec(
                    bridge_comp.module._last_coherence,
                    bridge_comp.module._last_entropy,
                    bridge_comp.module._last_purity).unsqueeze(0)
            except Exception:
                _l.debug("encode_sensory: %s", traceback.format_exc()[-120:])

        return None

    def compute_consciousness_modulation(self, coherence: float, entropy: float,
                                          purity: float) -> torch.Tensor:
        bridge_comp = self.registry.get("consciousness_bridge")
        if bridge_comp and bridge_comp.enabled:
            try:
                mod = bridge_comp.module.consciousness_modulation_vec(
                    coherence, entropy, purity)
                return mod
            except Exception as e:
                _l.debug("TAG-UO-3: %s", e)
        return torch.zeros(128)



    def train_step(self, sensory: np.ndarray, text_tokens: torch.Tensor,
                   coherence: float = 0.5, entropy: float = 0.3,
                   purity: float = 1.0, images: Optional[torch.Tensor] = None
                   ) -> Dict[str, float]:
        """配置驱动的训练步骤（v5.0 管道化）
        
        从 unified_training.yaml 的 pipeline_steps 读取步骤列表，
        按 priority 排序后动态执行。
        """
        if self._optimizer is None:
            return {"error": "optimizer not built"}

        # [P866-P4] 宿主内存保护门闸（规则 W 强制，2026-10-27）：训练步开始前查物理
        # 空闲内存，低于危险线（memory_reclaim.in_step_danger_free_gb，默认 2.0GB）则跳过
        # 本轮训练（不执行前向/反向），防 C++ 分配失败原生崩溃（0xc06D007F 四次实证）。
        # 训练停摆好过系统被杀；free 回升后下一轮自动恢复。探测复用 P515 实证的
        # win32_ctypes.mem_status（ctypes 直调，psutil 在 Job Object 下可静默退出）。
        try:
            _free_p4 = None
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32p4
                _st_p4 = _w32p4.mem_status()
                if _st_p4:
                    _free_p4 = _st_p4[1] / (1024 ** 3)
            except Exception:  # noqa: BLE001 — 探测失败降级 psutil
                _free_p4 = None
            if _free_p4 is None:
                import psutil as _ps_p4
                _free_p4 = _ps_p4.virtual_memory().available / (1024 ** 3)
            if _free_p4 is not None:
                _mr_p4 = self._read_memory_reclaim() or {}
                _danger_p4 = float(_mr_p4.get("in_step_danger_free_gb", 2.0))
                if _free_p4 < _danger_p4:
                    logger.warning(
                        "[P866-P4] 宿主内存保护: free=%.2fGB<%.1fGB 危险线，跳过本轮训练步",
                        _free_p4, _danger_p4)
                    return {"skipped": True, "reason": "host_memory_protection",
                            "free_gb": round(_free_p4, 2),
                            "step": getattr(self, "_step", 0)}
        except Exception as e:
            logger.warning("train_step 操作失败: %s", e)

        # ── 构建管道步骤（按 priority 排序）──
        steps = sorted(
            [s for s in self._cfg.pipeline_steps if s.enabled],
            key=lambda s: s.priority
        )

        # ── 上下文字典，步骤间共享状态 ──
        ctx: Dict[str, Any] = {
            "sensory": sensory, "text_tokens": text_tokens,
            "coherence": coherence, "entropy": entropy, "purity": purity,
            "images": images,
            "total_loss": None, "current_loss": 0.0, "outputs": {},
            "lm_loss_val": 0.0, "c_loss_val": 0.0, "aux_total_val": 0.0,
            "aux_detail": {}, "ewc_loss_val": 0.0, "replay_loss_val": 0.0,
            "skipped": False, "reason": "", "should_return": False,
        }

        for step in steps:
            if ctx["should_return"]:
                break

            # 检查条件表达式
            if step.condition:
                try:
                    # 支持简单的条件：step % N == 0 或 属性检查
                    condition = step.condition
                    # 替换变量
                    condition = condition.replace("step", str(self._step))
                    condition = condition.replace("ewc_sample_interval", str(self._ewc_sample_interval))
                    condition = condition.replace("ewc_samples_collected", str(self._ewc_samples_collected))
                    condition = condition.replace("replay_interval", str(self._replay_interval))
                    if not eval(condition):
                        continue
                except Exception:
                    continue

            method_name = step.method
            method = getattr(self, method_name, None)
            # [P879-7] 守卫修复（五线 T4 根治重放——并行回滚冲掉后重实施）：
            # _backward_and_step/_zero_grad_and_prepare 是内联 elif 分支实现，类上无同名 def，
            # getattr 返回 None 被旧守卫静默 continue → backward/clip/step 从未执行，
            # 权重零更新、"loss 动权重不动"（113 张量 max|Δ|=0）根因。
            # 白名单放行内联方法，仅跳过真正未知方法；P875-5/6 防炸闸门分支原样保留。
            # [P879-8] 探针实证扩围（tmp/p879_8_gate_probe.py）：_compute_consciousness_loss/
            # _compute_controller_loss 同为内联 elif 分支、getattr None 被守卫截断——即使
            # bridge/controller 已装配，分支体也从未执行（实证 stub 装配下 bridge.calls=0/
            # on_batch calls=0/consciousness_loss=0.0）。二者分支体内均有前置条件保护
            # （bridge_comp 且 enabled / self._controller 非空），未装配时静默退出无副作用，
            # 故放行（装配后自然生效，行为与配置声明一致）。
            # _checkpoint_and_rollback 有意不放行（P879-8 决策）：其分支无前置条件，放行即
            # 激活 checkpoint_rollback.enabled=true 的自动回滚（rollback_patience=5 时对全部
            # 注册组件权重+optimizer 整体回滚，该机制从未被验证）；权重落盘已由
            # serve_train_coordinator 外层 _maybe_save_checkpoint（P874-4）独立承担，
            # 跳过不损失持久化。决策依据见 P879-8 专项文档。
            if method is None and method_name not in (
                "_backward_and_step", "_zero_grad_and_prepare",
                "_compute_consciousness_loss", "_compute_controller_loss",
                "_compute_thalamus_loss", "_compute_vision_recon_loss",
            ):
                continue

            try:
                if method_name == "acquire_training_lock":
                    if not method():
                        ctx["skipped"] = True
                        ctx["reason"] = "training_locked"
                        ctx["should_return"] = True
                        continue
                    ctx["was_locked"] = True  # 记录锁已获取

                elif method_name == "_zero_grad_and_prepare":
                    self._optimizer.zero_grad(set_to_none=True)
                    self._apply_fast_adapt_lr()

                elif method_name == "unified_forward":
                    ctx["outputs"] = self.unified_forward(sensory, text_tokens)
                    ctx["total_loss"] = ctx["outputs"].get("lm_loss", torch.tensor(0.0, device=self.device))
                    # [P893-9] lm_loss 标量透传：此前全仓只有 :869 初始化 0.0，
                    # 无任何写入点 → result["lm_loss"] 恒 0.0 → 协调器只能标
                    # 「lm=n/a(未透传)」，语言模型是否参与损失在生产不可观测。
                    # 这里把真实 outputs["lm_loss"] 落到 ctx，供结果/遥测/质量门消费。
                    try:
                        _lmv = ctx["outputs"].get("lm_loss", None)
                        if _lmv is not None:
                            ctx["lm_loss_val"] = (
                                float(_lmv.item()) if hasattr(_lmv, "item")
                                else float(_lmv))
                    except Exception as e:
                        logger.warning("train_step 操作失败: %s", e)
                    # [P993] 蒸馏辅助 loss 累进（锚 detach，MSE×w_anchor）：无锚/无目标键/
                    # 禁用 → None 静默零；生产当前 0 候选故恒 0，就绪但无锚为预期状态。
                    try:
                        _dl = self._compute_pattern_distill_loss(ctx["outputs"])
                        if _dl is not None and ctx["total_loss"] is not None:
                            ctx["total_loss"] = ctx["total_loss"] + _dl
                            ctx["distill_loss_val"] = float(_dl.item())
                    except Exception as e:
                        logger.warning("train_step 操作失败: %s", e)

                elif method_name == "_compute_vision_recon_loss":
                    # [VISION-WIRE] 真实像素帧 → GenerativeVisionEncoder 自监督重建损失，
                    # 并入统一 total_loss，随同一次 zero_grad/backward/step 更新（无独立优化器）。
                    # 规则 R：仅当 ctx["images"] 为真实非空张量才计算；无帧静默跳过，不造假。
                    # [P1 可观测] 各跳过分支显式打原因（无组件/禁用/非模块/无帧/空张量），
                    # 真实进图打帧形、grad_fn、z/recon 形状，便于定位卡点。
                    vis_comp = self.registry.get("vision_encoder")
                    if vis_comp is None:
                        ctx["vision_skip_reason"] = "no_vision_component"
                        _l.info("[VISION-P1] 视觉重建跳过: 编排器 registry 无 vision_encoder 组件")
                    elif not getattr(vis_comp, "enabled", False):
                        ctx["vision_skip_reason"] = "component_disabled"
                        _l.info("[VISION-P1] 视觉重建跳过: vision_encoder 组件 disabled")
                    elif not isinstance(vis_comp.module, nn.Module):
                        ctx["vision_skip_reason"] = "module_not_nnmodule"
                        _l.info("[VISION-P1] 视觉重建跳过: vision_encoder.module 非 nn.Module")
                    else:
                        _img = ctx.get("images")
                        if _img is None:
                            ctx["vision_skip_reason"] = "no_images_key"
                            _l.info("[VISION-P1] 视觉重建跳过: batch 无 images 键（无真实帧透传）")
                        elif not hasattr(_img, "numel"):
                            ctx["vision_skip_reason"] = "images_not_tensor:%s" % type(_img).__name__
                            _l.info("[VISION-P1] 视觉重建跳过: images 非张量 type=%s", type(_img).__name__)
                        elif _img.numel() == 0:
                            ctx["vision_skip_reason"] = "images_empty"
                            _l.info("[VISION-P1] 视觉重建跳过: images 空张量")
                        else:
                            try:
                                enc = vis_comp.module
                                _img = _img.to(self.device)
                                if _img.dim() == 3:
                                    _img = _img.unsqueeze(0)
                                # encode 出 z/recon 落 outputs，作为下游真实消费点证据
                                z, recon = enc.encode(_img)
                                recon_loss = enc.compute_recon_loss(_img)
                                ctx["outputs"]["vision_z"] = z
                                ctx["outputs"]["vision_recon"] = recon
                                if ctx["total_loss"] is None:
                                    ctx["total_loss"] = recon_loss
                                else:
                                    ctx["total_loss"] = ctx["total_loss"] + recon_loss
                                ctx["vision_loss_val"] = float(recon_loss.item())
                                ctx["vision_grad_fn"] = (
                                    type(recon_loss.grad_fn).__name__
                                    if recon_loss.grad_fn is not None else None)
                                ctx["vision_skip_reason"] = "real_image"
                                ctx["vision_image_shape"] = list(_img.shape)
                                _l.info(
                                    "[VISION-P1] 真实进图: shape=%s z_shape=%s recon_shape=%s "
                                    "recon_loss=%.6f grad_fn=%s",
                                    tuple(_img.shape),
                                    tuple(z.shape) if hasattr(z, "shape") else None,
                                    tuple(recon.shape) if hasattr(recon, "shape") else None,
                                    ctx["vision_loss_val"], ctx["vision_grad_fn"])
                            except Exception as e:
                                ctx["vision_skip_reason"] = "exception:" + str(e)[:80]
                                _l.warning("管道步骤 _compute_vision_recon_loss 异常(生产定位): %s",
                                               str(e)[:300])

                elif method_name == "_compute_consciousness_loss":
                    bridge_comp = self.registry.get("consciousness_bridge")
                    if bridge_comp and bridge_comp.enabled:
                        try:
                            module = bridge_comp.module
                            c_loss = None
                            _standard_attempted = False
                            # [P1043 B1] 标准接口优先：train_step(batch, global_step) 返回
                            # 可微 TrainStepResult，loss 进统一 total_loss 参与单次统一
                            # backward；旧式模块（无 train_step）回退 wave_delta_loss
                            # 标量口径作为 kill-switch 保留路径。
                            if hasattr(module, "train_step"):
                                _standard_attempted = True
                                _sensory = ctx.get("sensory")
                                _batch: Dict[str, Any] = {}
                                try:
                                    if _sensory is not None:
                                        _st = torch.from_numpy(
                                            np.asarray(_sensory, dtype=np.float32)
                                        ).to(self.device)
                                        if _st.dim() == 1:
                                            _st = _st.unsqueeze(0)
                                        _batch = {k: _st for k in
                                                  ("sensory", "brain_state", "waveform", "x", "input")}
                                except Exception:  # noqa: BLE001 — 感官转换失败按空 batch 降级
                                    _batch = {}
                                try:
                                    _result = module.train_step(
                                        batch=_batch,
                                        global_step=int(getattr(self, "_step", 0)))
                                    if isinstance(_result, TrainStepResult):
                                        c_loss = _result.total_loss()
                                    elif isinstance(_result, dict):
                                        _lv = _result.get("loss", _result.get("recon_loss"))
                                        if torch.is_tensor(_lv):
                                            c_loss = _lv
                                except Exception as _te:  # noqa: BLE001 — 标准步失败记 debug，不并入统一图
                                    _l.debug("TAG-UO-4 bridge train_step: %s", _te)
                                    c_loss = None
                            if c_loss is None and not _standard_attempted \
                                    and hasattr(module, "wave_delta_loss"):
                                c_loss = module.wave_delta_loss(coherence, entropy, purity)
                            # [P1043 B1] 无 grad_fn 的 detach 标量/零 loss 不并入统一图，
                            # 防假梯度（最小反例 2）；total_loss 缺失时不强行累加。
                            if (torch.is_tensor(c_loss) and c_loss.grad_fn is not None
                                    and ctx["total_loss"] is not None):
                                ctx["total_loss"] = ctx["total_loss"] + c_loss * 0.1
                                ctx["c_loss_val"] = float(c_loss.detach().item())
                            else:
                                _l.debug("TAG-UO-4: bridge loss 无计算图或缺失，不并入统一图")
                        except Exception as e:
                            _l.debug("TAG-UO-4: %s", e)

                elif method_name == "_compute_thalamus_loss":
                    # [P1043 批次八 B1 第二批] 丘脑标准接口 loss 并入统一 total_loss。
                    # 规则 Y：投影/门控/中继映射为景观可学组件；旧 train_sensory_step
                    # 孤岛步保留为 kill-switch（现场 Adam 拆除归 B2 另批）。grad_fn
                    # 守卫同桥批次六口径：无计算图的 detach 标量/零 loss 不并入主图，
                    # 防假梯度；total_loss 缺失时不强行累加。
                    thal_comp = self.registry.get("thalamus")
                    if thal_comp and thal_comp.enabled:
                        try:
                            module = thal_comp.module
                            t_loss = None
                            if hasattr(module, "train_step"):
                                _sensory = ctx.get("sensory")
                                _batch: Dict[str, Any] = {}
                                try:
                                    if _sensory is not None:
                                        _st = torch.from_numpy(
                                            np.asarray(_sensory, dtype=np.float32)
                                        ).to(self.device)
                                        if _st.dim() == 1:
                                            _st = _st.unsqueeze(0)
                                        _batch = {k: _st for k in
                                                  ("state", "brain_state", "waveform",
                                                   "audio_flat", "latent_state", "x", "input")}
                                except Exception:  # noqa: BLE001 — 感官转换失败按空 batch 降级
                                    _batch = {}
                                try:
                                    _result = module.train_step(
                                        batch=_batch,
                                        global_step=int(getattr(self, "_step", 0)))
                                    if isinstance(_result, TrainStepResult):
                                        t_loss = _result.total_loss()
                                    elif isinstance(_result, dict):
                                        _lv = _result.get("loss", _result.get("recon_loss"))
                                        if torch.is_tensor(_lv):
                                            t_loss = _lv
                                except Exception as _te:  # noqa: BLE001 — 标准步失败记 debug，不并入统一图
                                    _l.debug("TAG-UO-4 thalamus train_step: %s", _te)
                                    t_loss = None
                            if (torch.is_tensor(t_loss) and t_loss.grad_fn is not None
                                    and ctx["total_loss"] is not None):
                                ctx["total_loss"] = ctx["total_loss"] + t_loss * 0.1
                                ctx["thalamus_loss_val"] = float(t_loss.detach().item())
                            else:
                                _l.debug("TAG-UO-4: thalamus loss 无计算图或缺失，不并入统一图")
                        except Exception as e:
                            _l.debug("TAG-UO-4 thalamus: %s", e)

                elif method_name == "_compute_auxiliary_losses":
                    aux_losses = self._compute_auxiliary_losses()
                    aux_total = torch.tensor(0.0, device=self.device)
                    for comp_name, loss_val in aux_losses.items():
                        weighted = loss_val * self._cfg.auxiliary_loss.weight  # 配置驱动
                        aux_total = aux_total + weighted
                        ctx["aux_detail"][comp_name] = float(loss_val.item()) if hasattr(loss_val, 'item') else 0.0
                    ctx["total_loss"] = ctx["total_loss"] + aux_total
                    ctx["aux_total_val"] = float(aux_total.item()) if hasattr(aux_total, 'item') else 0.0

                elif method_name == "_compute_ewc_loss":
                    ewc_loss = self._compute_ewc_loss()
                    ctx["total_loss"] = ctx["total_loss"] + ewc_loss
                    ctx["ewc_loss_val"] = float(ewc_loss.item()) if hasattr(ewc_loss, 'item') else 0.0

                elif method_name == "_compute_controller_loss":
                    if self._controller:
                        try:
                            outputs = ctx.get("outputs", {})
                            lm_val = float(outputs.get("lm_loss", torch.tensor(0)).item() if hasattr(outputs.get("lm_loss", torch.tensor(0)), 'item') else 0)
                            batch_state = self._controller.on_batch(
                                lm_loss=lm_val,
                                batch_size=text_tokens.size(0) if text_tokens is not None else 0,
                                coherence=coherence, entropy=entropy, purity=purity,
                            )
                            if not batch_state.allow_optimizer_step:
                                ctx["skipped"] = True
                                ctx["reason"] = "controller_blocked"
                                ctx["should_return"] = True
                                self._step += 1
                                self.release_training_lock()
                                continue
                            if getattr(batch_state, 'brain_fluid_loss', 0) is not None:
                                ctx["total_loss"] = ctx["total_loss"] + torch.tensor(
                                    float(getattr(batch_state, 'brain_fluid_loss', 0)),
                                    device=self.device) * 0.1
                        except Exception as e:
                            logger.warning("train_step 操作失败: %s", e)

                elif method_name == "_check_quality_gate":
                    ctx["current_loss"] = float(ctx["total_loss"].item()) if hasattr(ctx["total_loss"], 'item') else 0.0
                    # [P875-6] 组合后防炸（第二道闸门）：在 quality_gate 前拦截 NaN/Inf/超大 total
                    # ——无论异常来自哪个 loss 分量（lm/consciousness/aux/ewc/controller），
                    # 只要组合值异常就跳过本步，不让极端梯度毁权重。
                    import math as _math2
                    if not _math2.isfinite(ctx["current_loss"]) or ctx["current_loss"] >= 1000.0:
                        _l.warning("total_loss 组合异常=%s (lm=%s c=%s aux=%s ewc=%s)——管道跳过（防权重污染，P875-6 组合闸门）",
                                   ctx["current_loss"],
                                   ctx.get("lm_loss_val", "?"),
                                   ctx.get("c_loss_val", "?"),
                                   ctx.get("aux_total_val", "?"),
                                   ctx.get("ewc_loss_val", "?"))
                        ctx["skipped"] = True
                        ctx["reason"] = "loss_anomaly_composed"
                        ctx["should_return"] = True
                        self._step += 1
                        self.release_training_lock()
                        continue
                    if self._check_quality_gate(ctx["current_loss"]):
                        ctx["skipped"] = True
                        ctx["reason"] = "quality_gate_blocked"
                        ctx["should_return"] = True
                        self._step += 1
                        self.release_training_lock()
                        continue

                elif method_name == "_should_skip_training":
                    if self._should_skip_training(ctx["current_loss"]):
                        ctx["skipped"] = True
                        ctx["reason"] = "adaptive_skip"
                        ctx["should_return"] = True
                        self._step += 1
                        self._update_training_metrics(ctx["current_loss"])
                        self.release_training_lock()
                        continue

                elif method_name == "_backward_and_step":
                    import math as _math
                    _tl = ctx.get("total_loss")
                    _tv = None
                    if _tl is not None:
                        try:
                            _tv = _tl.item() if hasattr(_tl, "item") else float(_tl)
                        except Exception:
                            _tv = float("nan")
                    # [P875-5] 防炸：NaN/Inf/超大/零 loss 跳过 backward（不污染权重，禁假——
                    # 异常步不冒充训练步、不让极端梯度毁掉已学权重）。阈值 1000 为模块级硬门槛。
                    if _tv is None or not _math.isfinite(_tv) or _tv <= 0.0 or _tv >= 1000.0:
                        _l.warning("管道步骤 _backward_and_step 跳过: loss 异常=%s（防权重污染）", _tv)
                        ctx["skipped"] = True
                        ctx["reason"] = "loss_anomaly"
                        ctx["should_return"] = True
                        self._step += 1
                        self.release_training_lock()
                        continue
                    ctx["total_loss"].backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for pg in self._optimizer.param_groups for p in pg['params'] if p.grad is not None],
                        self._cfg.general.grad_clip_max_norm)
                    self._optimizer.step()
                    if self._scheduler:
                        self._scheduler.step()
                    # [P1 可观测] 视觉组件逐项非零梯度（区别于整优化器 110/197 口径）：
                    # 遍历 vision_encoder 模块参数，统计有梯度槽位与 abs 非零梯度参数数。
                    try:
                        _vc = self.registry.get("vision_encoder")
                        if _vc is not None and isinstance(_vc.module, nn.Module):
                            _vp = [p for p in _vc.module.parameters() if p.requires_grad]
                            _v_slot = sum(1 for p in _vp if p.grad is not None)
                            _v_nz = sum(
                                1 for p in _vp
                                if p.grad is not None
                                and float(p.grad.detach().abs().sum()) > 0)
                            ctx["vision_grad_params"] = f"{_v_nz}/{len(_vp)}"
                            ctx["vision_grad_slot"] = f"{_v_slot}/{len(_vp)}"
                    except Exception as _vg_e:
                        logger.debug("[VISION-P1] 视觉梯度统计失败: %s", str(_vg_e)[:120])
                    self._step += 1

                elif method_name == "_checkpoint_and_rollback":
                    if self._step % self._auto_checkpoint_interval == 0:
                        self._save_in_memory_checkpoint()
                    first_step = getattr(self, '_first_checkpoint_at_step', 10)
                    if len(self._checkpoint_buffer) == 0 and self._step >= first_step:
                        self._save_in_memory_checkpoint()
                    self._check_auto_rollback(ctx["current_loss"])

                elif method_name == "_update_training_metrics":
                    self._update_training_metrics(ctx["current_loss"])

                elif method_name == "_adapt_learning_rate":
                    self._adapt_learning_rate(ctx["current_loss"])

                elif method_name == "_update_fast_adapt":
                    self._update_fast_adapt()
                    self._check_fast_adapt_trigger(ctx["current_loss"])
                    self._restore_normal_lr()

                elif method_name == "_detect_task_boundary":
                    self._detect_task_boundary(ctx["current_loss"])

                elif method_name == "_update_modality_weights":
                    self._update_modality_weights()

                elif method_name == "_collect_ewc_fisher":
                    if self._step % self._ewc_sample_interval == 0 and self._ewc_samples_collected == 0:
                        self._collect_ewc_fisher()

                elif method_name == "store_experience":
                    self.store_experience(sensory, text_tokens, ctx["current_loss"], coherence)

                elif method_name == "_compute_replay_loss":
                    replay_loss = self._compute_replay_loss()
                    ctx["replay_loss_val"] = float(replay_loss.item()) if hasattr(replay_loss, 'item') else 0.0

                elif method_name == "release_training_lock":
                    pass  # 在 finally 中统一释放

            except Exception as e:
                _l.warning("管道步骤 %s 异常(生产定位): %s", method_name, str(e)[:300])

        # ── 最终释放训练锁 ──
        self.release_training_lock()

        if ctx["skipped"]:
            return {"step": self._step, "skipped": True,
                    "reason": ctx["reason"], "total_loss": ctx.get("current_loss", 0.0),
                    "training_locked": ctx.get("was_locked", False)}

        # 更新最佳 loss
        if ctx["current_loss"] < self._best_loss:
            self._best_loss = ctx["current_loss"]

        result = {
            "step": self._step,
            "total_loss": ctx["current_loss"],
            "lm_loss": ctx.get("lm_loss_val", 0.0),
            "consciousness_loss": ctx.get("c_loss_val", 0.0),
            "aux_loss": ctx.get("aux_total_val", 0.0),
            "aux_count": len(ctx.get("aux_detail", {})),
            "aux_details": ctx.get("aux_detail", {}),
            "ewc_loss": ctx.get("ewc_loss_val", 0.0),
            "best_loss": self._best_loss,
            "gate_rejects": self._gate_consecutive_rejects,
            "checkpoints": len(self._checkpoint_buffer),
            "loss_trend": self._loss_trend,
            "training_efficiency": round(self._training_efficiency, 8),
            "adaptive_skip_count": self._skip_counter,
            "replay_buffer_size": len(self._replay_buffer),
            "ewc_params_tracked": len(self._ewc_fisher),
            "training_locked": ctx.get("was_locked", False),
            "fast_adapt_active": self._fast_adapt_active,
            "fast_adapt_step": self._fast_adapt_step_count,
            "task_count": self._task_count,
            "task_boundary_detected": self._task_boundary_detected,
            "multimodal_consistency": self._compute_cross_modal_consistency(),
            "pattern_distill_loss": ctx.get("distill_loss_val", 0.0),  # [P993] 蒸馏辅助 loss 观测
            "vision_loss": ctx.get("vision_loss_val", 0.0),
            "vision_grad_fn": ctx.get("vision_grad_fn"),
            "vision_grad_params": ctx.get("vision_grad_params"),
            "vision_grad_slot": ctx.get("vision_grad_slot"),
            "vision_skip_reason": ctx.get("vision_skip_reason"),
        }

        # ── 脑区组件训练阶段：调用所有注册的脑区组件 train_step ──
        brain_losses = self._train_brain_components(sensory)
        result["brain_component_losses"] = brain_losses
        result["brain_components_trained"] = sum(1 for v in brain_losses.values() if v >= 0)

        # 配置驱动的 loss_history 大小
        max_history = self._cfg.general.loss_history_max_size
        self._loss_history.append(result)
        if len(self._loss_history) > max_history:
            self._loss_history = self._loss_history[-max_history:]

        # [P866 P3] 步尾条件式回收（镜像 P879-15 B3，whole_brain_component_mixin.py:958-1001）：
        # 仅当可用物理内存 < memory_reclaim.in_step_low_free_gb（缺省 6.0GB）才 gc.collect()，
        # 常态不回收零成本；Windows ctypes GlobalMemoryStatusEx 直调（Job Object 下 psutil
        # 可触发进程静默退出），非 Win psutil 降级；探测失败保守跳过；异常全吞不崩溃。
        try:
            import gc as _gc_p866
            import sys as _sys_p866
            _free_gb_p866 = None
            if _sys_p866.platform == "win32":
                import ctypes as _ct_p866

                class _MEMSTAT_P866(_ct_p866.Structure):
                    _fields_ = [
                        ("dwLength", _ct_p866.c_ulong),
                        ("dwMemoryLoad", _ct_p866.c_ulong),
                        ("ullTotalPhys", _ct_p866.c_ulonglong),
                        ("ullAvailPhys", _ct_p866.c_ulonglong),
                        ("ullTotalPageFile", _ct_p866.c_ulonglong),
                        ("ullAvailPageFile", _ct_p866.c_ulonglong),
                        ("ullTotalVirtual", _ct_p866.c_ulonglong),
                        ("ullAvailVirtual", _ct_p866.c_ulonglong),
                        ("sullAvailExtendedVirtual", _ct_p866.c_ulonglong),
                    ]

                _ms_p866 = _MEMSTAT_P866()
                _ms_p866.dwLength = _ct_p866.sizeof(_ms_p866)
                if _ct_p866.windll.kernel32.GlobalMemoryStatusEx(
                        _ct_p866.byref(_ms_p866)):
                    _free_gb_p866 = _ms_p866.ullAvailPhys / (1024 ** 3)
            else:
                import psutil as _ps_p866
                _free_gb_p866 = _ps_p866.virtual_memory().available / (1024 ** 3)
            if _free_gb_p866 is not None:
                _mr_p866 = self._read_memory_reclaim() or {}
                _low_gb_p866 = float(_mr_p866.get("in_step_low_free_gb", 6.0))
                if _free_gb_p866 < _low_gb_p866:
                    _freed_p866 = _gc_p866.collect()
                    logger.info(
                        "[P866-P3] 步尾条件回收: free=%.2fGB<%.1fGB 阈值, "
                        "gc.collect 释放 %d 对象 (step=%d)",
                        _free_gb_p866, _low_gb_p866, _freed_p866, self._step)
        except Exception as e:
            logger.warning("train_step 操作失败: %s", e)

        # [P992] 规律涌现→入库 采集点（真实训练步汇聚点：train_step 尾，非跳过路径）。
        # 窗口聚合真实 loss/coherence 标量 → 候选 → 三查状态机 → sqlite 记忆持久层；
        # 全 try/except 自护：采集失败绝不阻断训练主循环（与 P866-P4/P3 同风格）。
        try:
            self._pattern_sedimentation_on_step(result, coherence, entropy, purity)
        except Exception as e:
            logger.warning("train_step 操作失败: %s", e)

        return result

    def register_brain_components(self):
        """批量注册脑区组件到 TrainerRegistry，使它们参与统一训练。

        每个组件以独立 param_group 注册，拥有各自的 lr 和 weight_decay。
        注册后，build_optimizer() 会自动收集它们的参数，
        _train_brain_components() 会在每个 train_step 中调用它们的 train_step。
        """
        brain_component_specs = [
            # (注册名, 模块路径, 类名, init_kwargs, lr, priority)
            ("thalamus",
             "common.L4_1_models.neural.brain_core", "Thalamus",
             {"input_dim": 64}, 1e-3, 60),
            ("basal_ganglia",
             "common.L4_1_models.neural.brain_core", "BasalGanglia",
             {"state_dim": 64, "num_actions": 8}, 1e-3, 61),
            ("hippocampus",
             "common.L4_1_models.neural.brain_core", "HippocampusConsolidator",
             {}, 1e-3, 62),
            ("dopamine_reward",
             "common.L4_1_models.neural.brain_core", "DopamineRewardSystem",
             {}, 1e-3, 63),
            ("cerebellum",
             "common.L4_1_models.neural.brain_core", "Cerebellum",
             {"state_dim": 64, "memory_depth": 4}, 1e-3, 64),
            ("amygdala",
             "common.L4_1_models.emotion.amygdala", "AmygdalaEmotionModule",
             {"emotion_dim": 128}, 1e-3, 65),
            ("snn_processor",
             "common.L4_1_models.snn.processor", "SNNProcessor",
             {}, 5e-4, 66),
            ("liquid_neuron_system",
             "common.L4_1_models.liquid.variants.neurons", "LiquidNeuronSystem",
             {"input_dim": 128, "hidden_dim": 64}, 1e-3, 67),
            ("multimodal_fusion",
             "common.L4_1_models.matrix.variants.multimodal", "MultimodalFusion",
             {"input_dims": {"vision": 64, "text": 32, "audio": 48}, "output_dim": 64}, 1e-3, 68),
            # [P1043 批次七/规则V] decision_loop 条目已摘除：原指向
            # common.L4_1_models.decision.execution.loop::DecisionExecutionLoop，
            # loop.py 于 768aa141 删除（596 行，无同目录后继文件）；全仓无同名可训类。
            # P145 记录的运行时替代 AdaptiveDecisionSystem
            # （common.L5_1_system.runtime.decision.system）__init__ 无参、非
            # nn.Module、无 train_step，不满足本 specs 训练组件接口，不可改指。
            # 规则V 证据与残留悬空配置（118 分片 / fixed_modules.yaml）登记见 P1043 §六。
            ("world_model",
             "common.L4_1_models.world_model.core.base_model", "WorldModelBase",
             {"state_dim": 64, "action_dim": 8}, 1e-3, 70),
            ("cerebellum_cmac",
             "common.L4_1_models.cerebellum.cmac", "CerebellumCMACController",
             {"input_dim": 32, "output_dim": 16, "n_cmac_weights": 100}, 1e-3, 71),
            ("local_knowledge",
             "common.L4_1_models.knowledge.local_store.local_knowledge_store", "LocalKnowledgeStore",
             {"embedding_dim": 64, "hidden_dim": 128}, 1e-3, 72),
            ("spiking_cnn",
             "common.L4_1_models.snn.architectures.spiking_cnn", "SpikingCNN",
             {"num_classes": 10}, 5e-4, 73),
        ]

        import importlib
        registered = 0
        for name, mod_path, cls_name, init_kwargs, lr, priority in brain_component_specs:
            if self.registry.get(name) is not None:
                continue  # 已注册，跳过
            try:
                module = importlib.import_module(mod_path)
                cls = getattr(module, cls_name)
                instance = cls(**init_kwargs)
                self.registry.register(
                    name=name, module=instance,
                    lr=lr, weight_decay=1e-5,
                    priority=priority,
                )
                registered += 1
            except Exception as e:
                _l.debug("注册脑区组件 %s 失败: %s", name, e)

        if registered > 0:
            _l.info("已注册 %d 个脑区组件到统一训练协调器", registered)
            # 重建优化器以包含新组件参数
            self.build_optimizer()

        return registered

    def _train_brain_components(self, sensory: np.ndarray) -> Dict[str, float]:
        """训练所有已注册的脑区组件。

        在主训练步骤末尾调用，每个组件独立执行 train_step。
        所有组件共享从意识状态构造的 sensory 输入。

        口径（P0-2 未收口项，勿误读为已接入统一训练）：本方法在主步
        `total_loss.backward()` 与优化器 step 之后才被调用；返回值中的组件 loss
        仅 `float(detach)` 写入摘要 / loss_history 元数据，**不并入主 total_loss、
        不参与统一 backward**。脑区组件 loss 并入统一加权融合与统一 backward
        属 §9.18 清单 S5，待训练环境收口。

        Returns:
            各组件的 loss 摘要（标量元数据，非融合训练目标）
        """
        results: Dict[str, float] = {}
        sensory_tensor = torch.from_numpy(
            np.asarray(sensory, dtype=np.float32)
        ).to(self.device)
        if sensory_tensor.dim() == 1:
            sensory_tensor = sensory_tensor.unsqueeze(0)

        for name, comp in self.registry.components:
            if comp.priority < 60:  # 只训练脑区组件 (priority >= 60)
                continue
            if not comp.enabled:
                continue
            module = comp.module
            if not isinstance(module, nn.Module):
                continue
            if not hasattr(module, 'train_step'):
                continue
            try:
                # [P184] 签名自适应：全仓 118 个组件用标准接口 train_step(batch, global_step)，
                # 仅 8 个用旧式 train_step(x, optimizer)。此前硬写 x=/optimizer= 导致
                # 标准接口组件 100% TypeError（brain=0/2 的真因，1900 步 × 2 候选全失败）。
                try:
                    _sig = inspect.signature(module.train_step)
                    _pset = set(_sig.parameters.keys())
                except (TypeError, ValueError):
                    _pset = set()

                if "batch" in _pset:
                    # 标准接口：给多键兜底，让组件按自身契约取键（缺失会在组件内 ValueError 可见）
                    _batch = {
                        "x": sensory_tensor,
                        "input": sensory_tensor,
                        "sensory": sensory_tensor,
                        "brain_state": sensory_tensor,
                        "waveform": sensory_tensor,
                        "visual_obs": sensory_tensor,
                        "image_flat": sensory_tensor,
                    }
                    result = module.train_step(
                        batch=_batch,
                        global_step=int(getattr(self, "_step", 0)),
                    )
                else:
                    comp_optimizer = optim.Adam(
                        [p for p in module.parameters() if p.requires_grad],
                        lr=comp.param_group_config.get("lr", 1e-3))
                    result = module.train_step(
                        x=sensory_tensor,
                        optimizer=comp_optimizer,
                    )
                # 返回值兼容：dict 与 TrainStepResult 两种契约
                if isinstance(result, dict):
                    loss_val = result.get("loss", result.get("recon_loss", 0.0))
                    results[name] = float(loss_val) if not isinstance(loss_val, dict) else 0.0
                elif result is not None and hasattr(result, "loss"):
                    _lv = result.loss
                    # 仅 detach 为标量写摘要元数据；张量计算图不回传主 total_loss（见方法 docstring 口径）
                    results[name] = float(_lv.detach().item()) if torch.is_tensor(_lv) else float(_lv)
                else:
                    results[name] = 0.0
            except Exception as e:
                # [P184] 失败可见化：从 debug 提到 warning，含组件名/类/异常类型/消息首行
                # 语义不变：仍返回 -1.0，不抛异常，不改变控制流
                _cls_name = type(module).__name__
                _exc_type = type(e).__name__
                _msg_first = str(e).split("\n")[0][:200]
                _l.warning(
                    "[P184] 脑区组件 %s (%s) train_step 失败: %s: %s -> 返回 -1.0",
                    name, _cls_name, _exc_type, _msg_first)
                results[name] = -1.0

        return results

    def save_checkpoint(self, path: str,
                        extra: Optional[Dict] = None) -> str:
        sd = self.registry.state_dict()
        checkpoint = {
            "epoch": self._epoch,
            "step": self._step,
            "best_loss": self._best_loss,
            "component_state_dicts": sd,
        }
        if self._optimizer:
            checkpoint["optimizer_state_dict"] = self._optimizer.state_dict()
        if self._scheduler and hasattr(self._scheduler, 'state_dict'):
            checkpoint["scheduler_state_dict"] = self._scheduler.state_dict()
        if _rng_persist_enabled():
            checkpoint["rng_state"] = _collect_rng_state()
        if extra:
            checkpoint.update(extra)

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(checkpoint, path)
        logger.info("Unified checkpoint saved: %s (%d components, %.1fKB)",
                     path, len(sd), os.path.getsize(path) / 1024)
        return path

    def load_checkpoint(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as e:
            logger.warning("Failed to read unified checkpoint %s: %s", path, e)
            return False
        return self._apply_checkpoint_dict(checkpoint, path)

    def _apply_checkpoint_dict(self, checkpoint: dict, src_label: str = "") -> bool:
        """[P906] 统一恢复逻辑（单文件/分片两路复用）。

        P866 优化器组数守卫 + P884 scheduler base_lrs 守卫为生产实锤修复，
        本方法是其唯一落点——分片加载路（load_checkpoint_sharded）重建 dict
        后必须交给本方法，禁止另写一份走样守卫。
        """
        # 组件权重（独立容错：局部失败不阻断其余段恢复）
        loaded = 0
        sd = {}
        try:
            sd = checkpoint.get("component_state_dicts", {})
            loaded = self.registry.load_state_dict(sd)
        except Exception as e:
            logger.warning("组件权重加载部分失败 %s: %s", src_label, e)

        try:
            self._epoch = checkpoint.get("epoch", 0)
            self._step = checkpoint.get("step", 0)
            self._best_loss = checkpoint.get("best_loss", float('inf'))
        except Exception as e:
            logger.warning("_apply_checkpoint_dict 操作失败: %s", e)

        # [P866] resume 兼容守卫：旧检查点 optimizer_state_dict 为 9-10 组，
        # 白名单修复后新优化器仅 2 组，Optimizer.load_state_dict 组数不匹配会抛
        # RuntimeError。此处先做组数预检 + 异常兜底：不匹配则跳过优化器状态、
        # 只加载模型权重（AdamW 态从零初始化），绝不抛出导致生产实例崩溃。
        if self._optimizer and "optimizer_state_dict" in checkpoint:
            saved_opt = checkpoint["optimizer_state_dict"]
            saved_groups = (saved_opt.get("param_groups", [])
                            if isinstance(saved_opt, dict) else [])
            if len(saved_groups) != len(self._optimizer.param_groups):
                logger.warning(
                    "优化器状态组数不匹配(ckpt=%d, current=%d)：跳过优化器状态恢复，"
                    "仅加载模型权重（AdamW 态从零初始化）",
                    len(saved_groups), len(self._optimizer.param_groups))
            else:
                try:
                    self._optimizer.load_state_dict(saved_opt)
                except Exception as e:
                    logger.warning("优化器状态加载失败，跳过该部分（仅保留模型权重）: %s", e)

        if self._scheduler and "scheduler_state_dict" in checkpoint:
            # [P884] resume 守卫补齐（与上方 1268-1285 优化器守卫对称）：P866 白名单
            # 把优化器组数从 9 压到 2 后，旧 ckpt 的 scheduler base_lrs 仍为旧组数，
            # 裸 load_state_dict 让陈旧 base_lrs 灌入新 scheduler → 余弦退火
            # CosineAnnealingWarmRestarts.step() 内 zip(param_groups, get_lr(),
            # strict=True) 两侧长度不等抛 "zip() argument 2 is longer than argument 1"
            # （生产实锤 2026-10-26 09:31-09:34 九连，orchestrator 管道 _backward_and_step
            # 每步复现；optimizer.step() 先成功故权重仍更新，但 LR 调度永久冻结）。
            # 守卫：组数不匹配则跳过 scheduler 状态恢复（保持新建态从当前组数重建，
            # 余弦退火从头调度），绝不让陈旧 base_lrs 冻结/炸毁 LR 调度。
            saved_sched = checkpoint["scheduler_state_dict"]
            saved_lrs = None
            if isinstance(saved_sched, dict):
                saved_lrs = saved_sched.get("base_lrs") or saved_sched.get("_last_lr")
            try:
                if saved_lrs is not None and len(saved_lrs) != len(self._optimizer.param_groups):
                    logger.warning(
                        "scheduler 状态组数不匹配(base_lrs=%d, current=%d)：跳过 scheduler "
                        "状态恢复（新 scheduler 从当前组数重建，LR 调度重新开始）",
                        len(saved_lrs), len(self._optimizer.param_groups))
                else:
                    self._scheduler.load_state_dict(saved_sched)
            except Exception as e:
                logger.warning("scheduler 状态加载失败，跳过: %s", e)

        # [P1038] RNG 束恢复（旧检查点无该键时跳过；位复现需要）。
        if "rng_state" in checkpoint:
            _restore_rng_state(checkpoint.get("rng_state"))

        logger.info("Unified checkpoint loaded: %s (%d/%d components)",
                     src_label, loaded, len(sd))
        return True

    def save_checkpoint_sharded(self, dir_path: str,
                                extra: Optional[Dict] = None,
                                shard_mb: int = 500) -> str:
        """[P906] 分片检查点保存：单文件 ≤shard_mb MB（可上传云端），逐片释放内存。

        与单文件 save_checkpoint 并列（后者保留向后兼容不动）。落盘结构
        （dir_path 形如 data/weights/orchestrator/step_{N}/）：

          manifest.json                      # format=sharded-v1 索引
          {comp}.pt | {comp}.part_{i:04d}.pt # 逐组件分片（分片语义同
                                              # mixin._save_component_shards：sorted keys
                                              # 字典序累计字节、整 tensor 不跨片）
          optimizer_state.pt                  # 优化器态；>shard_mb 时自动拆
                                              # optimizer_state_meta.pt + part_NNNN 序列
          scheduler_state.pt                  # 调度器态（小，单文件）

        内存纪律（P866/P906）：registry.state_dict() 即 nn.Module.state_dict()
        （返回活参数引用，不拷贝）。逐组件 sorted keys 累计字节，单片凑满才
        detach().cpu().clone()→torch.save→即 del 释放——保存窗口内存峰值 =
        单片 ≤shard_mb MB + 引用字典（KB 级）；禁止整组件/整库 clone 驻留。
        检查点为动态过程态，无世代链可复制（区别于 P883 世代提交），全部组件
        均按真实当前权重 clone 落盘。
        """
        import json as _json
        from datetime import datetime, timezone
        limit = shard_mb * 1024 * 1024
        os.makedirs(dir_path, exist_ok=True)

        # ── 逐组件分片（逐片 clone→save→释放，峰值=单片）──
        # [P906] 单张量超限处理：brain_fluid 实测 6 个 (250000,896) float32 矩阵
        # 单张量 896MB——"整 tensor 不跨片"会产生 896MB 文件违反 <500MB 红线。
        # 超 limit 的张量沿最大维 torch.chunk 切块（views 零拷贝），逐块 clone 落盘，
        # 加载侧 torch.cat 沿原维拼回（数值全等）。
        import math as _math
        raw = self.registry.state_dict() or {}
        components_manifest: Dict[str, dict] = {}
        for comp_name, comp_sd in raw.items():
            tensors = [(k, v) for k, v in (comp_sd or {}).items()
                       if hasattr(v, "numel") and hasattr(v, "detach")]
            if not tensors:
                continue
            tensors.sort(key=lambda x: x[0])
            groups, cur, cur_bytes = [], {}, 0
            chunk_map: Dict[str, dict] = {}
            split_idx = 0
            for k, v in tensors:
                b = v.numel() * v.element_size()
                if b > limit and v.ndim >= 1:
                    if cur:
                        groups.append(cur)
                        cur, cur_bytes = {}, 0
                    n = max(1, int(_math.ceil(b / limit)))
                    dim = max(range(v.ndim), key=lambda d: int(v.shape[d]))
                    views = v.detach().chunk(n, dim=dim)
                    flist = []
                    for i, ch in enumerate(views):
                        fn = f"{comp_name}.split_{split_idx:04d}.part_{i:04d}.pt"
                        torch.save(ch.clone(), os.path.join(dir_path, fn))
                        flist.append(fn)
                    chunk_map[k] = {"dim": int(dim), "files": flist}
                    split_idx += 1
                    continue
                if cur and cur_bytes + b > limit:
                    groups.append(cur)
                    cur, cur_bytes = {}, 0
                cur[k] = v
                cur_bytes += b
            if cur:
                groups.append(cur)
            files = []
            for i, g in enumerate(groups):
                cloned = {kk: vv.detach().cpu().clone() for kk, vv in g.items()}
                fn = (f"{comp_name}.pt" if len(groups) == 1 and not chunk_map
                      else f"{comp_name}.part_{i:04d}.pt")
                torch.save(cloned, os.path.join(dir_path, fn))
                files.append(fn)
                del cloned, g
            components_manifest[comp_name] = {"files": files, "chunks": chunk_map}

        # ── 优化器态：整体 ≤limit 单文件；超限时 param_groups 元数据单独存、
        # state 按 param_id 累计字节分片 ──
        opt_manifest = None
        if self._optimizer:
            opt_sd = self._optimizer.state_dict()
            pg = opt_sd.get("param_groups", [])
            state_entries = opt_sd.get("state", {}) or {}

            def _entry_bytes(e):
                return sum(v.numel() * v.element_size()
                           for v in e.values() if hasattr(v, "numel"))

            total_opt = sum(_entry_bytes(e) for e in state_entries.values())
            if total_opt <= limit:
                torch.save(opt_sd, os.path.join(dir_path, "optimizer_state.pt"))
                opt_manifest = {"kind": "single", "file": "optimizer_state.pt"}
            else:
                torch.save({"param_groups": pg},
                           os.path.join(dir_path, "optimizer_state_meta.pt"))
                ofiles = ["optimizer_state_meta.pt"]
                cur, cb, idx = {}, 0, 0
                for k in sorted(state_entries.keys(), key=str):
                    e = state_entries[k]
                    b = _entry_bytes(e)
                    if cur and cb + b > limit:
                        fn = f"optimizer_state.part_{idx:04d}.pt"
                        torch.save(cur, os.path.join(dir_path, fn))
                        ofiles.append(fn)
                        idx += 1
                        cur, cb = {}, 0
                    cur[k] = e
                    cb += b
                if cur:
                    fn = f"optimizer_state.part_{idx:04d}.pt"
                    torch.save(cur, os.path.join(dir_path, fn))
                    ofiles.append(fn)
                opt_manifest = {"kind": "sharded", "files": ofiles}

        # ── 调度器态（小，单文件）──
        sched_file = None
        if self._scheduler and hasattr(self._scheduler, "state_dict"):
            torch.save(self._scheduler.state_dict(),
                       os.path.join(dir_path, "scheduler_state.pt"))
            sched_file = "scheduler_state.pt"

        # ── [P1038] RNG 束（小，单文件；位复现需要）──
        rng_file = None
        if _rng_persist_enabled():
            torch.save(_collect_rng_state(),
                       os.path.join(dir_path, "rng_state.pt"))
            rng_file = "rng_state.pt"

        manifest = {
            "format": "sharded-v1",
            "epoch": self._epoch,
            "step": self._step,
            "best_loss": self._best_loss,
            "extra": dict(extra or {}),
            "components": components_manifest,
            "optimizer": opt_manifest,
            "scheduler": sched_file,
            "rng": rng_file,
            "shard_mb": shard_mb,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(dir_path, "manifest.json"), "w", encoding="utf-8") as f:
            _json.dump(manifest, f, ensure_ascii=False, indent=2)

        total_b = 0
        for cinfo in components_manifest.values():
            for fn in cinfo.get("files", []):
                try:
                    total_b += os.path.getsize(os.path.join(dir_path, fn))
                except OSError as e:
                    logger.debug("save_checkpoint_sharded 操作失败: %s", e)
            for cinfo_chunk in cinfo.get("chunks", {}).values():
                for fn in cinfo_chunk.get("files", []):
                    try:
                        total_b += os.path.getsize(os.path.join(dir_path, fn))
                    except OSError as e:
                        logger.debug("save_checkpoint_sharded 操作失败: %s", e)
        _n_shards = sum(len(c.get("files", [])) for c in components_manifest.values()) \
            + sum(len(cinfo["chunks"][k]["files"])
                  for cinfo in components_manifest.values()
                  for k in cinfo.get("chunks", {}))
        logger.info("Unified sharded checkpoint saved: %s (%d components, %d shards, %.1fMB)",
                    dir_path, len(components_manifest), _n_shards, total_b / 1e6)
        return dir_path

    def load_checkpoint_sharded(self, dir_path: str) -> bool:
        """[P906] 分片检查点加载：读 manifest.json 重建 checkpoint dict
        （形状与单文件 torch.load 产物一致）→ 交 _apply_checkpoint_dict
        （P866/P884 守卫单点复用）。逐片 map_location=self.device 加载。"""
        import json as _json
        mpath = os.path.join(dir_path, "manifest.json")
        if not os.path.isfile(mpath):
            return False
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                manifest = _json.load(f)
        except Exception as e:
            logger.warning("分片 manifest 读取失败 %s: %s", mpath, e)
            return False
        if manifest.get("format") != "sharded-v1":
            logger.warning("分片格式不符(expected sharded-v1): %s", manifest.get("format"))
            return False
        try:
            checkpoint = {
                "epoch": manifest.get("epoch", 0),
                "step": manifest.get("step", 0),
                "best_loss": manifest.get("best_loss", float("inf")),
            }
            checkpoint.update(manifest.get("extra") or {})

            sd = {}
            for comp_name, cinfo in (manifest.get("components") or {}).items():
                if isinstance(cinfo, list):  # 容忍早期 list 形态（未投产，兜底）
                    cinfo = {"files": cinfo, "chunks": {}}
                comp_sd = {}
                for fn in cinfo.get("files") or []:
                    shard = torch.load(os.path.join(dir_path, fn),
                                       map_location=self.device, weights_only=False)
                    comp_sd.update(shard)
                for k, cinfo_chunk in (cinfo.get("chunks") or {}).items():
                    _dim = int(cinfo_chunk.get("dim", 0))
                    parts = [torch.load(os.path.join(dir_path, fn),
                                        map_location=self.device, weights_only=False)
                             for fn in cinfo_chunk.get("files", [])]
                    comp_sd[k] = torch.cat(parts, dim=_dim)
                sd[comp_name] = comp_sd
            checkpoint["component_state_dicts"] = sd

            om = manifest.get("optimizer")
            if om:
                if om.get("kind") == "single":
                    checkpoint["optimizer_state_dict"] = torch.load(
                        os.path.join(dir_path, om["file"]),
                        map_location=self.device, weights_only=False)
                elif om.get("kind") == "sharded":
                    ofiles = om.get("files") or []
                    if ofiles:
                        meta = torch.load(os.path.join(dir_path, ofiles[0]),
                                          map_location=self.device, weights_only=False)
                        state = {}
                        for fn in ofiles[1:]:
                            part = torch.load(os.path.join(dir_path, fn),
                                              map_location=self.device, weights_only=False)
                            state.update(part)
                        checkpoint["optimizer_state_dict"] = {
                            "param_groups": meta.get("param_groups", []),
                            "state": state,
                        }

            sf = manifest.get("scheduler")
            if sf:
                checkpoint["scheduler_state_dict"] = torch.load(
                    os.path.join(dir_path, sf),
                    map_location=self.device, weights_only=False)

            rf = manifest.get("rng")
            if rf:
                checkpoint["rng_state"] = torch.load(
                    os.path.join(dir_path, rf),
                    map_location=self.device, weights_only=False)
        except Exception as e:
            logger.warning("分片检查点重建失败 %s: %s", dir_path, e)
            return False
        return self._apply_checkpoint_dict(checkpoint, dir_path)

    def get_statistics(self) -> Dict:
        return {
            "epoch": self._epoch,
            "step": self._step,
            "best_loss": self._best_loss,
            "registered_components": len(self.registry._components),
            "trainable_components": len(self.registry.components),
            "loss_50avg": float(np.mean([h['total_loss'] for h in self._loss_history[-50:]])
                                if self._loss_history else 0),
            "optimizer_params": sum(sum(p.numel() for p in pg['params'])
                                    for pg in self._optimizer.param_groups) if self._optimizer else 0,
        }


def create_unified_orchestrator(device: str = "cpu",
                                config_path: Optional[str] = None,
                                existing_instances: Optional[Dict[str, Any]] = None
                                ) -> UnifiedTrainingOrchestrator:
    if config_path is not None and os.path.exists(config_path):
        config = OrchestratorConfig.from_file(config_path)
        orch = UnifiedTrainingOrchestrator(device=_resolve_device(config.device))
        orch.load_registry_from_config(config, existing_instances)
        orch.build_optimizer(
            lr=config.base_lr, weight_decay=config.base_weight_decay,
            betas=config.betas, scheduler_kind=config.scheduler_kind,
            scheduler_T_0=config.scheduler_T_0,
            scheduler_eta_min_factor=config.scheduler_eta_min_factor)
        logger.info("Orchestrator built from config: %s (lr=%.5f, %d components)",
                     config_path, config.base_lr, len(config.components))
        return orch

    orch = UnifiedTrainingOrchestrator(device=device)
    orch.register("model", None, lr=1e-3, weight_decay=1e-5, priority=10)
    orch.register("vision_encoder", None, lr=5e-4, priority=20)
    orch.register("vision_proj", None, lr=5e-4, priority=21)
    orch.register("vision_noise_head", None, lr=5e-4, priority=22)
    orch.register("audio_encoder", None, lr=5e-4, priority=25)
    orch.register("audio_decoder", None, lr=5e-4, priority=26)
    orch.register("touch_encoder", None, lr=5e-4, priority=28)
    orch.register("projection", None, lr=5e-4, priority=30)
    orch.register("align_fc", None, lr=5e-4, priority=31)
    orch.register("fusion_weight", None, lr=1e-2, priority=32)
    orch.register("consciousness_bridge", None, lr=1e-3, priority=40)
    orch.register("cog_matrix", None, lr=1e-3, priority=45)
    return orch
