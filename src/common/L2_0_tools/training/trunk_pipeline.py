"""
TiandaoTrunkPipeline — 单主干训练管道 v1.0 (re-export 壳)

= 子模块 =
  trunk_types.py              — BranchRole, BranchModule, TrunkStepResult, TrunkEpochResult
  trunk_forward_mixin.py      — ForwardMixin (前向传播)
  trunk_gradient_mixin.py     — GradientMixin (优化器 + 训练步)
  trunk_exporter_mixin.py     — ExporterMixin (权重导出 + 参数 + 记忆)
  trunk_data_loader.py        — TrunkDataLoader (数据集加载)
  trunk_live_engine.py        — 内置模型 + TrunkLiveEngine + boot_trunk_engine()
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L1_0_definitions.strict_init import handle_init_error

import logging
from common.L1_0_definitions.brand import get_logger
import os
from common.L1_0_definitions.brand import get_env_var
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

from common.L1_0_definitions.types.trunk_types import (
    BranchRole, BranchModule, TrunkStepResult, TrunkEpochResult, ROLE_MAP,
)
from common.L3_0_base.mixins.trunk.forward.mixin import ForwardMixin
from common.L3_0_base.mixins.trunk.gradient.mixin import GradientMixin
from common.L3_0_base.mixins.trunk.exporter.mixin import ExporterMixin
from common.L2_0_tools.training.trunk.data_loader import TrunkDataLoader
from common.L2_0_tools.training.trunk_utils import (
    resolve_device, dynamic_import, FALLBACK_CLASSES,
    SimpleTrunk_Internal, TextBranch_Internal,
)

_log = get_logger("trunk")
_VERBOSE = int(get_env_var("VERBOSE", "0"))


class TiandaoTrunkPipeline(ForwardMixin, GradientMixin, ExporterMixin):
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._trunk: Any = None
        self._branches: Dict[str, BranchModule] = {}
        self._merge_fc: Optional[nn.Module] = None
        self._optimizer = None
        self._scheduler = None
        self._step = 0
        self._epoch = 0
        self._history: List[Dict] = []
        self._best_loss = float("inf")
        self._lr = 1e-3
        self._wd = 1e-5
        self._grad_clip = 1.0
        self._merge_dim = 256
        self._cognition_modules: Dict[str, Any] = {}
        self._serializer = None

    def attach_branch(self, module_id: str, module: Any,
                      role: BranchRole, trainable: bool = True,
                      lr_scale: float = 1.0, loss_weight: float = 1.0,
                      forward_fn: Any = None) -> BranchModule:
        bm = BranchModule(module_id=module_id, module=module, role=role,
                          trainable=trainable, lr_scale=lr_scale,
                          loss_weight=loss_weight,
                          forward_fn=forward_fn or ForwardMixin._default_forward_fn)
        self._branches[module_id] = bm
        _log.info("附加分支: %s (role=%s trainable=%s lr=%.2f)",
                  module_id, role.name, trainable, lr_scale)
        return bm

    def detach_branch(self, module_id: str):
        self._branches.pop(module_id, None)

    def set_trunk(self, trunk_model: Any):
        self._trunk = trunk_model

    def configure(self, lr: float = 1e-3, weight_decay: float = 1e-5,
                  grad_clip: float = 1.0, merge_dim: int = 256):
        self._lr = lr
        self._wd = weight_decay
        self._grad_clip = grad_clip
        self._merge_dim = merge_dim

    def fit(self, data_loader: Any = None, epochs: int = 3,
            sensory_dim: int = 256, batch_size: int = 8
            ) -> List[TrunkEpochResult]:
        # v2.1: 训练入口 — 确保所有分支可训练
        # [P404] 打印 device，定位 generator 设备不匹配问题
        _log.info("[P404] fit() called, device=%s", self.device)
        trainable_count = 0
        for bid, bm in self._branches.items():
            if bm.enabled and hasattr(bm.module, 'parameters'):
                bm.trainable = True
                for p in bm.module.parameters():
                    p.requires_grad = True
                trainable_count += sum(1 for _ in bm.module.parameters())
        if self._trunk is not None and hasattr(self._trunk, 'parameters'):
            for p in self._trunk.parameters():
                p.requires_grad = True
            trainable_count += sum(1 for _ in self._trunk.parameters())
        if trainable_count == 0 and self._trunk is None:
            _log.warning("无分支模型，使用假数据训练")
        elif trainable_count > 0:
            _log.info("训练模式: %d 可训练参数", trainable_count)
        
        if self._optimizer is None:
            self.build_optimizer()
        results = []
        for epoch in range(epochs):
            t0 = time.perf_counter()
            self._epoch = epoch
            epoch_losses = []
            epoch_branch_losses: Dict[str, List[float]] = defaultdict(list)

            if data_loader is not None:
                for batch in data_loader:
                    if isinstance(batch, (list, tuple)):
                        sensory, targets = batch[0], batch[1]
                    else:
                        sensory, targets = batch, batch
                    if not torch.is_tensor(sensory):
                        # [P403] 先在cpu上创建tensor，然后再移到device上
                        # 不能直接用 torch.tensor(..., device=xpu)，会报错！
                        sensory = torch.tensor(sensory, dtype=torch.float32)
                        sensory = sensory.to(self.device)
                    else:
                        sensory = sensory.to(self.device)
                    if not torch.is_tensor(targets):
                        # [P403] 先在cpu上创建tensor，然后再移到device上
                        targets = torch.tensor(targets, dtype=torch.float32)
                        targets = targets.to(self.device)
                    else:
                        targets = targets.float().to(self.device)
                    r = self.train_step(sensory, targets)
                    epoch_losses.append(r.total_loss)
                    for k, v in r.branch_losses.items():
                        epoch_branch_losses[k].append(v)
            else:
                for _ in range(50):
                    fake_sensory = torch.randn(batch_size, sensory_dim,
                                               device=self.device)
                    fake_targets = torch.randn(batch_size, self._merge_dim,
                                               device=self.device)
                    r = self.train_step(fake_sensory, fake_targets)
                    epoch_losses.append(r.total_loss)
                    for k, v in r.branch_losses.items():
                        epoch_branch_losses[k].append(v)

            avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            n_samples = len(epoch_losses) * batch_size
            avg_branch = {k: float(np.mean(v))
                          for k, v in epoch_branch_losses.items()}

            er = TrunkEpochResult(
                epoch=epoch, avg_loss=avg_loss,
                best_loss=self._best_loss,
                branch_losses=avg_branch,
                samples_processed=n_samples,
                ms=(time.perf_counter() - t0) * 1000,
            )
            results.append(er)

            print(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.6f} "
                  f"best={self._best_loss:.6f} | samples={n_samples} "
                  f"| {er.ms:.0f}ms")

        return results

    def save_checkpoint(self, path: str = path_canon.canonicalize("data/checkpoints/trunk_latest.pt")) -> bool:
        serializer = self._ensure_serializer()
        if serializer:
            return serializer.export_checkpoint(path)

        if not _HAS_TORCH:
            return False
        state = {"step": self._step, "epoch": self._epoch,
                 "best_loss": self._best_loss,
                 "branches": {bid: bm.module.state_dict()
                              for bid, bm in self._branches.items()
                              if isinstance(bm.module, nn.Module)},
                 "trunk": self._trunk.state_dict() if isinstance(
                     self._trunk, nn.Module) else None,
                 "merge_fc": self._merge_fc.state_dict() if self._merge_fc else None,
                 "optimizer": self._optimizer.state_dict() if self._optimizer else None,
                 "params": {"lr": self._lr, "wd": self._wd,
                            "merge_dim": self._merge_dim}}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state, path)
        _log.info("Checkpoint: %s (step=%d loss=%.6f size=%.1f KB)",
                  path, self._step, self._best_loss,
                  os.path.getsize(path) / 1024)
        return True

    def load_checkpoint(self, path: str,
                        strict: bool = False) -> Dict[str, Any]:
        if not _HAS_TORCH or not os.path.exists(path):
            return {"loaded": False}
        state = torch.load(path, map_location="cpu", weights_only=False)
        loaded = []
        for bid, sd in state.get("branches", {}).items():
            bm = self._branches.get(bid)
            if bm and isinstance(bm.module, nn.Module):
                bm.module.load_state_dict(sd, strict=strict)
                loaded.append(bid)
        if state.get("trunk") and isinstance(self._trunk, nn.Module):
            self._trunk.load_state_dict(state["trunk"], strict=strict)
            loaded.append("trunk")
        if state.get("merge_fc") and self._merge_fc:
            self._merge_fc.load_state_dict(state["merge_fc"])
        self._step = state.get("step", 0)
        self._epoch = state.get("epoch", 0)
        self._best_loss = state.get("best_loss", float("inf"))
        _log.info("加载 checkpoint: %s (%d 分支)", path, len(loaded))
        return {"loaded": len(loaded), "branches": loaded}


def create_trunk_pipeline(device: str = "cpu") -> TiandaoTrunkPipeline:
    return TiandaoTrunkPipeline(device=device)


def load_trunk_from_config(config_path: str = None,
                           device: str = "cpu") -> TiandaoTrunkPipeline:
    import yaml

    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "..", "..",
                                   "..", "configs", "trunk_pipeline.yaml")
        # P327: 优先走配置路由（配置文件已迁移到 training/ 子目录）；
        # 路由不可用 / 未注册 → 降级为上面的旧路径（L8 自护，不崩）
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("trunk_pipeline", required=False)
            if _routed:
                config_path = _routed
        except Exception as e:  # noqa: BLE001
            handle_init_error("trunk_pipeline", e, logger=_log)
            _log.warning("load_trunk_from_config 操作失败: %s", e)

    config_path = os.path.abspath(config_path)
    if not os.path.exists(config_path):
        _log.warning("配置文件不存在: %s, 返回空管道", config_path)
        return TiandaoTrunkPipeline(device=device)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    training_cfg = cfg.get("training", {})
    device = resolve_device(training_cfg.get("device", device))
    pipe = TiandaoTrunkPipeline(device=device)

    pipe.configure(
        lr=training_cfg.get("lr", 0.001),
        weight_decay=training_cfg.get("weight_decay", 1e-5),
        grad_clip=training_cfg.get("grad_clip", 1.0),
        merge_dim=training_cfg.get("merge_dim", 256),
    )

    branches_cfg = cfg.get("branches", {})
    for bname, bcfg in branches_cfg.items():
        if not bcfg.get("enabled", True):
            _log.info("跳过禁用分支: %s", bname)
            continue

        cls = dynamic_import(bcfg.get("python_path", ""),
                              bcfg.get("class_name", ""))
        if cls is None:
            _log.warning("无法导入分支 %s (class=%s.%s), 跳过",
                         bname, bcfg.get("python_path"), bcfg.get("class_name"))
            continue

        args = bcfg.get("args", {}) or {}
        if isinstance(args, list):
            try:
                instance = cls(*args)
            except Exception as e:  # noqa: BLE001
                handle_init_error("trunk_pipeline", e, logger=_log)
                try:
                    instance = cls()
                except Exception as e2:  # noqa: BLE001
                    handle_init_error("trunk_pipeline", e2, logger=_log)
                    _log.warning("实例化分支失败: %s", bname)
                    continue
        elif isinstance(args, dict):
            try:
                instance = cls(**args)
            except Exception as e:  # noqa: BLE001
                handle_init_error("trunk_pipeline", e, logger=_log)
                try:
                    instance = cls()
                except Exception as e2:  # noqa: BLE001
                    handle_init_error("trunk_pipeline", e2, logger=_log)
                    _log.warning("实例化分支失败: %s", bname)
                    continue
        else:
            instance = cls()

        role = ROLE_MAP.get(bcfg.get("role", ""), BranchRole.TEXT)
        pipe.attach_branch(
            bcfg.get("module_id", bname), instance, role,
            trainable=bcfg.get("trainable", True),
            lr_scale=bcfg.get("lr_scale", 1.0),
            loss_weight=bcfg.get("loss_weight", 1.0),
        )

    trunk_cfg = cfg.get("trunk", {})
    trunk_cls = dynamic_import(trunk_cfg.get("python_path", ""),
                                trunk_cfg.get("class_name", ""))
    if trunk_cls is None:
        fallback_name = trunk_cfg.get("fallback", "SimpleTrunk_Internal")
        trunk_cls = FALLBACK_CLASSES.get(fallback_name)
    if trunk_cls is not None:
        args = trunk_cfg.get("args", {}) or {}
        try:
            trunk_instance = trunk_cls(**args) if isinstance(args, dict) else trunk_cls()
        except Exception as e:  # noqa: BLE001
            handle_init_error("trunk_pipeline", e, logger=_log)
            trunk_instance = trunk_cls()
        pipe.set_trunk(trunk_instance)

    cognition_cfg = cfg.get("cognition", {})
    pipe._cognition_modules = {}
    for cname, ccfg in cognition_cfg.items():
        if not ccfg.get("enabled", True):
            continue
        cls = dynamic_import(ccfg.get("python_path", ""),
                              ccfg.get("class_name", ""))
        if cls is None:
            continue
        args = ccfg.get("args", {}) or {}
        if isinstance(args, dict):
            try:
                instance = cls(**args)
            except Exception as e:  # noqa: BLE001
                handle_init_error("trunk_pipeline", e, logger=_log)
                try:
                    instance = cls()
                except Exception as e2:  # noqa: BLE001
                    handle_init_error("trunk_pipeline", e2, logger=_log)
                    continue
        else:
            instance = cls()
        pipe._cognition_modules[cname] = {
            "instance": instance,
            "trainable": ccfg.get("trainable", False),
            "lr_scale": ccfg.get("lr_scale", 0.0),
        }

    pipe.build_optimizer()
    _log.info("配置加载完成: %d 分支, 主干=%s, 认知=%d, 设备=%s",
              len(pipe._branches),
              trunk_cfg.get("class_name", "SimpleTrunk"),
              len(pipe._cognition_modules), device)

    return pipe


__all__ = [
    "TiandaoTrunkPipeline",
    "BranchRole",
    "BranchModule",
    "TrunkStepResult",
    "TrunkEpochResult",
    "TrunkDataLoader",
    "TextBranch_Internal",
    "SimpleTrunk_Internal",
    "create_trunk_pipeline",
    "load_trunk_from_config",
    "resolve_device",
    "dynamic_import",
    "FALLBACK_CLASSES",
]

# TrunkLiveEngine 和 boot_trunk_engine 应从 trunk_live_engine 直接导入
# 不在此导出，彻底消除循环依赖

