# -*- coding: utf-8 -*-
"""
EndToEndTrainingPipeline — 端到端统一训练管道 v2.0

核心概念：
  所有子模块都是主模型的一部分，必须统一训练。
  梯度必须从头到尾贯穿整个管道：前端 → 中端 → 后端 → 全部模块。

架构：
  输入 → [前端感知层] → 融合投影 → [中端认知层] → 融合投影 → [后端执行层] → 损失
  ←─────────────────── 统一梯度回传 (total_loss.backward()) ───────────────────←

使用：
  pipeline = EndToEndTrainingPipeline()
  pipeline.register_front_end("vision_encoder", vision_enc)
  pipeline.register_middle_ware("cognitive_matrix", cognitive_mat)
  pipeline.register_back_end("transformer", transformer)
  pipeline.build_optimizer(lr=1e-3)
  result = pipeline.step(sensory_data, targets)
"""

from __future__ import annotations

# 提升归位记录（2026-07-07，P4-4e）：
#   原位置: common.L2_0_tools.training.end.to.end.training.pipeline
#   新位置: common.L4_0_engines.infra.training.end_to_end.pipeline  (本文件)
#   原因:   BaseModule 子类是行为类（端到端训练管道，有完整生命周期），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule

import importlib
import logging
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple, Union

from ._types import PipelineStage, PipelineModule, E2EResult

import numpy as np
_logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("pipeline 执行失败: %s", e)
    _HAS_TORCH = False
    torch = None
    nn = None
    optim = None
    F = None

logger = logging.getLogger("EndToEndTrainingPipeline")

_DEFAULT_FUSION_DIM = 256
_LOSS_WEIGHT_AUX = 0.1


class EndToEndTrainingPipeline(BaseModule):
    """
    端到端统一训练管道

    核心理念：所有子模块都是主模型的一部分，必须统一训练。

    梯度流向：输入 → 前端 → 中端 → 后端 → 损失 → 反向传播 → 所有模块
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device) if _HAS_TORCH else None

        self.front_end: Dict[str, PipelineModule] = {}
        self.middle_ware: Dict[str, PipelineModule] = {}
        self.back_end: Dict[str, PipelineModule] = {}

        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler = None

        self._step = 0
        self._loss_history: List[Dict] = []
        self._best_loss = float('inf')
        self._base_lr = 1e-3
        self._base_weight_decay = 1e-5

        self._front_proj: Optional[nn.Module] = None
        self._middle_proj: Optional[nn.Module] = None

    # ═══════════════════════════════════════════════════════════════════
    #  模块注册
    # ═══════════════════════════════════════════════════════════════════

    def register_front_end(self, module_id: str, module: Any,
                           trainable: bool = True, lr_scale: float = 1.0,
                           **kwargs) -> PipelineModule:
        return self._register(module_id, module, PipelineStage.FRONT_END,
                              trainable, lr_scale, **kwargs)

    def register_middle_ware(self, module_id: str, module: Any,
                             trainable: bool = True, lr_scale: float = 1.0,
                             **kwargs) -> PipelineModule:
        return self._register(module_id, module, PipelineStage.MIDDLE_WARE,
                              trainable, lr_scale, **kwargs)

    def register_back_end(self, module_id: str, module: Any,
                          trainable: bool = True, lr_scale: float = 1.0,
                          **kwargs) -> PipelineModule:
        if kwargs.pop("is_main_model", False) or self.main_model_id is None:
            self.main_model_id = module_id
        return self._register(module_id, module, PipelineStage.BACK_END,
                              trainable, lr_scale)

    def _register(self, module_id: str, module: Any, stage: PipelineStage,
                  trainable: bool, lr_scale: float) -> PipelineModule:
        pm = PipelineModule(module_id=module_id, module=module, stage=stage,
                            trainable=trainable, lr_scale=lr_scale)
        target = (
            self.front_end if stage == PipelineStage.FRONT_END
            else self.middle_ware if stage == PipelineStage.MIDDLE_WARE
            else self.back_end
        )
        target[module_id] = pm
        logger.debug("[注册] %s: stage=%s lr_scale=%.2f",
                     module_id, stage.value, lr_scale)
        return pm

    def get_all_modules(self) -> Dict[str, PipelineModule]:
        result = {}
        result.update(self.front_end)
        result.update(self.middle_ware)
        result.update(self.back_end)
        return result

    def get_module(self, module_id: str) -> Optional[PipelineModule]:
        return self.get_all_modules().get(module_id)

    # ═══════════════════════════════════════════════════════════════════
    #  优化器
    # ═══════════════════════════════════════════════════════════════════

    def build_optimizer(self, lr: float = 1e-3, weight_decay: float = 1e-5,
                        betas: Tuple = (0.9, 0.999)) -> bool:
        if not _HAS_TORCH:
            return False

        self._base_lr = lr
        self._base_weight_decay = weight_decay
        param_groups = []
        total_params = 0

        for module_id, pm in self.get_all_modules().items():
            if not pm.trainable or not pm.enabled:
                continue
            if not isinstance(pm.module, nn.Module):
                continue
            params = [p for p in pm.module.parameters() if p.requires_grad]
            if not params:
                continue
            param_groups.append({
                "params": params,
                "lr": lr * pm.lr_scale,
                "weight_decay": weight_decay,
                "name": module_id,
                "stage": pm.stage.value,
            })
            total_params += sum(p.numel() for p in params)

        for proj, name, scale in [
            (self._front_proj, "_front_proj", 0.5),
            (self._middle_proj, "_middle_proj", 0.3),
        ]:
            if proj is not None:
                proj_params = [p for p in proj.parameters() if p.requires_grad]
                if proj_params:
                    param_groups.append({
                        "params": proj_params, "lr": lr * scale,
                        "weight_decay": weight_decay, "name": name,
                        "stage": "proj",
                    })
                    total_params += sum(p.numel() for p in proj_params)

        if not param_groups:
            logger.warning("[优化器] 没有可训练参数")
            return False

        self.optimizer = optim.AdamW(param_groups, lr=lr, betas=betas)
        logger.info("[优化器] %d组 %d参数 lr=%.6f",
                    len(param_groups), total_params, lr)
        return True

    def _ensure_proj_in_optimizer(self):
        if self.optimizer is None:
            return
        existing_ids = {
            id(p) for pg in self.optimizer.param_groups for p in pg["params"]
        }
        for proj, name, scale in [
            (self._front_proj, "_front_proj", 0.5),
            (self._middle_proj, "_middle_proj", 0.3),
        ]:
            if proj is None:
                continue
            new_params = [
                p for p in proj.parameters()
                if p.requires_grad and id(p) not in existing_ids
            ]
            if new_params:
                self.optimizer.add_param_group({
                    "params": new_params, "lr": self._base_lr * scale,
                    "weight_decay": self._base_weight_decay,
                    "name": name, "stage": "proj",
                })

    # ═══════════════════════════════════════════════════════════════════
    #  端到端前向传播
    # ═══════════════════════════════════════════════════════════════════

    def forward(self, sensory_input: torch.Tensor,
                targets: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        outputs = {}

        front_outputs = self._run_stage(self.front_end, sensory_input,
                                        "front", outputs)
        fused_front = self._fuse_outputs(front_outputs, self._get_front_proj)

        middle_outputs = self._run_stage(self.middle_ware, fused_front,
                                         "middle", outputs)
        fused_middle = self._fuse_outputs(middle_outputs, self._get_middle_proj,
                                          extra=[fused_front])

        main_out = None
        main_loss = torch.tensor(0.0, device=self.device)

        if self.main_model_id and self.main_model_id in self.back_end:
            pm = self.back_end[self.main_model_id]
            if pm.enabled:
                try:
                    main_out = pm.module(fused_middle)
                    outputs["main_output"] = main_out
                    if targets is not None and isinstance(main_out, torch.Tensor):
                        main_loss = F.mse_loss(main_out, targets)
                except Exception as e:
                    logger.error("[前向] 主模型 %s 失败: %s",
                                 self.main_model_id, e)

        for module_id, pm in self.back_end.items():
            if module_id == self.main_model_id or not pm.enabled:
                continue
            try:
                input_data = main_out if main_out is not None else fused_middle
                outputs[f"back_{module_id}"] = pm.module(input_data)
            except Exception as e:
                logger.debug("[前向] %s 失败: %s", module_id, e)

        stage_losses = self._compute_stage_losses(outputs, targets,
                                                  fused_front, fused_middle)
        return main_loss, {
            "outputs": outputs, "stage_losses": stage_losses,
            "fused_front": fused_front, "fused_middle": fused_middle,
        }

    def _run_stage(self, stage_modules: Dict[str, PipelineModule],
                   input_data: torch.Tensor, prefix: str,
                   outputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        stage_outputs = {}
        for module_id, pm in stage_modules.items():
            if not pm.enabled:
                continue
            try:
                out = pm.module(input_data)
                stage_outputs[module_id] = out
                outputs[f"{prefix}_{module_id}"] = out
            except Exception as e:
                logger.debug("[前向] %s 失败: %s", module_id, e)
        return stage_outputs

    def _fuse_outputs(self, stage_outputs: Dict[str, torch.Tensor],
                      get_proj, extra: List[torch.Tensor] = None
                      ) -> torch.Tensor:
        tensors = list(extra) if extra else []
        for out in stage_outputs.values():
            if not torch.is_tensor(out):
                continue
            if out.dim() == 3:
                tensors.append(out.flatten(2).squeeze(1))
            elif out.dim() >= 2:
                tensors.append(out)
            else:
                tensors.append(out)

        if not tensors:
            return torch.zeros(1, _DEFAULT_FUSION_DIM, device=self.device)

        fused = torch.cat(tensors, dim=-1)
        if fused.shape[-1] != _DEFAULT_FUSION_DIM:
            proj = get_proj(fused.shape[-1])
            fused = proj(fused)
        return fused

    def _get_front_proj(self, in_dim: int) -> nn.Module:
        if self._front_proj is None:
            self._front_proj = nn.Linear(
                in_dim, _DEFAULT_FUSION_DIM).to(self.device)
        return self._front_proj

    def _get_middle_proj(self, in_dim: int) -> nn.Module:
        if self._middle_proj is None:
            self._middle_proj = nn.Linear(
                in_dim, _DEFAULT_FUSION_DIM).to(self.device)
        return self._middle_proj

    # ═══════════════════════════════════════════════════════════════════
    #  损失计算
    # ═══════════════════════════════════════════════════════════════════

    def _compute_stage_losses(self, outputs: Dict[str, Any],
                              targets: Optional[torch.Tensor],
                              front_fused: torch.Tensor,
                              middle_fused: torch.Tensor) -> Dict[str, Any]:
        losses = {}

        if "main_output" in outputs and targets is not None:
            main_out = outputs["main_output"]
            if torch.is_tensor(main_out):
                losses["main"] = F.mse_loss(main_out, targets)

        if torch.is_tensor(front_fused):
            losses["front_regularization"] = (
                front_fused.abs().mean() * 0.01
            )

        if torch.is_tensor(middle_fused):
            losses["middle_regularization"] = (
                middle_fused.std() * 0.01
            )

        for key, out in outputs.items():
            if isinstance(out, dict) and "loss" in out:
                losses[key] = out["loss"]

        for key, out in outputs.items():
            if key.startswith("back_") and torch.is_tensor(out):
                losses[key] = out.abs().mean() * _LOSS_WEIGHT_AUX

        for key, out in outputs.items():
            if key.startswith("middle_") and torch.is_tensor(out):
                losses[key] = out.std() * 0.005

        return losses

    # ═══════════════════════════════════════════════════════════════════
    #  训练步骤
    # ═══════════════════════════════════════════════════════════════════

    def step(self, sensory_data: Union[np.ndarray, torch.Tensor],
             targets: Optional[torch.Tensor] = None) -> E2EResult:
        start_time = time.time()
        self._step += 1

        if not _HAS_TORCH or self.optimizer is None:
            return E2EResult(step=self._step, total_loss=0.0,
                             warnings=["PyTorch或优化器不可用"])

        self._ensure_proj_in_optimizer()

        try:
            if isinstance(sensory_data, np.ndarray):
                sensory_tensor = torch.tensor(
                    sensory_data, dtype=torch.float32, device=self.device)
            else:
                sensory_tensor = sensory_data.to(self.device)

            if sensory_tensor.dim() == 1:
                sensory_tensor = sensory_tensor.unsqueeze(0)

            main_loss, forward_data = self.forward(sensory_tensor, targets)

            if torch.is_tensor(main_loss):
                total_loss = main_loss.mean()
            else:
                total_loss = torch.tensor(main_loss, device=self.device)

            stage_losses = forward_data.get("stage_losses", {})
            weighted_loss = total_loss

            for loss_name, loss_value in stage_losses.items():
                if loss_name == "main":
                    continue
                if torch.is_tensor(loss_value):
                    weighted_loss = weighted_loss + loss_value.mean()

            self.optimizer.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for pg in self.optimizer.param_groups for p in pg["params"]],
                max_norm=1.0,
            )
            self.optimizer.step()

            stage_gradients = {}
            for module_id, pm in self.get_all_modules().items():
                if pm.trainable and pm.enabled and isinstance(
                        pm.module, nn.Module):
                    grad_norm = sum(
                        p.grad.norm().item()
                        for p in pm.module.parameters()
                        if p.grad is not None
                    )
                    stage_gradients[module_id] = grad_norm

            total_loss_scalar = total_loss.item()

            self._loss_history.append({
                "step": self._step,
                "total_loss": total_loss_scalar,
            })

            if total_loss_scalar < self._best_loss:
                self._best_loss = total_loss_scalar

            return E2EResult(
                step=self._step,
                total_loss=total_loss_scalar,
                stage_losses={
                    k: (v.item() if torch.is_tensor(v) else v)
                    for k, v in stage_losses.items()
                },
                stage_gradients=stage_gradients,
                stage_outputs={
                    k: (v.shape if torch.is_tensor(v) else type(v).__name__)
                    for k, v in forward_data.get("outputs", {}).items()
                },
                duration_ms=(time.time() - start_time) * 1000,
            )

        except Exception as e:
            logger.error("[训练] 步骤 %d 失败: %s", self._step, e)
            traceback.print_exc()
            return E2EResult(step=self._step, total_loss=self._best_loss,
                             warnings=[f"训练失败: {e}"])

    # ═══════════════════════════════════════════════════════════════════
    #  Checkpoint
    # ═══════════════════════════════════════════════════════════════════

    def save_checkpoint(self, path: str, version: str = "1.0.0") -> bool:
        if not _HAS_TORCH:
            return False
        try:
            state = {
                "version": version, "step": self._step,
                "best_loss": self._best_loss, "modules": {},
            }
            for module_id, pm in self.get_all_modules().items():
                state["modules"][module_id] = {
                    "state_dict": pm.module.state_dict(),
                    "stage": pm.stage.value, "version": pm.version,
                    "trainable": pm.trainable, "lr_scale": pm.lr_scale,
                }
            if self.optimizer:
                state["optimizer"] = self.optimizer.state_dict()
            for key, proj in [("front_proj", self._front_proj),
                              ("middle_proj", self._middle_proj)]:
                if proj is not None:
                    state[key] = proj.state_dict()
            torch.save(state, path)
            logger.info("[保存] checkpoint: %s", path)
            return True
        except Exception as e:
            logger.error("[保存] checkpoint失败: %s", e)
            return False

    def load_checkpoint(self, path: str, strict: bool = False
                        ) -> Dict[str, Any]:
        if not _HAS_TORCH:
            return {"success": False, "error": "PyTorch不可用"}
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            loaded, failed = [], []
            for module_id, mstate in state.get("modules", {}).items():
                pm = self.get_module(module_id)
                if pm is None:
                    failed.append(module_id)
                    continue
                try:
                    pm.module.load_state_dict(
                        mstate["state_dict"], strict=strict)
                    loaded.append(module_id)
                except Exception as e:
                    logger.warning("[加载] %s 失败: %s", module_id, e)
                    failed.append(module_id)

            opt_ok = False
            if "optimizer" in state and self.optimizer:
                try:
                    self.optimizer.load_state_dict(state["optimizer"])
                    opt_ok = True
                except Exception as e:
                    logger.warning("[加载] 优化器失败: %s", e)

            for key, proj in [("front_proj", self._front_proj),
                              ("middle_proj", self._middle_proj)]:
                if key in state and proj is not None:
                    proj.load_state_dict(state[key])

            logger.info("[加载] 成功=%d 失败=%d", len(loaded), len(failed))
            return {
                "success": len(failed) == 0,
                "loaded": loaded, "failed": failed,
                "optimizer_loaded": opt_ok,
                "step": state.get("step", 0),
                "version": state.get("version", "unknown"),
            }
        except Exception as e:
            logger.error("[加载] checkpoint失败: %s", e)
            return {"success": False, "error": str(e)}

    # ═══════════════════════════════════════════════════════════════════
    #  状态
    # ═══════════════════════════════════════════════════════════════════

    def summary(self) -> str:
        all_modules = self.get_all_modules()
        lines = ["=" * 70,
                 "EndToEndTrainingPipeline 端到端统一训练管道",
                 "=" * 70,
                 f"步骤: {self._step} | 最佳损失: {self._best_loss:.6f}",
                 ""]

        for label, stage_dict in [
            ("[前端感知层] (front_end)", self.front_end),
            ("[中端认知层] (middle_ware)", self.middle_ware),
            ("[后端执行层] (back_end)", self.back_end),
        ]:
            lines.append(label)
            for mid, pm in stage_dict.items():
                status = "✓" if pm.enabled else "✗"
                train = "T" if pm.trainable else "F"
                params = sum(p.numel() for p in pm.module.parameters())
                lines.append(
                    f"  [{status}{train}] {mid}: "
                    f"lr_scale={pm.lr_scale:.2f} params={params:,}"
                )
            lines.append("")

        total = sum(sum(p.numel() for p in pm.module.parameters())
                    for pm in all_modules.values())
        trainable = sum(
            sum(p.numel() for p in pm.module.parameters() if p.requires_grad)
            for pm in all_modules.values())
        lines.append(f"参数统计: 总计={total:,} | 可训练={trainable:,}")
        lines.append("=" * 70)
        return "\n".join(lines)


def get_e2e_pipeline(device: str = "cpu") -> EndToEndTrainingPipeline:
    return EndToEndTrainingPipeline(device=device)


# ═══════════════════════════════════════════════════════════════════════
#  配置驱动扩展：让 EndToEndTrainingPipeline 从 YAML 配置加载
# ═══════════════════════════════════════════════════════════════════════


def _dynamic_import_class(python_path: str, class_name: str):
    """动态导入类"""
    try:
        module = importlib.import_module(python_path)
        cls = getattr(module, class_name, None)
        if cls is None:
            logger.warning("[动态导入] %s.%s 存在但无该属性", python_path, class_name)
        return cls
    except Exception as exc:
        logger.warning("[动态导入] %s.%s 失败: %s (%s)", python_path, class_name,
                     type(exc).__name__, exc)
        return None


def _get_default_pipeline_config_path() -> str:
    """获取默认的管道配置文件路径"""
    import os
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("layer5_engines", required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        logger.debug("_get_default_pipeline_config_path 执行失败: %s", e)
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..",
                    "configs", "model", "layers", "layer5_engines.yaml"),
        "configs/model/layers/layer5_engines.yaml",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return possible_paths[0]


class EndToEndTrainingPipelineConfigLoader(BaseModule):
    """
    端到端训练管道配置加载器

    从 configs/model/layers/layer5_engines.yaml 的 end_to_end_training 节加载配置，
    动态实例化所有组件并注册到管道中。
    """

    @staticmethod
    def load(config_path: str = None,
             pipeline_name: str = "end_to_end_training"
             ) -> EndToEndTrainingPipeline:
        """从配置文件加载端到端训练管道"""
        import yaml

        if config_path is None:
            config_path = _get_default_pipeline_config_path()

        with open(config_path, "r", encoding="utf-8") as f:
            full_config = yaml.safe_load(f) or {}

        pipelines = full_config.get("pipelines", {})
        pipeline_config = pipelines.get(pipeline_name)

        if not pipeline_config:
            logger.error("[配置加载] 未找到管道: %s", pipeline_name)
            return EndToEndTrainingPipeline()

        return EndToEndTrainingPipelineConfigLoader.load_from_config(pipeline_config)

    @staticmethod
    def load_from_config(pipeline_config: Dict[str, Any],
                        device: str = "cpu") -> EndToEndTrainingPipeline:
        """从配置字典加载端到端训练管道"""
        pipeline = EndToEndTrainingPipeline(device=device)

        stages = pipeline_config.get("stages", [])
        connections = pipeline_config.get("connections", [])
        training_config = pipeline_config.get("training_config", {})

        stage_map = {}

        for stage in stages:
            stage_id = stage.get("stage_id", "")
            stage_type = stage.get("stage_type", "middle_ware")
            stage_map[stage_id] = stage_type

            for comp in stage.get("components", []):
                module_id = comp.get("module", "")
                python_path = comp.get("python_path", "")
                class_name = comp.get("class_name", "")
                args = comp.get("args", {})
                trainable = comp.get("trainable", True)
                lr_scale = comp.get("lr_scale", 1.0)
                is_main_model = comp.get("is_main_model", False)
                enabled = comp.get("enabled", True)

                if not module_id:
                    continue

                if python_path and class_name:
                    cls = _dynamic_import_class(python_path, class_name)
                    if cls is None:
                        continue
                    try:
                        instance = cls(**args) if args else cls()
                    except Exception as exc:
                        logger.warning("[配置加载] 实例化 %s 失败: %s，跳过",
                                     module_id, exc)
                        continue
                else:
                    continue

                if stage_type == "front_end":
                    pipeline.register_front_end(module_id, instance,
                                             trainable=trainable,
                                             lr_scale=lr_scale)
                elif stage_type == "middle_ware":
                    pipeline.register_middle_ware(module_id, instance,
                                               trainable=trainable,
                                               lr_scale=lr_scale)
                elif stage_type == "back_end":
                    pipeline.register_back_end(module_id, instance,
                                            trainable=trainable,
                                            lr_scale=lr_scale,
                                            is_main_model=is_main_model)

                pm = pipeline.get_module(module_id)
                if pm:
                    pm.enabled = enabled

        # 注: 连接关系已在 front_end -> middle_ware -> back_end 的执行顺序中隐式处理
        # 如需显式连接控制，可在 EndToEndTrainingPipeline 中扩展 connect() 方法

        opt_kind = training_config.get("optimizer", "AdamW")
        base_lr = training_config.get("base_lr", 0.001)
        weight_decay = training_config.get("weight_decay", 0.0001)
        betas = training_config.get("betas", (0.9, 0.999))

        pipeline.build_optimizer(lr=base_lr, weight_decay=weight_decay,
                               betas=tuple(betas) if isinstance(betas, list) else betas)

        logger.info("[配置加载] 管道加载完成: front=%d middle=%d back=%d",
                   len(pipeline.front_end), len(pipeline.middle_ware),
                   len(pipeline.back_end))

        return pipeline


def load_e2e_pipeline(config_path: str = None) -> EndToEndTrainingPipeline:
    """便捷函数：从 configs/model/layers/layer5_engines.yaml 加载 end_to_end_training 管道"""
    return EndToEndTrainingPipelineConfigLoader.load(config_path)
