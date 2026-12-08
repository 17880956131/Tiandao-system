"""
AssembledModel — 组装完成的模型架构
====================================

包含前向传播、训练步骤、权重管理等功能。
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import os
from typing import Any, Dict, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

logger = logging.getLogger(__name__)

# 顶层导入（消除函数内延迟导入）
try:
    from common.L5_2_services.model.architecture.builder_features import (
        bridge_to_cognitive_impl,
        extract_vision_features_impl,
        resolve_feature_from_module,
    )
except Exception as _imp_err:
    logger.debug("导入 model_architecture_builder_features 失败: %s", _imp_err)
    bridge_to_cognitive_impl = None
    extract_vision_features_impl = None
    resolve_feature_from_module = None


class AssembledModel(BaseModule):
    """组装完成的模型架构实例。

    属性:
        layers: Dict[layer_id, Dict[module_name, instance]]
        main_module: 主模型 (TiandaoCoreModel 等)

    数据流（端到端管道）:
        原始帧 -> vision_encoder -> [sensory features]
                          -> consciousness_bridge -> [cognitive state]
                          -> core_model (TiandaoCoreModel) 文本/决策输出
    """

    # ═════════ 通用层顺序（兼容原有架构）═════════
    _LAYER_ORDER = ["perception", "attention_gate", "verification", "cognition",
                    "memory_consolidation", "loop_verify", "automation", "execution"]

    def __init__(self, layers: Dict[str, Dict[str, Any]],
                 layer_config: list,
                 connections: list,
                 feedback: list,
                 fusion_dim: int,
                 main_module: Any,
                 optimizer: Any,
                 device: str):
        self.layers = layers
        self.layer_config = layer_config
        self.connections = connections
        self.feedback = feedback
        self.fusion_dim = fusion_dim
        self.main_module = main_module
        self.optimizer = optimizer
        self.device = device
        self._step = 0
        self._proj_cache: Dict[str, nn.Module] = {}

        # ═════════ 跨层链接：识别感知/认知桥接模块 ═════════
        self.vision_encoder = None
        self.consciousness_bridge = None
        self._bridge_output_dim = 256

        # 从 perception 层查找 vision encoder
        for enc_name in ("vision_encoder", "ttt_visual_encoder", "realtime_vision"):
            mod = layers.get("perception", {}).get(enc_name)
            if mod is not None:
                self.vision_encoder = mod
                logger.info("[管道] 视觉编码器: %s", enc_name)
                break

        # 从 cognition 层查找 consciousness bridge
        for cb_name in ("consciousness_bridge", "cognitive_consciousness"):
            mod = layers.get("cognition", {}).get(cb_name)
            if mod is not None:
                self.consciousness_bridge = mod
                logger.info("[管道] 认知桥接: %s", cb_name)
                break

        # 构建辅助投影层（用于适配视觉特征到 core_model 的 sensory_dim）
        self._sensory_proj = None
        self._bridge_proj = None
        if main_module is not None and _HAS_TORCH:
            target_dim = getattr(main_module, "sensory_dim", 256)
            self._sensory_proj = nn.Identity()
            bridge_dim = (getattr(main_module, 'd_model', 128) * 2
                          if hasattr(main_module, 'd_model') else 256)
            self._bridge_proj = nn.Identity()
            self._sensory_target_dim = target_dim
            self._bridge_target_dim = bridge_dim

    # ════════════ 特征提取 ════════════

    def _resolve_feature_from_module(self, module) -> Optional[torch.Tensor]:
        """从模块获取最新的特征向量（heuristic-based）。"""
        return resolve_feature_from_module(module)

    def extract_vision_features(self, raw_frame: Any) -> Optional[torch.Tensor]:
        """通过 vision_encoder 从原始帧提取视觉特征。"""
        target = self._sensory_target_dim if hasattr(self, '_sensory_target_dim') else 256
        return extract_vision_features_impl(self.vision_encoder, raw_frame, target)

    def bridge_to_cognitive(self, vision_features: torch.Tensor) -> Dict[str, Any]:
        """将视觉特征传递给 consciousness_bridge，返回认知状态。"""
        target = self._bridge_target_dim if hasattr(self, '_bridge_target_dim') else 256
        return bridge_to_cognitive_impl(self.consciousness_bridge, vision_features, target)

    # ════════════ 前向传播 ════════════

    def forward_with_perception(self, tokens: torch.Tensor,
                                raw_frame: Any = None,
                                sensory_features: Optional[torch.Tensor] = None
                                ) -> Tuple[Any, Dict[str, Any]]:
        """感知→认知→主模型 端到端前向传播。

        Args:
            tokens: 输入 token ids [B, L]
            raw_frame: 原始图像帧 (H, W, C)，可选
            sensory_features: 预计算好的 256 维视觉特征，可选

        Returns:
            (logits, diagnostics_dict)
        """
        if self.main_module is None:
            raise RuntimeError("主模型未初始化，无法执行 forward_with_perception")

        diag: Dict[str, Any] = {
            "vision_encoder_used": self.vision_encoder is not None,
            "bridge_used": self.consciousness_bridge is not None,
        }

        # 步骤 1：视觉特征提取
        vision_feat = None
        if sensory_features is not None:
            vision_feat = torch.as_tensor(sensory_features, dtype=torch.float32)
            diag["vision_source"] = "provided_features"
        elif raw_frame is not None and self.vision_encoder is not None:
            vision_feat = self.extract_vision_features(raw_frame)
            diag["vision_source"] = "vision_encoder"
        elif raw_frame is not None:
            vision_feat = self.extract_vision_features(raw_frame)
            diag["vision_source"] = "fallback_downsample"

        # 步骤 2：认知桥接
        cognitive_state = None
        coherence = 0.5
        entropy = 0.3
        if vision_feat is not None and self.consciousness_bridge is not None:
            bridge_out = self.bridge_to_cognitive(vision_feat)
            cognitive_state = bridge_out["state"]
            coherence = bridge_out["coherence"]
            entropy = bridge_out["entropy"]
            diag.update({
                "coherence": coherence,
                "entropy": entropy,
                "purity": bridge_out["purity"],
            })

        # 步骤 3：传递给主模型
        try:
            main_out, info = self.main_module(
                tokens,
                sensory_context=vision_feat.unsqueeze(0) if vision_feat is not None else None,
                cognitive_state=cognitive_state.unsqueeze(0) if cognitive_state is not None else None,
            )
            diag["sensory_injected"] = info.get("sensory_injected", False)
            return main_out, diag
        except Exception as exc:
            logger.warning("[AssembledModel] forward_with_perception failed: %s", exc)
            # 回退：主模型直接推理
            try:
                main_out, _ = self.main_module(tokens)
                diag["fallback"] = True
                return main_out, diag
            except Exception:
                raise

    def forward(self, sensory_data: Any) -> Tuple[Any, Dict[str, Any]]:
        """端到端前向传播（通用）。

        数据流: perception→attention_gate→verification→cognition→memory_consolidation→loop_verify→automation→execution
        """
        layer_outputs: Dict[str, Any] = {}
        current = sensory_data

        for lid in self._LAYER_ORDER:
            mods = self.layers.get(lid, {})
            if not mods:
                continue

            outputs = {}
            for name, module in mods.items():
                try:
                    if hasattr(module, "forward") and callable(module.forward):
                        out = module.forward(current)
                    elif callable(module):
                        out = module(current)
                    else:
                        continue
                    outputs[name] = out
                except Exception as exc:
                    logger.debug("[前向] %s/%s 失败: %s", lid, name, exc)

            if outputs:
                current = self._fuse_outputs(outputs, lid)
            layer_outputs[lid] = current

        return current, layer_outputs

    # ════════════ 训练步骤 ════════════

    def train_sensory_step(self, raw_frame: Any = None,
                            sensory_features: Optional[torch.Tensor] = None,
                            use_bridge: bool = True) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """端到端感知训练步骤：原始帧→视觉编码→认知桥接→主模型训练。"""
        if self.main_module is None:
            return {"error": "main_module unavailable"}

        # 视觉特征
        vision_feat = None
        if sensory_features is not None:
            vision_feat = torch.as_tensor(sensory_features, dtype=torch.float32)
        elif raw_frame is not None:
            vision_feat = self.extract_vision_features(raw_frame)

        if vision_feat is None:
            vision_feat = torch.randn(
                self._sensory_target_dim if hasattr(self, '_sensory_target_dim') else 256)

        # 认知桥接
        cognitive_state = None
        coherence = 0.5
        entropy = 0.3
        if use_bridge and self.consciousness_bridge is not None:
            bridge_out = self.bridge_to_cognitive(vision_feat)
            cognitive_state = bridge_out["state"]
            coherence = bridge_out["coherence"]
            entropy = bridge_out["entropy"]

        # 主模型训练步骤
        try:
            result = self.main_module.train_sensory_step(
                vision_feat.unsqueeze(0),
                cognitive_state=cognitive_state,
                coherence=coherence,
                entropy=entropy,
            )
            self._step += 1
            return {"step": self._step, **result}
        except Exception as exc:
            logger.warning("[AssembledModel] train_sensory_step failed: %s", exc)
            return {"step": self._step, "error": str(exc)}

    def step(self, sensory_data: Any, targets: Optional[Any] = None) -> Dict[str, Any]:
        """一次训练步骤：前向 + 反向传播。"""
        if not _HAS_TORCH:
            return {"step": 0, "loss": 0}

        import torch.nn.functional as F

        output, _ = self.forward(sensory_data)

        loss = torch.tensor(0.0, device=self.device)
        if targets is not None and torch.is_tensor(output):
            loss = F.mse_loss(output, targets)

        grad_norm = 0.0
        if self.optimizer and loss.requires_grad:
            self.optimizer.zero_grad()
            loss.backward()
            params = [p for pg in self.optimizer.param_groups for p in pg["params"]]
            if params:
                grad_norm = nn.utils.clip_grad_norm_(params, 1.0).item()
            self.optimizer.step()

        self._step += 1
        return {
            "step": self._step,
            "loss": float(loss.item()),
            "grad_norm": grad_norm,
        }

    # ════════════ 权重管理 ════════════

    def save_weights(self, save_dir: str, epoch: int = 0, metric: float = 0.0) -> Dict[str, Any]:
        """保存所有已注册模块的权重（配置驱动，数据分离）。"""
        os.makedirs(save_dir, exist_ok=True)
        saved: Dict[str, str] = {}

        # 主模型权重
        if self.main_module is not None:
            path = os.path.join(save_dir, "core_model.pt")
            try:
                if hasattr(self.main_module, "save_weights") and callable(self.main_module.save_weights):
                    self.main_module.save_weights(path, epoch=epoch, metric=metric)
                else:
                    state = {
                        "model_state_dict": self.main_module.state_dict(),
                        "epoch": epoch, "metric": metric,
                        "class_name": type(self.main_module).__name__,
                    }
                    torch.save(state, path)
                saved["core_model"] = path
            except Exception as exc:
                logger.warning("core_model 权重保存失败: %s", exc)

        # 优化器状态
        if self.optimizer is not None:
            path = os.path.join(save_dir, "optimizer.pt")
            try:
                torch.save({"optimizer_state_dict": self.optimizer.state_dict(),
                            "epoch": epoch}, path)
                saved["optimizer"] = path
            except Exception as exc:
                logger.warning("optimizer 权重保存失败: %s", exc)

        # 按层保存其他可训练模块
        for lid, mods in self.layers.items():
            for name, module in mods.items():
                if module is self.main_module:
                    continue
                if not hasattr(module, "parameters"):
                    continue
                try:
                    params = list(module.parameters())
                    if not params or not any(p.requires_grad for p in params):
                        continue

                    path = os.path.join(save_dir, f"{lid}_{name}.pt")
                    state = {
                        "module_state_dict": module.state_dict(),
                        "class_name": type(module).__name__,
                        "epoch": epoch,
                    }
                    torch.save(state, path)
                    saved[f"{lid}/{name}"] = path
                except Exception as exc:
                    logger.debug("%s/%s 权重保存失败: %s", lid, name, exc)

        return {"status": "ok", "saved": saved, "count": len(saved)}

    def load_weights(self, save_dir: str) -> Dict[str, Any]:
        """从保存目录加载所有模块权重。"""
        loaded: Dict[str, Any] = {}
        manifest = os.path.join(save_dir, "core_model.pt")
        if self.main_module is not None and os.path.exists(manifest):
            try:
                state = torch.load(manifest, map_location='cpu', weights_only=False)
                missing, unexpected = self.main_module.load_state_dict(
                    state.get("model_state_dict", state), strict=False
                )
                loaded["core_model"] = {"missing": len(missing), "unexpected": len(unexpected)}
            except Exception as exc:
                logger.warning("core_model 权重加载失败: %s", exc)

        # 加载优化器
        opt_path = os.path.join(save_dir, "optimizer.pt")
        if self.optimizer is not None and os.path.exists(opt_path):
            try:
                opt_state = torch.load(opt_path, map_location='cpu', weights_only=False)
                self.optimizer.load_state_dict(opt_state["optimizer_state_dict"])
                loaded["optimizer"] = "ok"
            except Exception as exc:
                logger.debug("optimizer 权重加载失败: %s", exc)

        # 加载其他模块
        for filename in os.listdir(save_dir):
            if not filename.endswith(".pt"):
                continue
            if filename in ("core_model.pt", "optimizer.pt"):
                continue

            key = filename[:-3]
            parts = key.split("_", 1)
            if len(parts) != 2:
                continue
            lid, name = parts
            module = self.layers.get(lid, {}).get(name)
            if module is None:
                continue
            try:
                state = torch.load(os.path.join(save_dir, filename),
                                   map_location='cpu', weights_only=False)
                module.load_state_dict(state.get("module_state_dict", state), strict=False)
                loaded[f"{lid}/{name}"] = "ok"
            except Exception as exc:
                logger.debug("%s/%s 权重加载失败: %s", lid, name, exc)

        return {"status": "ok", "loaded": loaded}

    # ════════════ 辅助方法 ════════════

    def _fuse_outputs(self, outputs: Dict[str, Any], layer_id: str) -> Any:
        """融合同一层内多个模块的输出。"""
        tensors = []
        for out in outputs.values():
            if torch.is_tensor(out):
                if out.dim() == 3:
                    out = out.flatten(2).squeeze(1)
                tensors.append(out)

        if not tensors:
            return None
        if len(tensors) == 1:
            return tensors[0]

        fused = torch.cat(tensors, dim=-1)
        if fused.shape[-1] != self.fusion_dim:
            proj = self._get_proj(layer_id, fused.shape[-1])
            fused = proj(fused)
        return fused

    def _get_proj(self, key: str, in_dim: int) -> nn.Module:
        if key not in self._proj_cache:
            proj = nn.Linear(in_dim, self.fusion_dim).to(self.device)
            self._proj_cache[key] = proj
            if self.optimizer:
                lr = self.optimizer.param_groups[0]["lr"] * 0.3
                self.optimizer.add_param_group({
                    "params": proj.parameters(),
                    "lr": lr,
                    "name": f"_proj_{key}",
                })
        return self._proj_cache[key]

    def summary(self) -> str:
        lines = ["=" * 60, "模型架构 (8层 仿人脑)", "=" * 60]
        for lid in self._LAYER_ORDER:
            mods = self.layers.get(lid, {})
            lines.append(f"\n[{lid}]")
            for name, m in mods.items():
                cname = type(m).__name__
                has_params = hasattr(m, "parameters")
                n_params = sum(p.numel() for p in m.parameters()) if has_params else 0
                lines.append(f"  {name:<30s} {cname:<25s} params={n_params:,}")
        lines.append("=" * 60)
        return "\n".join(lines)
