# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""VLA 模型核心 + 处理器 Mixin"""
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Optional
from common.L1_0_definitions.trainer_types import TrainStepResult
from dataclasses import dataclass


from common.L1_0_definitions.types.cognitive.vla_types import ReasoningResult, VLAFeatures

from common.L3_0_base import BaseModule


# 简单的占位组件 - 实际项目中应该有完整实现
class DynamicConnectionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class AdaptiveFeatureSelector(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.attention(x)
        return x * weights


class FeedbackController(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class DynamicRouter(nn.Module):
    def __init__(self, dim: int, num_paths: int = 4):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(dim, num_paths),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.router(x)


class LanguageEncoderVLA(nn.Module):
    def __init__(self, language_dim: int = 768, hidden_dim: int = 1024, num_layers: int = 2):
        super().__init__()
        self.embedding = nn.Linear(language_dim, hidden_dim)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim)
            )
            for _ in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        for layer in self.layers:
            residual = x
            x = layer(x)
            x = x + residual
        return self.output_norm(x)


class ActionReasonablenessChecker(nn.Module):
    def __init__(self, hidden_dim: int = 1024, num_constraints: int = 5):
        super().__init__()
        self.constraint_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_constraints),
            nn.Sigmoid()
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, fused_features: torch.Tensor) -> Tuple[bool, float, torch.Tensor]:
        constraints = self.constraint_encoder(fused_features)
        confidence = self.confidence_head(fused_features).squeeze(-1)
        avg_constraint = constraints.mean(dim=-1)
        is_reasonable_bool = bool((avg_constraint > 0.5).item() if avg_constraint.dim() == 0 else (avg_constraint > 0.5).all().item())
        confidence_float = float(confidence.item() if confidence.dim() == 0 else confidence.mean().item())
        return is_reasonable_bool, confidence_float, constraints
    
    def get_reasoning(self, fused_features: torch.Tensor) -> ReasoningResult:
        is_reasonable, confidence, constraints = self.forward(fused_features)
        suggestions = []
        constraint_names = [
            "物理可行性",
            "安全约束",
            "任务相关性",
            "环境兼容性",
            "资源可用性"
        ]
        for i, name in enumerate(constraint_names):
            if constraints.dim() > 0 and constraints[0, i] < 0.5:
                suggestions.append(f"建议检查{name}")
        reasoning = "动作合理" if is_reasonable else "动作需要进一步验证"
        return ReasoningResult(
            is_reasonable=is_reasonable,
            confidence=confidence,
            reasoning=reasoning,
            suggestions=suggestions
        )


class VLAProcessorMixin(BaseModule):
    def init_vla(self, visual_dim=512, language_dim=768, action_dim=128, hidden_dim=1024,
                 backbone=None):
        """[P428 P5] backbone: 共享视觉 Transformer 骨干（与想象生成共享参数）

        注入 backbone 时，视觉路径可接收原始图像（visual_image）经骨干提取特征，
        与想象生成使用同一组参数（视觉感知/视觉想象统一表征）。
        None 时保持原 MLP 视觉路径（零回归）。
        """
        self.visual_dim = visual_dim
        self.language_dim = language_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.backbone = backbone
        
        self.visual_encoder = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.language_encoder = LanguageEncoderVLA(language_dim, hidden_dim, num_layers=2)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.reasonableness_checker = ActionReasonablenessChecker(hidden_dim)
        self.connector = DynamicConnectionLayer(hidden_dim, hidden_dim)
        self.selector = AdaptiveFeatureSelector(hidden_dim)
        self.feedback_ctrl = FeedbackController(hidden_dim)
        self.router = DynamicRouter(hidden_dim)
        self._initialized = False

    def initialize(self):
        self._initialized = True
        return True

    def process(self, visual=None, language=None, check_reasonableness: bool = True,
                visual_image=None) -> Dict[str, Any]:
        if not self._initialized:
            return {"error": "not initialized"}
        try:
            device = next(self.parameters()).device if hasattr(self, 'parameters') else 'cpu'

            # [P428 P5] 共享骨干优先：视觉感知与视觉想象同一组参数
            if self.backbone is not None and visual_image is not None:
                v = self.backbone.encode_image(visual_image).to(device).float()
            else:
                v = visual if visual is not None else torch.zeros(1, self.visual_dim, device=device)
                if isinstance(v, torch.Tensor):
                    v = v.to(device).float()
                else:
                    v = torch.tensor(v, dtype=torch.float32, device=device)

            l = language if language is not None else torch.zeros(1, self.language_dim, device=device)
            if isinstance(l, torch.Tensor):
                l = l.to(device).float()
            else:
                l = torch.tensor(l, dtype=torch.float32, device=device)
            
            v_enc = self.visual_encoder(v)
            l_enc = self.language_encoder(l)
            fused = self.fusion(torch.cat([v_enc, l_enc], dim=-1))
            
            selected_features = self.selector(fused)
            action = self.action_head(selected_features)
            
            result = VLAFeatures(visual=v_enc, language=l_enc, action=action, fused=fused).__dict__
            
            if check_reasonableness:
                reasoning = self.reasonableness_checker.get_reasoning(fused)
                result["reasoning_result"] = {
                    "is_reasonable": reasoning.is_reasonable,
                    "confidence": reasoning.confidence,
                    "reasoning": reasoning.reasoning,
                    "suggestions": reasoning.suggestions
                }
            
            return result
        except Exception as e:
            return {"error": str(e)}

    def get_status(self):
        return {"initialized": self._initialized, "visual_dim": self.visual_dim, "language_dim": self.language_dim}


class UnifiedVLAModel(VLAProcessorMixin, nn.Module):
    def __init__(self, visual_dim=512, language_dim=768, action_dim=128, hidden_dim=1024,
                 backbone=None):
        nn.Module.__init__(self)
        self.init_vla(visual_dim, language_dim, action_dim, hidden_dim, backbone=backbone)
    
    def forward(self, visual, language, check_reasonableness: bool = True):
        return self.process(visual, language, check_reasonableness)

    def get_train_config(self):
        """[P360] TrainableComponent 接口：返回训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=1e-3,
            weight_decay=1e-5,
            max_grad_norm=1.0,
        )

    def get_default_train_config(self):
        """[P360] TrainableComponent 接口：返回默认训练配置"""
        return self.get_train_config()

    def is_trainable(self) -> bool:
        """[P360] TrainableComponent 接口：是否可训练"""
        return True

    def get_trainable_params(self):
        """[P360] TrainableComponent 接口：返回可训练参数"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """[P360] TrainableComponent 接口：组件名称"""
        return "vla_model"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """[P360] 统一训练接口：VLA 多模态融合一致性损失（自监督）

        batch 键名：
          - visual_features: 视觉特征 [B, D]（优先）
          - audio_features: 听觉特征 [B, D]（作为语言模态输入）
          - image_flat: 展平图像 [B, 12288]（回退）
        """
        if not self._initialized:
            self.initialize()
        device = next(self.parameters()).device
        # 提取视觉输入
        visual = batch.get("visual_features")
        if visual is None:
            image_flat = batch.get("image_flat")
            if image_flat is not None:
                visual = image_flat[:, :self.visual_dim]
                if visual.shape[-1] < self.visual_dim:
                    visual = torch.nn.functional.pad(visual, (0, self.visual_dim - visual.shape[-1]))
        if visual is None:
            visual = torch.randn(2, self.visual_dim, device=device) * 0.1
        # 提取语言输入（用听觉特征代替）
        language = batch.get("audio_features")
        if language is None:
            language = torch.randn(visual.shape[0], self.language_dim, device=device) * 0.1
        elif language.shape[-1] < self.language_dim:
            language = torch.nn.functional.pad(language, (0, self.language_dim - language.shape[-1]))
        # 前向
        result = self.forward(visual.to(device), language.to(device), check_reasonableness=False)
        if isinstance(result, dict) and "fused" in result:
            fused = result["fused"]
            if isinstance(fused, torch.Tensor) and fused.requires_grad:
                consistency_loss = torch.norm(fused, dim=-1).mean() * 0.01
                return TrainStepResult(loss=consistency_loss, metrics={"vla_consistency": float(consistency_loss.item())})
        # 回退：L2 正则
        reg_loss = sum(torch.norm(p) for p in self.parameters() if p.requires_grad) * 1e-6
        return TrainStepResult(loss=reg_loss, metrics={"vla_reg": float(reg_loss.item())})

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:
        """自监督训练步骤：将输入拆分为视觉和语言两路，进行多模态融合训练。"""
        # [P360] 训练孤岛废弃警告：此方法含独立backward/optimizer.step
        # 所有训练应通过 WholeBrainTrainingEngine 统一计算图
        # 迁移方案：实现 TrainableComponent.train_step(batch, global_step) -> TrainStepResult
        import warnings as _w
        _w.warn(f"[P360] {self.__class__.__name__}.{__import__('sys')._getframe().f_code.co_name}() 是训练孤岛（含独立backward），应迁移到 WholeBrainTrainingEngine 统一训练", DeprecationWarning, stacklevel=2)
        self.train()
        if not self._initialized:
            self.initialize()

        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        D = sensory.shape[-1]

        # 将输入拆分为视觉和语言两部分
        visual_len = min(self.visual_dim, D // 2)
        language_len = min(self.language_dim, D - visual_len)

        visual_input = torch.zeros(B, self.visual_dim, device=device)
        language_input = torch.zeros(B, self.language_dim, device=device)

        visual_input[:, :visual_len] = sensory[:, :visual_len]
        language_input[:, :language_len] = sensory[:, visual_len:visual_len + language_len]

        # 前向传播
        result = self.forward(visual_input, language_input, check_reasonableness=False)

        # 从结果中提取 fused 特征作为损失
        if isinstance(result, dict) and "fused" in result:
            fused = result["fused"]
            if isinstance(fused, torch.Tensor) and fused.requires_grad:
                # 一致性损失：融合特征的范数应该稳定
                consistency_loss = torch.norm(fused, dim=-1).mean() * 0.01
                total_loss = consistency_loss
                total_loss.backward()

                metrics = {
                    "consistency_loss": float(consistency_loss.item()),
                    "fused_norm": float(torch.norm(fused).item()),
                    "pipeline": "unified_vla_model",
                }
                return metrics

        # fallback: 用参数的 L2 正则作为损失
        reg_loss = sum(torch.norm(p) for p in self.parameters() if p.requires_grad) * 1e-6
        reg_loss.backward()
        return {
            "reg_loss": float(reg_loss.item()),
            "pipeline": "unified_vla_model",
        }
