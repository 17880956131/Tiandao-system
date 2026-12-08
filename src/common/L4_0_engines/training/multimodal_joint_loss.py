# -*- coding: utf-8 -*-
"""
端到端多模态联合损失函数
========================

整合视觉、听觉、触觉、语言、认知等多模态损失，
形成统一的联合损失函数，驱动全脑模型端到端训练。

损失组成:
  L_total = λ1 * L_vision + λ2 * L_audio + λ3 * L_tactile
          + λ4 * L_language + λ5 * L_cognitive + λ6 * L_consistency
          + λ7 * L_sparsity + λ8 * L_world_model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class MultimodalJointLoss(nn.Module):
    """
    多模态联合损失函数
    
    整合多种模态的损失，形成统一的训练目标。
    支持动态权重调整和损失项开关。
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        self.config = config or {}
        
        # 损失权重 (可配置)
        self.weights = {
            'vision_recon': 0.25,      # 视觉重建损失
            'audio_recon': 0.15,       # 听觉重建损失
            'tactile_recon': 0.10,     # 触觉重建损失
            'language': 0.20,          # 语言生成损失
            'cognitive': 0.10,         # 认知一致性损失
            'modality_consistency': 0.10,  # 模态间一致性
            'sparsity': 0.05,          # 稀疏性损失
            'world_model': 0.05,       # 世界模型预测损失
        }
        
        # 从配置覆盖权重
        if 'weights' in self.config:
            self.weights.update(self.config['weights'])
        
        # 损失开关
        self.enabled_losses = set(self.weights.keys())
        if 'enabled_losses' in self.config:
            self.enabled_losses = set(self.config['enabled_losses'])
        
        self._loss_history = []
        
        # [P156] 懒加载MultimodalAlignmentLoss（复用已有实现，不重复）
        self._alignment_loss = None
        self._use_multimodal_alignment = True  # 默认启用对齐损失

    def _get_alignment_engine(self, device=None):
        """[P156] 获取MultimodalAlignmentEngine（懒加载，复用已有实现）
        
        [P162修复] 不再硬编码device='cpu'，由调用方传入目标设备。
        
        Args:
            device: 目标设备，如 'cuda', 'xpu', 'cpu' 或 torch.device 对象。
                   为None时使用默认设备（由create_alignment_engine决定）。
        """
        if self._alignment_loss is None and self._use_multimodal_alignment:
            try:
                from common.L4_1_models.multimodal.alignment_engine import create_alignment_engine
                engine_kwargs = {'config': {'semantic_dim': 256, 'temperature': 0.07}}
                if device is not None:
                    engine_kwargs['device'] = device
                self._alignment_loss = create_alignment_engine(**engine_kwargs)
                logger.info("[P156] MultimodalAlignmentEngine加载成功（复用已有实现）")
            except Exception as e:
                logger.warning("[P156] MultimodalAlignmentEngine加载失败: %s，使用旧的模态一致性损失", e)
                self._use_multimodal_alignment = False
        return self._alignment_loss

    def forward(self,
                vision_encoded: Optional[torch.Tensor] = None,
                vision_recon: Optional[torch.Tensor] = None,
                vision_target: Optional[torch.Tensor] = None,
                audio_encoded: Optional[torch.Tensor] = None,
                audio_recon: Optional[torch.Tensor] = None,
                audio_target: Optional[torch.Tensor] = None,
                tactile_encoded: Optional[torch.Tensor] = None,
                tactile_recon: Optional[torch.Tensor] = None,
                tactile_target: Optional[torch.Tensor] = None,
                language_logits: Optional[torch.Tensor] = None,
                language_target: Optional[torch.Tensor] = None,
                cognitive_state: Optional[torch.Tensor] = None,
                cognitive_target: Optional[torch.Tensor] = None,
                multimodal_features: Optional[Dict[str, torch.Tensor]] = None,
                hidden_activations: Optional[torch.Tensor] = None,
                world_prediction: Optional[torch.Tensor] = None,
                world_target: Optional[torch.Tensor] = None,
                # [P156] 多模态对齐特征（用于MultimodalAlignmentLoss）
                visual_features: Optional[torch.Tensor] = None,
                language_features: Optional[torch.Tensor] = None,
                audio_features: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算多模态联合损失
        
        Args:
            各模态的编码/重建/目标张量
            
        Returns:
            (total_loss, loss_dict)
        """
        loss_dict: Dict[str, float] = {}
        total_loss = torch.tensor(0.0, device=self._get_device(
            vision_encoded, audio_encoded, tactile_encoded, cognitive_state
        ))
        
        # ── 1. 视觉重建损失 ──
        if 'vision_recon' in self.enabled_losses:
            v_loss = self._compute_recon_loss(
                vision_recon, vision_target, vision_encoded, "vision"
            )
            if v_loss is not None:
                w = self.weights['vision_recon']
                total_loss = total_loss + w * v_loss
                loss_dict['vision_recon'] = float(v_loss.item())
        
        # ── 2. 听觉重建损失 ──
        if 'audio_recon' in self.enabled_losses:
            a_loss = self._compute_recon_loss(
                audio_recon, audio_target, audio_encoded, "audio"
            )
            if a_loss is not None:
                w = self.weights['audio_recon']
                total_loss = total_loss + w * a_loss
                loss_dict['audio_recon'] = float(a_loss.item())
        
        # ── 3. 触觉重建损失 ──
        if 'tactile_recon' in self.enabled_losses:
            t_loss = self._compute_recon_loss(
                tactile_recon, tactile_target, tactile_encoded, "tactile"
            )
            if t_loss is not None:
                w = self.weights['tactile_recon']
                total_loss = total_loss + w * t_loss
                loss_dict['tactile_recon'] = float(t_loss.item())
        
        # ── 4. 语言生成损失 ──
        if 'language' in self.enabled_losses:
            lang_loss = self._compute_language_loss(language_logits, language_target)
            if lang_loss is not None:
                w = self.weights['language']
                total_loss = total_loss + w * lang_loss
                loss_dict['language'] = float(lang_loss.item())
        
        # ── 5. 认知一致性损失 ──
        if 'cognitive' in self.enabled_losses:
            cog_loss = self._compute_cognitive_loss(cognitive_state, cognitive_target)
            if cog_loss is not None:
                w = self.weights['cognitive']
                total_loss = total_loss + w * cog_loss
                loss_dict['cognitive'] = float(cog_loss.item())
        
        # ── 6. 模态间一致性损失 ──
        # [P156] 优先使用MultimodalAlignmentLoss（复用已有实现），
        # 如果没有对齐特征，则回退到旧的模态一致性损失
        if 'modality_consistency' in self.enabled_losses:
            # [P162修复] 动态获取当前输入张量的设备，确保对齐引擎在正确设备上
            current_device = self._get_device(
                visual_features, language_features, audio_features,
                vision_encoded, audio_encoded, total_loss
            )
            alignment_engine = self._get_alignment_engine(device=current_device)
            # 如果对齐引擎已存在但设备不匹配，移动到正确设备
            if alignment_engine is not None and hasattr(alignment_engine, 'to'):
                try:
                    engine_device = next(alignment_engine.parameters()).device if hasattr(alignment_engine, 'parameters') else None
                    if engine_device is not None and str(engine_device) != str(current_device):
                        alignment_engine.to(current_device)
                        logger.debug("[P162] MultimodalAlignmentEngine设备同步: %s -> %s", engine_device, current_device)
                except Exception as e:
                    logger.warning("forward 执行失败: %s", e)
            if alignment_engine is not None and visual_features is not None and language_features is not None:
                # 使用MultimodalAlignmentEngine进行VLA三模态对齐
                try:
                    align_result = alignment_engine.align(
                        visual_features=visual_features,
                        language_features=language_features,
                        audio_features=audio_features,
                        train=False,  # 只计算损失，不更新参数（参数由外部优化器更新）
                    )
                    align_losses = align_result.get('losses', {})
                    cons_loss = align_losses.get('total_alignment_loss', None)
                    if cons_loss is not None:
                        # 处理浮点数和张量两种情况
                        if isinstance(cons_loss, torch.Tensor):
                            cons_loss_value = cons_loss.item()
                            cons_loss_tensor = cons_loss
                        else:
                            cons_loss_value = float(cons_loss)
                            cons_loss_tensor = torch.tensor(cons_loss_value, device=total_loss.device)
                        
                        w = self.weights['modality_consistency']
                        total_loss = total_loss + w * cons_loss_tensor
                        loss_dict['modality_consistency'] = cons_loss_value
                        
                        # 记录各向对齐损失
                        for k, v in align_losses.items():
                            if k != 'total_alignment_loss' and v is not None:
                                if isinstance(v, torch.Tensor):
                                    loss_dict[f'alignment/{k}'] = float(v.item())
                                else:
                                    loss_dict[f'alignment/{k}'] = float(v)
                except Exception as e:
                    logger.debug("[P156] MultimodalAlignmentLoss计算失败: %s，回退到旧实现", e)
                    cons_loss = self._compute_modality_consistency(multimodal_features)
                    if cons_loss is not None:
                        w = self.weights['modality_consistency']
                        total_loss = total_loss + w * cons_loss
                        loss_dict['modality_consistency'] = float(cons_loss.item())
            else:
                # 回退到旧的模态一致性损失
                cons_loss = self._compute_modality_consistency(multimodal_features)
                if cons_loss is not None:
                    w = self.weights['modality_consistency']
                    total_loss = total_loss + w * cons_loss
                    loss_dict['modality_consistency'] = float(cons_loss.item())
        
        # ── 7. 稀疏性损失 ──
        if 'sparsity' in self.enabled_losses:
            sparse_loss = self._compute_sparsity_loss(hidden_activations)
            if sparse_loss is not None:
                w = self.weights['sparsity']
                total_loss = total_loss + w * sparse_loss
                loss_dict['sparsity'] = float(sparse_loss.item())
        
        # ── 8. 世界模型预测损失 ──
        if 'world_model' in self.enabled_losses:
            wm_loss = self._compute_world_model_loss(world_prediction, world_target)
            if wm_loss is not None:
                w = self.weights['world_model']
                total_loss = total_loss + w * wm_loss
                loss_dict['world_model'] = float(wm_loss.item())
        
        # 记录历史
        loss_dict['total'] = float(total_loss.item())
        self._loss_history.append(loss_dict)
        if len(self._loss_history) > 1000:
            self._loss_history = self._loss_history[-1000:]
        
        return total_loss, loss_dict

    def _compute_recon_loss(self,
                           recon: Optional[torch.Tensor],
                           target: Optional[torch.Tensor],
                           encoded: Optional[torch.Tensor],
                           name: str) -> Optional[torch.Tensor]:
        """计算重建损失 (MSE)"""
        if recon is not None and target is not None:
            try:
                recon_flat = recon.reshape(recon.shape[0], -1)
                target_flat = target.reshape(target.shape[0], -1)
                min_d = min(recon_flat.shape[-1], target_flat.shape[-1])
                min_b = min(recon_flat.shape[0], target_flat.shape[0])
                if min_d > 0 and min_b > 0:
                    loss = F.mse_loss(
                        recon_flat[:min_b, :min_d],
                        target_flat[:min_b, :min_d]
                    )
                    # [2026-08-22 修复] 重建损失 clamp 上限防爆炸：
                    # 实测 vision_recon 从 1.4 爆炸到 194（身体感知输入 vs 模型重建
                    # 分布不匹配），大梯度反复冲撞语言权重 → 语言模型退化（吐不出字）。
                    # clamp 至 [0, 10] 后由外部权重(0.25)缩放，梯度可控不压制语言。
                    return loss.clamp(0.0, 10.0)
            except Exception as e:
                logger.debug(f"{name} 重建损失计算失败: {e}")
        return None

    def _compute_language_loss(self,
                              logits: Optional[torch.Tensor],
                              target: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """计算语言生成损失 (交叉熵)"""
        if logits is None or target is None:
            return None
        try:
            if logits.dim() == 3 and target.dim() == 2:
                return F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    target.reshape(-1),
                    ignore_index=-100
                )
            return F.cross_entropy(logits, target)
        except Exception as e:
            logger.debug(f"语言损失计算失败: {e}")
            return None

    def _compute_cognitive_loss(self,
                               state: Optional[torch.Tensor],
                               target: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """计算认知一致性损失 (余弦相似度 + MSE)"""
        if state is None or target is None:
            return None
        try:
            # [P0-fix 2026-07-30] 统一 reshape 到 2D，避免 3D [1,1,256] vs 2D [1,256]
            # 触发广播 warning
            s = state.reshape(state.shape[0], -1)
            t = target.reshape(target.shape[0], -1)
            min_d = min(s.shape[-1], t.shape[-1])
            min_b = min(s.shape[0], t.shape[0])
            if min_d == 0 or min_b == 0:
                return None

            s = s[:min_b, :min_d]
            t = t[:min_b, :min_d]

            mse = F.mse_loss(s, t)

            # 余弦相似度损失 (1 - cos_sim)
            cos_sim = F.cosine_similarity(s, t, dim=-1).mean()
            cos_loss = 1.0 - cos_sim

            return 0.7 * mse + 0.3 * cos_loss
        except Exception as e:
            logger.debug(f"认知损失计算失败: {e}")
            return None

    def _compute_modality_consistency(self,
                                      features: Optional[Dict[str, torch.Tensor]]
                                      ) -> Optional[torch.Tensor]:
        """计算模态间一致性损失
        
        鼓励不同模态的编码特征在共享子空间中接近
        """
        if not features or len(features) < 2:
            return None
        
        try:
            # 获取所有特征张量
            feats = []
            for key, feat in features.items():
                if isinstance(feat, torch.Tensor) and feat.dtype in (torch.float32, torch.float16, torch.bfloat16):
                    # 归一化到相同维度 (取最后一维做平均池化到固定维度)
                    feat_flat = feat.reshape(feat.shape[0], -1)
                    target_dim = 64
                    if feat_flat.shape[-1] > target_dim:
                        feat_flat = feat_flat[:, :target_dim]
                    elif feat_flat.shape[-1] < target_dim:
                        feat_flat = F.pad(feat_flat, (0, target_dim - feat_flat.shape[-1]))
                    feats.append(feat_flat)
            
            if len(feats) < 2:
                return None
            
            # 计算两两之间的距离
            total_loss = torch.tensor(0.0, device=feats[0].device)
            count = 0
            for i in range(len(feats)):
                for j in range(i + 1, len(feats)):
                    # MSE 距离
                    loss = F.mse_loss(feats[i], feats[j])
                    total_loss = total_loss + loss
                    count += 1
            
            return total_loss / max(count, 1)
        except Exception as e:
            logger.debug(f"模态一致性损失计算失败: {e}")
            return None

    def _compute_sparsity_loss(self, activations: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """计算稀疏性损失 (L1)"""
        if activations is None:
            return None
        try:
            return torch.mean(torch.abs(activations))
        except Exception as e:
            logger.debug(f"稀疏性损失计算失败: {e}")
            return None

    def _compute_world_model_loss(self,
                                   pred: Optional[torch.Tensor],
                                   target: Optional[torch.Tensor]
                                   ) -> Optional[torch.Tensor]:
        """计算世界模型预测损失"""
        if pred is None or target is None:
            return None
        try:
            # [P0-fix 2026-07-30] 统一 reshape 到 2D，避免维度不匹配广播
            p = pred.reshape(pred.shape[0], -1)
            t = target.reshape(target.shape[0], -1)
            min_d = min(p.shape[-1], t.shape[-1])
            min_b = min(p.shape[0], t.shape[0])
            if min_d > 0 and min_b > 0:
                return F.mse_loss(
                    p[:min_b, :min_d],
                    t[:min_b, :min_d]
                )
        except Exception as e:
            logger.debug(f"世界模型损失计算失败: {e}")
        return None

    def _get_device(self, *tensors) -> str:
        """获取设备"""
        for t in tensors:
            if isinstance(t, torch.Tensor):
                return t.device
        return 'cpu'

    def get_loss_history(self) -> list:
        """获取损失历史"""
        return self._loss_history.copy()

    def get_average_losses(self, window: int = 100) -> Dict[str, float]:
        """获取滑动平均损失"""
        if not self._loss_history:
            return {}
        
        recent = self._loss_history[-window:]
        avg = {}
        for key in recent[-1].keys():
            values = [h.get(key, 0.0) for h in recent if key in h]
            if values:
                avg[key] = sum(values) / len(values)
        return avg

    def set_weight(self, loss_name: str, weight: float):
        """动态调整损失权重"""
        if loss_name in self.weights:
            self.weights[loss_name] = weight
            logger.info(f"损失权重更新: {loss_name} = {weight}")

    def enable_loss(self, loss_name: str):
        """启用某个损失项"""
        if loss_name in self.weights:
            self.enabled_losses.add(loss_name)

    def disable_loss(self, loss_name: str):
        """禁用某个损失项"""
        self.enabled_losses.discard(loss_name)


def create_joint_loss(config: Optional[Dict] = None) -> MultimodalJointLoss:
    """创建多模态联合损失函数实例"""
    return MultimodalJointLoss(config)
