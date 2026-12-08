# -*- coding: utf-8 -*-
r"""
CognitiveConsistencyLoss — 认知一致性损失

多代权重叠加训练中的损失函数设计。

核心思想：
  总损失 = 任务损失 + 认知一致性损失 + 认知多样性损失
  
  - 任务损失：当前任务的标准损失（交叉熵、MSE等）
  - 认知一致性损失：保持与历史世代的输出一致性（防止灾难性遗忘）
  - 认知多样性损失：鼓励新世代与旧世代有差异（防止停滞）

对应学术概念：
  - EWC (Elastic Weight Consolidation): 保护重要权重
  - Knowledge Distillation: 教师-学生知识迁移
  - Diversity Loss: 集成多样性促进
  - Cognitive Dissonance: 认知不一致性效应

用法：
  from common.L2_0_tools.modeling.losses.cognitive_consistency import CognitiveConsistencyLoss
  
  criterion = CognitiveConsistencyLoss(
      consistency_weight=0.1,  # 一致性损失权重
      diversity_weight=0.01,    # 多样性损失权重
      ewc_weight=0.05,          # EWC 权重
      temperature=2.0,          # KL 散度温度
  )
  
  loss = criterion(
      current_output=output,
      history_outputs=[output_g1, output_g2],
      current_weights=model.state_dict(),
      history_weights=[weights_g1, weights_g2],
      task_loss=task_loss,
  )
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("CognitiveConsistencyLoss")


class CognitiveConsistencyLoss(nn.Module):
    """认知一致性损失
    
    三个损失维度：
      1. output_consistency: 输出层 KL 散度（软标签蒸馏）
      2. ewc: 参数级弹性权重巩固（保护重要参数）
      3. diversity: 世代多样性（鼓励变化但不过度）
    """
    
    def __init__(self,
                 consistency_weight: float = 0.1,
                 diversity_weight: float = 0.01,
                 ewc_weight: float = 0.05,
                 temperature: float = 2.0,
                 history_decay: float = 0.8):
        """
        Args:
            consistency_weight: 输出一致性损失权重
            diversity_weight: 多样性损失权重
            ewc_weight: EWC 参数一致性权重
            temperature: KL 散度温度参数
            history_decay: 历史世代衰减系数（越老的世代权重越小）
        """
        super().__init__()
        self.consistency_weight = consistency_weight
        self.diversity_weight = diversity_weight
        self.ewc_weight = ewc_weight
        self.temperature = temperature
        self.history_decay = history_decay
    
    def forward(self,
                current_output: torch.Tensor,
                task_loss: torch.Tensor,
                history_outputs: Optional[List[torch.Tensor]] = None,
                current_weights: Optional[Dict[str, torch.Tensor]] = None,
                history_weights: Optional[List[Dict[str, torch.Tensor]]] = None,
                fisher_information: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, Any]:
        """计算总损失
        
        Args:
            current_output: 当前模型输出
            task_loss: 任务损失（主损失）
            history_outputs: 历史世代的输出列表（按时间顺序）
            current_weights: 当前模型权重 state_dict
            history_weights: 历史世代权重列表
            fisher_information: Fisher 信息矩阵（用于 EWC）
        
        Returns:
            {
                "total": 总损失,
                "task": 任务损失,
                "consistency": 一致性损失,
                "diversity": 多样性损失,
                "ewc": EWC 损失,
            }
        """
        losses = {
            "task": task_loss,
            "consistency": torch.tensor(0.0, device=task_loss.device),
            "diversity": torch.tensor(0.0, device=task_loss.device),
            "ewc": torch.tensor(0.0, device=task_loss.device),
        }
        
        # 1. 输出一致性损失
        if self.consistency_weight > 0 and history_outputs and len(history_outputs) > 0:
            losses["consistency"] = self._output_consistency_loss(
                current_output, history_outputs)
        
        # 2. EWC 参数一致性损失
        if self.ewc_weight > 0 and current_weights and history_weights and len(history_weights) > 0:
            losses["ewc"] = self._ewc_loss(
                current_weights, history_weights, fisher_information)
        
        # 3. 多样性损失
        if self.diversity_weight > 0 and history_weights and len(history_weights) > 0:
            losses["diversity"] = self._diversity_loss(
                current_weights, history_weights)
        
        # 总损失
        losses["total"] = (
            losses["task"]
            + self.consistency_weight * losses["consistency"]
            + self.diversity_weight * losses["diversity"]
            + self.ewc_weight * losses["ewc"]
        )
        
        return losses
    
    # ── 输出一致性 ──────────────────────────────────
    
    def _output_consistency_loss(self,
                                  current_output: torch.Tensor,
                                  history_outputs: List[torch.Tensor]) -> torch.Tensor:
        """输出层 KL 散度损失（知识蒸馏风格）
        
        对每个历史世代计算 KL(current || history)，按时间衰减加权。
        """
        total_loss = torch.tensor(0.0, device=current_output.device)
        total_weight = 0.0
        
        T = self.temperature
        
        for i, hist_out in enumerate(history_outputs):
            # 越老的世代权重越小
            w = self.history_decay ** (len(history_outputs) - 1 - i)
            
            # 确保形状一致
            if current_output.shape != hist_out.shape:
                continue
            
            # KL 散度 (current || history)
            log_p = F.log_softmax(current_output / T, dim=-1)
            q = F.softmax(hist_out.detach() / T, dim=-1)
            kl = F.kl_div(log_p, q, reduction='batchmean') * (T * T)
            
            total_loss += w * kl
            total_weight += w
        
        if total_weight > 0:
            return total_loss / total_weight
        return total_loss
    
    # ── EWC 参数一致性 ──────────────────────────────
    
    def _ewc_loss(self,
                   current_weights: Dict[str, torch.Tensor],
                   history_weights: List[Dict[str, torch.Tensor]],
                   fisher_information: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """弹性权重巩固损失
        
        保护对历史任务重要的权重不被大幅修改。
        如果没有 Fisher 信息，则用 L2 距离近似。
        """
        total_loss = torch.tensor(0.0, device=list(current_weights.values())[0].device)
        total_weight = 0.0
        
        # 使用最新一代作为参考
        latest_hist = history_weights[-1]
        
        n_params = 0
        for name, param in current_weights.items():
            if name not in latest_hist:
                continue
            
            hist_param = latest_hist[name]
            
            if fisher_information and name in fisher_information:
                # 带 Fisher 信息的 EWC
                fisher = fisher_information[name]
                loss = (fisher * (param - hist_param.detach()) ** 2).sum()
            else:
                # 简化版：L2 距离
                loss = ((param - hist_param.detach()) ** 2).sum()
            
            total_loss += loss
            n_params += 1
        
        if n_params > 0:
            return total_loss / n_params
        return total_loss
    
    # ── 多样性损失 ──────────────────────────────────
    
    def _diversity_loss(self,
                         current_weights: Dict[str, torch.Tensor],
                         history_weights: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """世代多样性损失
        
        鼓励新世代与历史世代有差异（防止停滞）。
        用 1/距离 的倒数形式：差异越小，损失越大。
        """
        total_loss = torch.tensor(0.0, device=list(current_weights.values())[0].device)
        total_weight = 0.0
        
        for i, hist in enumerate(history_weights):
            w = self.history_decay ** (len(history_weights) - 1 - i)
            
            # 计算权重距离
            dist = 0.0
            n_params = 0
            for name, param in current_weights.items():
                if name not in hist:
                    continue
                diff = param - hist[name].detach()
                dist += (diff ** 2).sum().item()
                n_params += 1
            
            if n_params > 0 and dist > 0:
                # 多样性损失 = 1 / (1 + dist)  → 距离越小，损失越大
                avg_dist = dist / n_params
                loss = 1.0 / (1.0 + avg_dist)
                total_loss += w * loss
            
            total_weight += w
        
        if total_weight > 0:
            return total_loss / total_weight
        return total_loss
    
    # ── Fisher 信息估计 ──────────────────────────────
    
    @staticmethod
    def estimate_fisher(model: nn.Module,
                         dataloader: Any,
                         num_batches: int = 100,
                         device: str = "cpu") -> Dict[str, torch.Tensor]:
        """估计 Fisher 信息矩阵
        
        通过对模型输出采样来近似 Fisher 信息（对角线）。
        
        Args:
            model: 模型
            dataloader: 数据加载器
            num_batches: 使用的 batch 数
            device: 设备
        
        Returns:
            Fisher 信息字典 {param_name: fisher_diag}
        """
        fisher = {}
        for name, param in model.named_parameters():
            fisher[name] = torch.zeros_like(param.data)
        
        model.eval()
        batch_count = 0
        
        for batch in dataloader:
            if batch_count >= num_batches:
                break
            
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
            else:
                x = batch.to(device)
            
            # 前向传播
            output = model(x)
            
            # 采样一个输出类（用于 Fisher 近似）
            probs = F.softmax(output, dim=-1)
            sampled_class = torch.multinomial(probs.view(-1, probs.size(-1)), 1).squeeze()
            
            # 计算对数似然
            log_probs = F.log_softmax(output, dim=-1)
            sampled_log_prob = log_probs.gather(
                1, sampled_class.unsqueeze(1)).squeeze()
            
            # 反向传播
            model.zero_grad()
            sampled_log_prob.sum().backward()
            
            # 累积 Fisher 信息
            for name, param in model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data ** 2
            
            batch_count += 1
        
        # 平均
        if batch_count > 0:
            for name in fisher:
                fisher[name] /= batch_count
        
        return fisher


__all__ = ["CognitiveConsistencyLoss"]
