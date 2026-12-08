"""
[P344] 世代进化训练策略Mixin

把training_engine.py里的世代训练单步与世代提交拆出来，
变成独立的可插拔策略。
"""

import logging
import os
from typing import Any, Dict, Optional

import torch

_logger = logging.getLogger(__name__)


class GenerationalTrainingStrategyMixin:
    """[P344] 世代进化训练策略Mixin

    提供功能：
    - train_step_generational()
    - commit_generation()
    """

    def train_step_generational(self, batch_data, device=None) -> Dict[str, Any]:
        """世代叠加训练的单步训练
        
        在标准训练步基础上，增加认知一致性损失。
        
        Args:
            batch_data: 批次数据
            device: 设备
        
        Returns:
            {loss, metrics, ...}
        """
        if self._generational_stack is None or self._generational_loss is None:
            # 退化为标准训练
            return self.train_step(batch_data, device)
        
        if device is None:
            device = self._device
        
        # 标准前向传播
        if self._orchestrator is not None and hasattr(self._orchestrator, 'model'):
            model = self._orchestrator.model
        elif self._model is not None:
            model = self._model
        else:
            return {"loss": 0.0, "error": "no_model"}
        
        model.train()
        
        # 前向传播
        if isinstance(batch_data, (list, tuple)):
            x = batch_data[0].to(device) if hasattr(batch_data[0], 'to') else batch_data[0]
            y = batch_data[1].to(device) if len(batch_data) > 1 and hasattr(batch_data[1], 'to') else None
        else:
            x = batch_data.to(device) if hasattr(batch_data, 'to') else batch_data
            y = None
        
        output = model(x)
        
        # 任务损失
        if y is not None and self._criterion is not None:
            task_loss = self._criterion(output, y)
        else:
            task_loss = output.abs().mean()
        
        # 获取历史世代输出（用最新世代权重前向）
        history_outputs = []
        if self._generational_stack.size >= 1:
            # 保存当前权重
            current_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            
            # 用历史世代权重前向
            for i in range(min(self._generational_stack.size, 3)):  # 最多取前3代
                gen = self._generational_stack.generations[i]
                model.load_state_dict(gen.weights, strict=False)
                with torch.no_grad():
                    hist_out = model(x)
                history_outputs.append(hist_out)
            
            # 恢复当前权重
            model.load_state_dict(current_state)
        
        # 认知一致性损失
        current_weights = dict(model.named_parameters())
        history_weights = [g.weights for g in self._generational_stack.generations[-3:]]
        
        loss_dict = self._generational_loss(
            current_output=output,
            task_loss=task_loss,
            history_outputs=history_outputs if history_outputs else None,
            current_weights=current_weights,
            history_weights=history_weights if history_weights else None,
        )
        
        # 反向传播
        if self.optimizer is not None:
            self.optimizer.zero_grad()
            loss_dict["total"].backward()
            self.optimizer.step()
        
        return {
            "loss": loss_dict["total"].item(),
            "task_loss": loss_dict["task"].item(),
            "consistency_loss": loss_dict["consistency"].item(),
            "diversity_loss": loss_dict["diversity"].item(),
            "ewc_loss": loss_dict["ewc"].item(),
            "generation": self._generational_stack.current_generation,
            "stack_size": self._generational_stack.size,
        }

    def commit_generation(self, phase: str = "unknown", loss: float = 0.0) -> Optional[int]:
        """将当前模型权重提交为新世代
        
        Args:
            phase: 训练阶段名称
            loss: 当前损失值
        
        Returns:
            新世代编号，失败返回 None
        """
        if self._generational_stack is None:
            _logger.warning("世代堆栈未初始化，无法提交世代")
            return None
        
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            
            # 获取当前模型权重
            if self._orchestrator is not None and hasattr(self._orchestrator, 'model'):
                model = self._orchestrator.model
            elif self._model is not None:
                model = self._model
            else:
                return None
            
            current_weights = {k: v.detach().cpu().clone() 
                              for k, v in model.state_dict().items()}
            
            # 压入堆栈
            gen_num = self._generational_stack.push(
                weights=current_weights,
                phase=phase,
                loss=loss,
            )
            
            # 保存到文件
            registry = WeightRegistry()
            gens_dir = registry._get_generations_dir(self._generational_model_key)
            os.makedirs(gens_dir, exist_ok=True)
            
            filename = f"{self._generational_model_key}_g{gen_num}.safetensors"
            filepath = os.path.join(gens_dir, filename)
            
            try:
                from safetensors.torch import save_file
                save_file(current_weights, filepath)
            except ImportError:
                torch.save(current_weights, filepath)
            
            # 记录到配置
            registry.push_generation(
                model_key=self._generational_model_key,
                phase=phase,
                loss=loss,
                filename=filename,
            )
            
            _logger.info("世代提交成功: g%d (phase=%s, loss=%.4f)", gen_num, phase, loss)
            return gen_num
            
        except Exception as e:
            _logger.error("世代提交失败: %s", e)
            return None
