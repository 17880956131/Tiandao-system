# -*- coding: utf-8 -*-
"""
Gödel Agent — 自我修改模块 (Self-Update)

论文 §3: self_update 通过 monkey-patching 在运行时修改 π 和 I。
可修改目标: learning_rate, optimizer_type, loss_weight, bridge_config,
             hilbert_config, stack_strategy。
"""
from common.L3_0_base import BaseModule
import time
import types
import traceback
from typing import Dict, Any, List, Optional, Callable

import numpy as np

from common.L1_0_definitions.types.godel.agent_types import AgentSnapshot, ModificationRecord
import logging
_logger = logging.getLogger(__name__)


class GödelSelfUpdater(BaseModule):
    """
    self_update: 运行时修改 π 和 I (paper §3: monkey patching)

    可修改的目标:
      - learning_rate: 优化器学习率
      - optimizer_type: 更换优化器 (AdamW → Adam → SGD → RMSProp)
      - loss_weight: 调整各项损失的权重
      - bridge_config: 调整意识桥接参数
      - hilbert_config: 调整 Hilbert 空间演化参数
      - stack_strategy: 调整权重叠加清洗阈值
    """

    AVAILABLE_OPTIMIZERS = ["AdamW", "Adam", "SGD", "RMSprop"]

    def __init__(self, orchestrator_ref: Any = None):
        self._orch = orchestrator_ref
        self._history: List[ModificationRecord] = []
        self._utility_history: List[float] = []
        self._successful_mods = 0
        self._total_mods = 0

    def update_learning_rate(self, new_lr: float) -> Dict[str, Any]:
        """修改优化器学习率 (修改 I 的一部分)"""
        if self._orch is None or not hasattr(self._orch, "model") or self._orch.model is None:
            return {"status": "error", "reason": "no_orchestrator"}

        new_lr = max(1e-7, min(0.1, float(new_lr)))

        try:
            opt = getattr(self._orch, "_last_optimizer", None)
            if opt is None:
                import torch as _torch
                opt = _torch.optim.AdamW(self._orch.model.parameters(), lr=new_lr)
                self._orch._last_optimizer = opt
            else:
                for param_group in opt.param_groups:
                    param_group["lr"] = new_lr

            self._total_mods += 1
            record = ModificationRecord(
                step=len(self._history),
                target="learning_rate",
                old_value=f"lr={opt.param_groups[0]['lr']:.2e}",
                new_value=f"lr={new_lr:.2e}",
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            self._history.append(record)

            return {"status": "ok", "new_lr": new_lr, "message": f"学习率更新为 {new_lr:.2e}"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def swap_optimizer(self, optimizer_name: str) -> Dict[str, Any]:
        """更换优化器类型 (修改 I)"""
        if optimizer_name not in self.AVAILABLE_OPTIMIZERS:
            return {"status": "error", "reason": f"不支持的优化器: {optimizer_name}"}

        if self._orch is None or not hasattr(self._orch, "model") or self._orch.model is None:
            return {"status": "error", "reason": "no_orchestrator"}

        try:
            import torch as _torch
            current_lr = 0.0003
            old_opt = getattr(self._orch, "_last_optimizer", None)
            if old_opt is not None:
                for pg in old_opt.param_groups:
                    current_lr = pg.get("lr", current_lr)
                    break

            if optimizer_name == "AdamW":
                new_opt = _torch.optim.AdamW(self._orch.model.parameters(), lr=current_lr)
            elif optimizer_name == "Adam":
                new_opt = _torch.optim.Adam(self._orch.model.parameters(), lr=current_lr)
            elif optimizer_name == "SGD":
                new_opt = _torch.optim.SGD(self._orch.model.parameters(), lr=current_lr, momentum=0.9)
            elif optimizer_name == "RMSprop":
                new_opt = _torch.optim.RMSprop(self._orch.model.parameters(), lr=current_lr)
            else:
                new_opt = _torch.optim.AdamW(self._orch.model.parameters(), lr=current_lr)

            self._orch._last_optimizer = new_opt
            old_type = type(old_opt).__name__ if old_opt else "None"

            self._total_mods += 1
            self._history.append(ModificationRecord(
                step=len(self._history),
                target="optimizer",
                old_value=old_type,
                new_value=optimizer_name,
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ))

            return {"status": "ok", "message": f"优化器 {old_type} → {optimizer_name}"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def update_hilbert_coherence(self, coherence_factor: float) -> Dict[str, Any]:
        """调整 Hilbert 空间意识演化的相干性强度 (修改 π)"""
        if self._orch is None or not hasattr(self._orch, "H") or self._orch.H is None:
            return {"status": "error", "reason": "no_hilbert"}

        try:
            coherence_factor = max(0.0, min(5.0, float(coherence_factor)))
            if hasattr(self._orch.H, "_coherence_strength"):
                old = self._orch.H._coherence_strength
            else:
                old = 1.0
            self._orch.H._coherence_strength = coherence_factor

            self._total_mods += 1
            self._history.append(ModificationRecord(
                step=len(self._history),
                target="hilbert_coherence",
                old_value=f"{old:.3f}",
                new_value=f"{coherence_factor:.3f}",
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
            return {"status": "ok", "new_coherence": coherence_factor}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def update_stack_threshold(self, new_threshold: float) -> Dict[str, Any]:
        """调整权重叠加的修剪阈值 (修改 I)"""
        if self._orch is None or not hasattr(self._orch, "stack") or self._orch.stack is None:
            return {"status": "error", "reason": "no_stack"}

        try:
            new_threshold = max(0.0005, min(0.1, float(new_threshold)))
            old_threshold = getattr(self._orch.stack, "_prune_threshold", 0.003)
            self._orch.stack._prune_threshold = new_threshold

            self._total_mods += 1
            self._history.append(ModificationRecord(
                step=len(self._history),
                target="stack_threshold",
                old_value=f"{old_threshold:.4f}",
                new_value=f"{new_threshold:.4f}",
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
            return {"status": "ok", "new_threshold": new_threshold}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def update_bridge_strength(self, strength: float) -> Dict[str, Any]:
        """调整 TrainableConsciousnessBridge 的注入强度 (修改 π)"""
        if self._orch is None or not hasattr(self._orch, "bridge") or self._orch.bridge is None:
            return {"status": "error", "reason": "no_bridge"}

        try:
            strength = max(0.0, min(2.0, float(strength)))
            old = getattr(self._orch.bridge, "_injection_strength", 1.0)
            self._orch.bridge._injection_strength = strength

            self._total_mods += 1
            self._history.append(ModificationRecord(
                step=len(self._history),
                target="bridge_strength",
                old_value=f"{old:.3f}",
                new_value=f"{strength:.3f}",
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
            return {"status": "ok", "new_strength": strength}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def update_vision_loss_weight(self, weight: float) -> Dict[str, Any]:
        """调整视觉自监督损失权重 (修改 I)"""
        if self._orch is None or not hasattr(self._orch, "vision_model") or self._orch.vision_model is None:
            return {"status": "error", "reason": "no_vision_model"}

        try:
            weight = max(0.0, min(5.0, float(weight)))
            old = getattr(self._orch.vision_model, "_recon_loss_weight", 1.0)
            self._orch.vision_model._recon_loss_weight = weight

            self._total_mods += 1
            self._history.append(ModificationRecord(
                step=len(self._history),
                target="vision_loss_weight",
                old_value=f"{old:.3f}",
                new_value=f"{weight:.3f}",
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
            return {"status": "ok", "new_weight": weight}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def patch_model_forward(self, new_hidden_modifier: Callable) -> Dict[str, Any]:
        """
        运行时修改前向传播逻辑 (真正的 monkey-patch)
        new_hidden_modifier(hidden) -> modified_hidden  将插入到 forward 中间

        警告: 这是高级功能，只有在深思熟虑后才使用
        """
        if self._orch is None or not hasattr(self._orch, "model") or self._orch.model is None:
            return {"status": "error", "reason": "no_model"}

        try:
            model = self._orch.model
            original_forward = model.forward

            def patched_forward(self_m, x, sensory_context=None, audio_context=None, return_hidden=False):
                result = original_forward(x, sensory_context=sensory_context,
                                          audio_context=audio_context, return_hidden=True)
                if isinstance(result, tuple) and len(result) == 2:
                    logits, hidden = result
                    try:
                        hidden = new_hidden_modifier(hidden)
                    except Exception as e:
                        _logger.warning("patched_forward 执行失败: %s", e)
                    if return_hidden:
                        return logits, hidden
                    return logits
                return result

            import functools
            model.forward = types.MethodType(patched_forward, model)

            self._total_mods += 1
            self._history.append(ModificationRecord(
                step=len(self._history),
                target="forward_patch",
                old_value="original_forward",
                new_value="patched_with_modifier",
                utility_before=self._compute_utility(),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            ))
            return {"status": "ok", "message": "已monkey-patch前向传播"}
        except Exception as e:
            return {"status": "error", "reason": str(e)}

    def _compute_utility(self) -> float:
        """
        综合效用函数 (paper's U(E, π)):
        - 低损失 (+)
        - 高熵 (+)
        - 稳定Born分布 (+)
        - 权重健康 (+)

        返回: 0-100 的分数 (越高越好)
        """
        score = 50.0

        if self._orch is None:
            return score

        if hasattr(self._orch, "replay") and self._orch.replay is not None:
            recent = getattr(self._orch.replay, "_recent_losses", [])
            if len(recent) >= 2:
                avg_old = np.mean(recent[:len(recent)//2])
                avg_new = np.mean(recent[len(recent)//2:])
                if avg_new < avg_old:
                    improvement = (avg_old - avg_new) / max(abs(avg_old), 1e-6)
                    score += min(25.0, improvement * 100)
                else:
                    score -= min(15.0, (avg_new - avg_old) / max(abs(avg_old), 1e-6) * 50)

                current_loss = recent[-1] if recent else 100.0
                if current_loss < 1.0:
                    score += 10.0
                elif current_loss > 10.0:
                    score -= 10.0

        if hasattr(self._orch, "H") and self._orch.H is not None:
            try:
                entropy = float(self._orch.H.entropy())
                if entropy > 1.5:
                    score += 10.0
                elif entropy > 0.5:
                    score += 5.0
                elif entropy < 0.1:
                    score -= 15.0
            except Exception as e:
                _logger.warning("_compute_utility 执行失败: %s", e)

        inspector = getattr(self._orch, "_godel_inspector", None)
        if inspector is not None:
            try:
                wstats = inspector.inspect_weights()
                hs = wstats.get("health_score", 50.0)
                score += (hs - 50.0) * 0.1
            except Exception as e:
                _logger.warning("_compute_utility 执行失败: %s", e)

        return max(0.0, min(100.0, score))

    def get_modification_history(self) -> List[Dict[str, Any]]:
        return [{
            "step": m.step,
            "target": m.target,
            "old": m.old_value,
            "new": m.new_value,
            "utility_before": m.utility_before,
            "utility_after": m.utility_after,
            "reverted": m.reverted,
            "timestamp": m.timestamp,
        } for m in self._history]

    def stats(self) -> Dict[str, Any]:
        return {
            "total_modifications": self._total_mods,
            "successful_modifications": self._successful_mods,
            "history_length": len(self._history),
            "target_breakdown": {
                t: sum(1 for m in self._history if m.target == t)
                for t in set(m.target for m in self._history)
            },
        }
