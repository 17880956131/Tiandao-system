# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
统一神经网络 — 可配置的积木式神经网络 (PyTorch真可训练版)

将视觉/听觉/触觉编码器输出作为子模块组装，
forward 遍历所有已注册的感知模块，逐个前向传播，拼接输出。
并通过 projection + fusion 实现真正的反向传播。

对应人脑：联合皮层（颞顶联合区 + 额顶网络）
—— 跨模态感知信号的统一汇聚与特征拼接

关键改造 [2026-07-23]:
  - 继承 nn.Module + BaseModule (多继承), 既保留原有 API 又获得真训练能力
  - 子模块用 nn.ModuleDict 注册, 梯度可回传
  - 每个子模态输出经过可学习 nn.Linear 投影到统一维度
  - 添加 nn.Linear 融合层用于整合多模态特征
  - 添加可学习融合权重 (LogSoftmax) 替代硬编码 concat
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base import BaseModule
_logger = logging.getLogger(__name__)


class UnifiedNeuralNetwork(BaseModule, nn.Module):
    """
    统一神经网络：可配置的积木式感知模块组装器 (真可训练版)。

    设计理念：
        - 视觉/听觉/触觉编码器作为独立的 sensory_module 注册
        - 子模块用 nn.ModuleDict 包装, PyTorch 可识别
        - 每个模态输出经过可学习 nn.Linear 投影到统一维度
        - forward 遍历所有子模块执行前向传播, 梯度贯通
        - 输出经过可学习融合层整合, 供给下游认知矩阵

    用法:
        net = UnifiedNeuralNetwork(unified_dim=128)
        net.add_sensory_module("vision", vision_encoder)
        net.add_sensory_module("audio", audio_encoder)
        output = net.forward({"vision": image_tensor, "audio": audio_tensor})
        loss = criterion(output["fused"], target)
        loss.backward()  # 梯度可回传到所有注册的子模块
    """

    def __init__(self, name: str = "unified_neural_network",
                 config: Dict[str, Any] = None,
                 unified_dim: int = 128):
        # nn.Module 必须先初始化 (Python MRO 顺序)
        nn.Module.__init__(self)
        BaseModule.__init__(self, name=name, config=config)

        self._unified_dim = unified_dim

        # 用 nn.ModuleDict 包装子模块, 让 PyTorch 识别为子模块
        self.sensory_modules = nn.ModuleDict()
        self._module_input_dims: Dict[str, int] = {}

        # 为每个已注册子模块动态创建投影层 (懒加载)
        self._projections = nn.ModuleDict()

        # 融合层: 将所有模态特征融合为统一表征
        self.fusion = nn.Sequential(
            nn.Linear(unified_dim, unified_dim * 2),
            nn.GELU(),
            nn.Linear(unified_dim * 2, unified_dim),
        )

        # 模态注意力权重 (LogSoftmax 可微, 替代硬编码 concat)
        self.modality_logits = nn.ParameterDict()

        # 状态
        self._forward_count: int = 0

    def add_sensory_module(self, name: str, module: Any, input_dim: Optional[int] = None) -> None:
        """注册一个感知子模块。

        Args:
            name: 模块名称（如 "vision", "audio", "touch"）
            module: 感知编码器实例（需实现 __call__ 或 forward）
            input_dim: 该模块输出维度 (None 时懒推断)
        """
        # 包装到 ModuleDict 以便被 PyTorch 识别
        self.sensory_modules[name] = module
        if input_dim is not None:
            self._ensure_projection(name, input_dim)

    def _ensure_projection(self, name: str, input_dim: int) -> None:
        """懒加载创建子模态的投影层"""
        if name in self._projections:
            # 已存在, 仅在维度变化时重建
            existing = self._projections[name]
            if isinstance(existing, nn.Linear) and existing.in_features == input_dim:
                return
        self._projections[name] = nn.Linear(input_dim, self._unified_dim)
        self._module_input_dims[name] = input_dim
        # 初始化模态注意力权重
        if name not in self.modality_logits:
            self.modality_logits[name] = nn.Parameter(torch.zeros(1))

    def remove_sensory_module(self, name: str) -> Optional[Any]:
        """移除并返回指定感知子模块。若不存在则返回 None。"""
        mod = self.sensory_modules.pop(name, None)
        self._projections.pop(name, None)
        self._module_input_dims.pop(name, None)
        # 注意: nn.ParameterDict 不支持 pop, 需要重新创建
        if name in self.modality_logits:
            new_dict = nn.ParameterDict()
            for k, v in self.modality_logits.items():
                if k != name:
                    new_dict[k] = v
            self.modality_logits = new_dict
        return mod

    def _infer_output_dim(self, out: torch.Tensor) -> int:
        """从张量推断输出维度"""
        if isinstance(out, torch.Tensor):
            return out.numel() // max(1, out.shape[0]) if out.dim() > 1 else out.numel()
        elif isinstance(out, dict):
            for k in ("output", "features", "embedding"):
                if k in out and isinstance(out[k], torch.Tensor):
                    t = out[k]
                    return t.numel() // max(1, t.shape[0]) if t.dim() > 1 else t.numel()
        return self._unified_dim

    def forward(self, sensory_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """遍历所有已注册的感知模块，逐个前向传播，拼接+融合输出。

        Args:
            sensory_inputs: 键为模块名称，值为对应输入张量的字典

        Returns:
            包含 'concatenated' / 'fused' / 'individual' / 'modality_weights' 的字典
        """
        outputs: List[torch.Tensor] = []
        projected: List[torch.Tensor] = []
        individual: Dict[str, Any] = {}

        for name, module in self.sensory_modules.items():
            inp = sensory_inputs.get(name)
            if inp is None:
                continue
            out = module(inp) if callable(module) else inp
            individual[name] = out

            tensor_out: Optional[torch.Tensor] = None
            if isinstance(out, torch.Tensor):
                tensor_out = out
            elif isinstance(out, dict):
                for k in ("output", "features", "embedding"):
                    if k in out and isinstance(out[k], torch.Tensor):
                        tensor_out = out[k]
                        break

            if tensor_out is None:
                continue

            # 原始输出
            outputs.append(tensor_out)

            # 投影到统一维度
            if tensor_out.dim() >= 2:
                flat = tensor_out.flatten(1)
            else:
                flat = tensor_out.reshape(1, -1)
            if flat.size(-1) != self._unified_dim:
                # 懒创建/重建投影层
                if name not in self._projections or \
                   self._projections[name].in_features != flat.size(-1):
                    self._ensure_projection(name, flat.size(-1))
                flat = self._projections[name](flat)
            elif name not in self._projections:
                # 已经是统一维度, 创建一个恒等投影占位 (避免缺失)
                self._ensure_projection(name, self._unified_dim)
                with torch.no_grad():
                    self._projections[name].weight.copy_(torch.eye(self._unified_dim))
                    self._projections[name].bias.zero_()
                flat = self._projections[name](flat)
            else:
                flat = self._projections[name](flat)

            projected.append(flat)

        if not outputs:
            empty = torch.zeros(0, self._unified_dim)
            return {
                "concatenated": empty,
                "fused": empty,
                "individual": individual,
                "modality_weights": {},
            }

        concatenated = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)

        # 模态注意力权重 (LogSoftmax)
        if projected:
            stacked = torch.stack(projected, dim=1)  # [B, M, D]
            if self.modality_logits:
                logits = torch.stack([self.modality_logits[n] for n in self.sensory_modules.keys()
                                      if n in [p for p in self.modality_logits.keys()]], dim=0)
                # 仅取实际有输入的模态对应的 logits
                active_names = [n for n in self.sensory_modules.keys() if n in individual]
                if active_names:
                    active_logits = torch.stack(
                        [self.modality_logits[n].squeeze() for n in active_names], dim=0)
                    weights = F.softmax(active_logits, dim=0)
                    # 加权融合
                    fused_input = (stacked * weights.view(1, -1, 1)).sum(dim=1)
                else:
                    fused_input = stacked.mean(dim=1)
            else:
                fused_input = stacked.mean(dim=1)

            fused = self.fusion(fused_input)
        else:
            fused = torch.zeros(0, self._unified_dim)

        # 记录注意力权重用于返回
        modality_weights = {}
        if self.modality_logits:
            for n, p in self.modality_logits.items():
                modality_weights[n] = float(p.detach().item())

        self._forward_count += 1

        return {
            "concatenated": concatenated,
            "fused": fused,
            "individual": individual,
            "modality_weights": modality_weights,
        }

    def parameters_count(self) -> Dict[str, int]:
        """统计可训练参数 (用于自检)"""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        per_module = {
            name: sum(p.numel() for p in mod.parameters() if p.requires_grad)
            for name, mod in self.sensory_modules.items()
            if isinstance(mod, nn.Module)
        }
        return {
            "total_trainable": total,
            "per_submodule": per_module,
            "projection_params": sum(p.numel() for p in self._projections.parameters() if p.requires_grad),
            "fusion_params": sum(p.numel() for p in self.fusion.parameters() if p.requires_grad),
        }

    def list_modules(self) -> List[str]:
        """返回当前已注册的感知模块名称列表。"""
        return list(self.sensory_modules.keys())

    def get_metrics(self) -> Dict[str, Any]:
        try:
            base = super().get_metrics()
        except Exception as e:
            _logger.warning("get_metrics 执行失败: %s", e)
            base = {"name": self.name}
        base["sensory_modules"] = len(self.sensory_modules)
        base["module_names"] = self.list_modules()
        base["forward_count"] = self._forward_count
        base["trainable_params"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return base


# Legacy 别名: 保留旧导入路径
UnifiedNeuralNetworkLegacy = UnifiedNeuralNetwork


# =============================================================================
# 单元自检
# =============================================================================
def _selftest_unified_neural_network():
    """模块加载时验证可训练性"""
    try:
        net = UnifiedNeuralNetwork(unified_dim=32)

        # 注册 2 个简单子模块
        from common.L4_0_engines.cognitive.encoding.tiny_encoder import TinyEncoder

        vision = TinyEncoder(8)
        audio = TinyEncoder(4)
        net.add_sensory_module("vision", vision, input_dim=8)
        net.add_sensory_module("audio", audio, input_dim=4)

        # 前向
        out = net.forward({
            "vision": torch.randn(2, 8),
            "audio": torch.randn(2, 4),
        })
        assert "fused" in out
        assert out["fused"].shape == (2, 32)
        assert out["fused"].requires_grad, "fused 输出必须可微"

        # 反向传播
        loss = out["fused"].pow(2).mean()
        loss.backward()

        assert vision.fc1.weight.grad is not None, "vision 梯度必须存在"
        assert audio.fc1.weight.grad is not None, "audio 梯度必须存在"
        assert net.fusion[0].weight.grad is not None, "fusion 梯度必须存在"

        # 参数统计
        stats = net.parameters_count()
        assert stats["total_trainable"] > 0

        import logging as _lg
        _lg.getLogger("UnifiedNeuralNetwork").info(
            "[UnifiedNeuralNetwork] 自检通过: 总参数=%d, 融合=%d",
            stats["total_trainable"], stats["fusion_params"])
        return True
    except Exception as e:
        import logging as _lg
        _lg.getLogger("UnifiedNeuralNetwork").warning(
            "[UnifiedNeuralNetwork] 自检失败: %s", e)
        return False


try:
    _selftest_unified_neural_network()
except Exception as e:
    _logger.warning("unified_neural_network 执行失败: %s", e)
