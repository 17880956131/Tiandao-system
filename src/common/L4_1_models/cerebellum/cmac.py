# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
小脑 CMAC 控制器 — 时序误差在线修正

算法: CMAC (Cerebellar Model Articulation Controller, Albus 1975)
  - 颗粒细胞分块: 输入→哈希→权重索引
  - 并行纤维加权求和: 多块权重平均
  - 攀爬纤维教学信号: 预测误差 → LMS 更新
  - 浦肯野细胞输出: 修正后的信号

基类: BaseCerebellumController (L3_0_base.base.cerebellum)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Any, Dict, Optional, Tuple, List

from common.L3_0_base.base.cerebellum.controller import (
    BaseCerebellumController, PredictionResult,
)
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("CerebellumCMACController")


def _hash_state(state: np.ndarray, seed: int) -> int:
    """确定性哈希: 状态向量 → 整数"""
    h = seed
    for i, v in enumerate(state):
        h = ((h * 31) + int(v * 1000 + i * 7)) % (2**31)
    return h % 256


from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult


class CerebellumCMACController(BaseTrainableComponent, BaseCerebellumController):
    """小脑 CMAC 控制器 — LMS 在线修正

    参数:
        input_dim: 输入维度（默认 64）
        output_dim: 输出维度（默认 64）
        learning_rate: LMS 学习率（默认 0.01）
        tile_count: 颗粒细胞分块数（默认 32）
        weight_count: 浦肯野细胞权重数（默认 256）
    """

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        return [
            {
                'name': 'input_encoder',
                'type': 'Linear',
                'args': {'in_features': '${input_dim}', 'out_features': 128}
            },
            {
                'name': 'hidden_layer',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': 128}
            },
            {
                'name': 'output_head',
                'type': 'Linear',
                'args': {'in_features': 128, 'out_features': '${output_dim}'}
            },
        ]

    def __init__(self, name: str = "CerebellumCMACController",
                 input_dim: int = 64,
                 output_dim: int = 64,
                 learning_rate: float = 0.01,
                 tile_count: int = 32,
                 weight_count: int = 256,
                 efference_copy_enabled: bool = False,
                 efference_copy_eps: float = 1e-6,
                 layer_config: Optional[List[Dict[str, Any]]] = None,
                 **kwargs):
        BaseTrainableComponent.__init__(self)
        config = {
            "input_dim": input_dim,
            "output_dim": output_dim,
            "learning_rate": learning_rate,
            "tile_count": tile_count,
            "weight_count": weight_count,
            "efference_copy_enabled": efference_copy_enabled,
            "efference_copy_eps": efference_copy_eps,
        }
        BaseCerebellumController.__init__(self, name=name, config=config)

        # CMAC 权重表 — 浦肯野细胞突触权重 (nn.Parameter 可训练)
        self._cmac_weights = nn.Parameter(
            torch.zeros(weight_count, output_dim, dtype=torch.float32)
        )

        # 跟踪已使用的权重索引
        self._used_indices: set = set()

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")
        context = {
            'input_dim': input_dim,
            'output_dim': output_dim,
        }
        ModuleBuilder.build_layers(self, layer_config, context=context)

        logger.info("小脑CMAC初始化: in=%d out=%d tiles=%d weights=%d",
                  input_dim, output_dim, tile_count, weight_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """可微前向传播：PyTorch编码 + CMAC权重融合

        两路融合:
          1. 神经网络通路: input_encoder → hidden_layer → output_head
          2. CMAC通路: 哈希索引 → 权重查表 → 加权求和
          融合: gate * nn_output + (1-gate) * cmac_output
        """
        squeeze = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze = True
        batch_size = x.size(0)

        h = torch.relu(self.input_encoder(x))
        h = torch.relu(self.hidden_layer(h))
        nn_output = self.output_head(h)

        # CMAC通路 (可微)
        x_flat = x.view(batch_size, -1)
        cmac_outputs = []
        for b in range(batch_size):
            state_np = x_flat[b].detach().cpu().numpy()
            indices = self._hash_to_indices(state_np)
            if indices:
                idx_tensor = torch.tensor(indices, dtype=torch.long,
                                          device=self._cmac_weights.device)
                cmac_vals = self._cmac_weights[idx_tensor]
                cmac_out = cmac_vals.mean(dim=0)
            else:
                cmac_out = torch.zeros(self._output_dim,
                                       device=self._cmac_weights.device)
            cmac_outputs.append(cmac_out)
        cmac_output = torch.stack(cmac_outputs)

        # 门控融合
        gate = torch.sigmoid(torch.mean(h, dim=-1, keepdim=True))
        output = gate * nn_output + (1.0 - gate) * cmac_output

        return output.squeeze(0) if squeeze else output

    def train_step_legacy(self, state: torch.Tensor, target: torch.Tensor,
                          optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:

        import warnings as _w; _w.warn(f"[P360] train_step_legacy() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """[P240] 旧式训练步（已由 CmacTrainableComponentMixin.train_step 取代；
        协议名 train_step 让给 P145 标准接口）。前向传播 → 损失 → 反向传播 → 参数更新

        Args:
            state: 状态向量 (input_dim,) 或 (B, input_dim)
            target: 目标输出 (output_dim,) 或 (B, output_dim)
            optimizer: 优化器实例

        Returns:
            dict: loss, predicted, cmac_weight_norm
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)

        predicted = self.forward(state)
        if predicted.dim() == 1:
            predicted = predicted.unsqueeze(0)

        # MSE 回归损失
        loss = nn.functional.mse_loss(predicted, target)

        # CMAC 权重正则
        cmac_reg = 1e-4 * torch.norm(self._cmac_weights)
        total_loss = loss + cmac_reg

        # P204: backward 只在 optimizer 提供时执行（支持联合训练统一 backward）
        if optimizer is not None:
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        with torch.no_grad():
            w_norm = torch.norm(self._cmac_weights).item()

        return {
            'loss': total_loss,  # P204: 返回 tensor loss，支持联合训练梯度连接
            'predicted': predicted.detach().squeeze(0),
            'cmac_weight_norm': w_norm,
        }

    # ═══════════════════════════════════════════
    # 抽象方法实现
    # ═══════════════════════════════════════════

    def _forward(self, state: np.ndarray) -> np.ndarray:
        """前向预测 — CMAC 哈希+加权求和 (使用可训练权重)"""
        indices = self._hash_to_indices(state)

        if not indices:
            return np.zeros(self._output_dim, dtype=np.float32)

        self._used_indices = set(indices)
        with torch.no_grad():
            idx_tensor = torch.tensor(indices, dtype=torch.long,
                                      device=self._cmac_weights.device)
            predicted = self._cmac_weights[idx_tensor].mean(dim=0).cpu().numpy()

        return predicted.astype(np.float32)

    def _correct(self, target: np.ndarray,
                 predicted: np.ndarray) -> np.ndarray:
        """误差修正 — 攀爬纤维教学信号

        误差 = 目标 - 预测
        修正 = 预测 + 误差 × confidence（部分修正，不全量替换）
        """
        error = target - predicted
        error_norm = float(np.linalg.norm(error))
        if error_norm < 1e-6:
            return predicted.copy()

        # 置信度：误差小 → 高置信（小修正），误差大 → 低置信（大步长修正）
        confidence = 0.3 + 0.7 * (1.0 - min(1.0, error_norm / 10.0))

        # 修正信号 = 当前预测 + 部分误差
        corrected = predicted + error * (1.0 - confidence)

        return corrected.astype(np.float32)

    def _learn(self, state: np.ndarray, target: np.ndarray,
               actual: np.ndarray):
        """在线学习 — LMS 更新浦肯野细胞权重 (通过梯度回传)

        规则: Δw = η × (target - actual) / tile_count

        注：现在通过 train_step 的反向传播更新 _cmac_weights，
            此处仅保留兼容性接口。
        """
        indices = self._hash_to_indices(state)
        if not indices:
            return

        error = target - actual
        with torch.no_grad():
            delta = torch.tensor(self._learning_rate * error / len(indices),
                                 dtype=torch.float32,
                                 device=self._cmac_weights.device)
            for idx in indices:
                self._cmac_weights[idx] += delta

            # 权重限制：防发散
            w_norm = torch.norm(self._cmac_weights, dim=1)
            clip_mask = w_norm > 5.0
            if clip_mask.any():
                self._cmac_weights[clip_mask] *= (5.0 / (w_norm[clip_mask].unsqueeze(1) + 1e-8))

    # ═══════════════════════════════════════════
    # 内部辅助
    # ═══════════════════════════════════════════

    def _hash_to_indices(self, state: np.ndarray) -> list:
        """状态 → 哈希 → 权重索引列表"""
        indices = []
        for tile_seed in range(self._tile_count):
            idx = _hash_state(state, tile_seed) % self._weight_count
            indices.append(idx)
        return indices

    def _initialize(self):
        import torch
        if hasattr(self, '_cmac_weights'):
            nn.init.xavier_uniform_(self._cmac_weights)
        if hasattr(self, '_used_indices'):
            self._used_indices.clear()
        logger.debug("CMAC 权重与索引已重置")

    def predict_inverse(self, target: np.ndarray,
                        current_state: np.ndarray) -> np.ndarray:
        """逆向映射：给定目标输出 → 预测需要的输入

        用于动作规划：我希望手指移动到(X,Y)，需要发送什么运动命令？
        简单实现：多次尝试不同的状态扰动，选预测最接近目标的

        Args:
            target: 期望的输出
            current_state: 当前状态（起点）

        Returns:
            预测的最优输入状态
        """
        best_state = current_state.copy()
        best_error = float('inf')

        for _ in range(10):
            delta = np.random.randn(self._input_dim).astype(np.float32) * 0.1
            candidate = current_state + delta
            pred = self._forward(candidate)
            error = float(np.linalg.norm(target - pred))
            if error < best_error:
                best_error = error
                best_state = candidate

        return best_state

    # ==================================================================
    # P179 标准TrainableComponent接口适配
    # ==================================================================

    def get_trainable_params(self):
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "cerebellum_cmac"

    def is_trainable(self) -> bool:
        """是否可训练"""
        return True

    # ── [P372] 标准 TrainableComponent 接口（从 BaseTrainableComponent 继承）──
    def get_component_name(self) -> str:
        """获取组件名称"""
        return "cerebellum_cmac"

    def train_step(self, batch: dict, global_step: int):
        """[P370] 标准 train_step 适配器，包装 train_step_standard 的 tuple 返回值"""
        result = self.train_step_standard(batch, global_step)
        # train_step_standard 返回 (loss, metrics) tuple，包装成 TrainStepResult
        if isinstance(result, tuple) and len(result) == 2:
            loss, metrics = result
            from common.L1_0_definitions.trainer_types import TrainStepResult
            return TrainStepResult(
                loss=loss,
                metrics=metrics,
                auxiliary_losses={},
            )
        return result

    def train_step_standard(self, batch: dict, global_step: int):
        """标准训练步接口适配

        Args:
            batch: 包含state和target的字典
            global_step: 全局步数

        Returns:
            loss和metrics
        """
        import torch
        state = batch.get("state") if batch.get("state") is not None else batch.get("input")
        target = batch.get("target") if batch.get("target") is not None else batch.get("output")
        if state is None or target is None:
            return torch.tensor(0.0, requires_grad=True), {"status": "no_input"}
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if target.dim() == 1:
            target = target.unsqueeze(0)
        # 前向传播
        output = self.forward(state)
        # 维度对齐：output 与 target 可能在最后一维不同，截取到较小维度
        if output.size(-1) != target.size(-1):
            min_dim = min(output.size(-1), target.size(-1))
            output = output[..., :min_dim]
            target = target[..., :min_dim]
        loss = torch.nn.functional.mse_loss(output, target.detach())
        return loss, {"cerebellum_loss": loss.item()}
