# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""
天道神经 — 小脑（Cerebellum）
================================================
前向预测 + 时序协调

提取自 brain_core.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L4_1_models/neural/brain_core.py 行 872-1072
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple

from common.L4_1_models.neural.cerebellum_predictor_trainable_mixin import CerebellumPredictorTrainableMixin
from common.L4_1_models.neural.cerebellum_granule_expansion_patch import (
    extend_cerebellum_with_granule,
    get_granule_activity,
)
import logging
_logger = logging.getLogger(__name__)

# 5. 小脑 (Cerebellum) — 前向预测 + 时序协调
# ===========================================================================
class Cerebellum(CerebellumPredictorTrainableMixin, nn.Module):
    """
    小脑: "内部预测模型"的核心。

    生物学依据:
      - Marr-Albus 模型: 小脑皮层做"监督学习式"时序预测
      - 蒲肯野细胞 (Purkinje) 接收约 20 万个平行纤维输入
      - 下橄榄核 (Inferior Olive) 提供"误差教学信号" (攀爬纤维)
      - 关键功能: (1) 运动协调 (2) 认知时序预测

    在本系统中的作用:
      - 输入: 当前 hidden state (概念权重向量)
      - 预测: 下一个 timestep 的概念权重
      - 误差: prediction_error → 作为"小脑教学信号"反哺皮层
    """

    _tiandao_meta = {
        "name": "cerebellum_predictor",
        "brain_region": "cerebellum",
        "brain_function": "小脑 — 时序预测与运动协调",
        "capabilities": ["timing_prediction", "motor_coordination"],
        "call_site": "aux_post",
        "call_method": "forward",
        "call_interval": 3,
        "priority": 65,
        "pyramid_direction": "up",
        "target_system": "motor_system",
    }

    def __init__(self, state_dim: int = 64, memory_depth: int = 4):
        super().__init__()
        self.state_dim = state_dim
        self.memory_depth = memory_depth

        # --- 小脑"预测网络" (模拟蒲肯野细胞) ---
        # 输入: 过去 memory_depth 个状态
        # 输出: 下一个状态的预测
        self.predictor = nn.Sequential(
            nn.Linear(state_dim * memory_depth, 128),
            nn.Tanh(),
            nn.Linear(128, state_dim),
            nn.Tanh(),
        )

        # --- 时序误差累积 (模拟下橄榄核教学信号) ---
        self.error_history: List[float] = []

        # --- 状态缓存 (用于时序预测) ---
        self.state_buffer: List[np.ndarray] = []
        self._t = 0
        self._init_cerebellum_predictor_trainable()

        # [P566] 小脑扩展再编码稀疏竞争机制接入
        # GranuleExpansionLayer 前置扩展（apply_to_predictor=false 时零回归）
        extend_cerebellum_with_granule(self)

    # ------------------------------------------------------------------
    def forward(
        self,
        current_state: np.ndarray,
        do_predict: bool = True,
    ) -> Dict[str, Any]:
        """
        小脑前向预测。
        输入: 当前状态 (任意长度，会被裁剪/填充到 state_dim)
        返回: {'prediction': 下一状态预测, 'prediction_error': 与实际的偏差,
               'correction_signal': 给皮层的修正信号}
        """
        self._t += 1

        # --- 对齐维度 ---
        s = np.asarray(current_state, dtype=np.float32).flatten()
        if len(s) < self.state_dim:
            s = np.pad(s, (0, self.state_dim - len(s)))
        s = s[: self.state_dim]

        # --- 保存到缓存 ---
        self.state_buffer.append(s.copy())
        if len(self.state_buffer) > self.memory_depth:
            self.state_buffer.pop(0)

        # --- 预测: 需要 memory_depth+1 个状态才有真值对比 ---
        prediction = s.copy()
        error = 0.0
        correction = np.zeros(self.state_dim, dtype=np.float32)

        if do_predict and len(self.state_buffer) >= self.memory_depth:
            # 拼接过去 memory_depth 个状态作为输入
            stacked = np.concatenate(self.state_buffer[-self.memory_depth:])
            stacked_t = torch.tensor(stacked, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                pred = self.predictor(stacked_t).squeeze().numpy()
            prediction = pred

            # --- 预测误差 = 预测 vs 实际 (下一状态) ---
            # 这里用"下一状态"作为实际值，但当前没有"下一状态"
            # 退而求其次: 预测误差 = 预测 vs 实际 (用当前作为替代的话误差会被低估)
            # 更好的方式: 对比上一次预测 vs 当前实际
            if self._t > 1 and len(self.state_buffer) >= 2:
                actual = self.state_buffer[-1]
                prev_pred = getattr(self, "_last_prediction", actual)
                error = float(np.mean((prev_pred - actual) ** 2))
                # 修正信号 = 误差梯度方向
                correction = (actual - prev_pred) * 0.1

            self._last_prediction = prediction
            self.error_history.append(error)
            if len(self.error_history) > 50:
                self.error_history.pop(0)

        return {
            "prediction": prediction,
            "prediction_error": error,
            "correction_signal": correction,
            "avg_error_10": (
                float(np.mean(self.error_history[-10:]))
                if self.error_history
                else 0.0
            ),
            # [P566 L5] 暴露扩展层活跃度统计供监控消费
            "granule_activity": get_granule_activity(self),
        }

    # ------------------------------------------------------------------
    def get_timing_quality(self) -> float:
        """时序预测质量 (0~1，越高越好)"""
        if not self.error_history:
            return 0.5
        avg_e = float(np.mean(self.error_history[-10:]))
        return float(1.0 / (1.0 + avg_e * 10.0))

    # ------------------------------------------------------------------
    # 标准训练接口
    # ------------------------------------------------------------------
    def train_step(self, x, target=None, optimizer=None):
        """[P255] 兼容双签名：dict(batch, global_step) 走统一图契约（train_step_unified）；
        tensor 走旧感官接口（train_sensory_step）"""
        if isinstance(x, dict):
            return self.train_step_unified(x, target if target is not None else 0)
        if optimizer is not None:
            optimizer.zero_grad()
        result = self.train_sensory_step(x)
        if optimizer is not None:
            optimizer.step()
        return result
    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[torch.Tensor] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        x = sensory.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B = x.shape[0]
        # 生成正确维度的输入 (state_dim * memory_depth)
        in_dim = self.state_dim * self.memory_depth
        input_seq = torch.randn(B, in_dim, device=x.device) * 0.5
        if sensory.shape[-1] >= in_dim:
            input_seq = input_seq + sensory[:, :in_dim] * 0.3
        elif sensory.shape[-1] > 0:
            input_seq[:, :sensory.shape[-1]] = input_seq[:, :sensory.shape[-1]] + sensory * 0.3
        pred = self.predictor(input_seq)
        # 自监督目标：使用输入的第一部分作为预测目标
        target = input_seq[:, :self.state_dim].detach() * 0.9 + torch.randn(B, self.state_dim, device=x.device) * 0.05
        loss = nn.functional.mse_loss(pred, target) * 0.01
        loss.backward()
        return {'recon_loss': float(loss.item()), 'pipeline': 'cerebellum'}


# ===========================================================================
# 便捷函数: 创建完整的皮层下环路
# ===========================================================================
    # P179 标准TrainableComponent接口
    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
    def get_component_name(self):
        return "cerebellum_predictor"
    def get_train_config(self):
        """[P368] TrainableComponent 接口：返回当前训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        if not hasattr(self, '_train_config') or self._train_config is None:
            try:
                self._train_config = self.get_default_train_config()
            except Exception as e:
                _logger.warning("get_train_config 执行失败: %s", e)
                self._train_config = ComponentTrainConfig(name=getattr(self, 'get_component_name', lambda: 'unknown')())
        return self._train_config


    def is_trainable(self):
        return True
    def train_step(self, batch, global_step):
        """[P254] 统一图契约训练步（转发 Mixin train_step_unified；
        旧实现/键不匹配被 L8 跳过，已对齐为 TrainStepResult）"""
        return self.train_step_unified(batch, global_step)

# [P566 v1.1] 删除 dead code create_subcortical_loop / count_subcortical_params
# 原因：引用未导入的 Thalamus/BasalGanglia/HippocampusConsolidator/
# DopamineRewardSystem 四个类，被调用立即 NameError；0 外部调用方
# 装配回归：cerebellum_predictor 走 component_predictor yaml 段独立登记，
# 不再依赖皮层下环路工厂模式