# -*- coding: utf-8 -*-
"""SIOF 真实训练验证 — JEPA 世界模型真实训练 loss 驱动 fitness（P6）"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import torch

from common.L4_1_models.world_model.models.lecun.world.model import JEPAWorldModel
from common.L4_0_engines.evolution.growth_fitness import compute_fitness, normalize_loss


def test_jepa_real_training_finite_loss():
    """真实模型 + 真实训练步骤 → loss 有限且非 NaN。"""
    model = JEPAWorldModel()
    losses = [model.train_sensory_step(torch.rand(1, 64)).get("jepa_loss") for _ in range(3)]
    assert all(l is not None and abs(l) < 1e6 for l in losses)   # 有限
    assert all(not torch.isnan(torch.tensor(l)) for l in losses)  # 非 NaN


def test_real_loss_drives_fitness():
    """真实训练 loss 经归一化后可作为 fitness 的 loss 分量。"""
    model = JEPAWorldModel()
    loss = model.train_sensory_step(torch.rand(1, 64)).get("jepa_loss")
    loss_norm = normalize_loss(loss, scale=0.001)  # 真实 loss 量级 ~1e-4
    assert loss_norm is not None and 0.0 <= loss_norm < 1.0

    fitness = compute_fitness(
        utility=0.5, loss_norm=loss_norm, params_m=0.65, budget_params_m=10.0,
        fitness_config={"utility_weight": 0.6, "loss_weight": 0.3, "structure_weight": 0.1},
    )
    assert abs(fitness) < 1e6  # fitness 有限可比较
