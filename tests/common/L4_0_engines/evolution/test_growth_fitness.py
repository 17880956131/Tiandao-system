# -*- coding: utf-8 -*-
"""SIOF fitness 混合函数 — 效用+loss混合判据（P3）"""
import sys
import os

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import pytest

from common.L4_0_engines.evolution.growth_fitness import (
    compute_fitness, region_fitness, normalize_loss,
)

FC = {"utility_weight": 0.6, "loss_weight": 0.3, "structure_weight": 0.1, "loss_scale": 1.0}


def test_compute_fitness_best():
    # utility=1, loss=0, params=0 → 0.6
    assert compute_fitness(1.0, 0.0, 0.0, 10.0, FC) == pytest.approx(0.6)


def test_compute_fitness_worst():
    # utility=0, loss=1, params=budget → -0.4
    assert compute_fitness(0.0, 1.0, 10.0, 10.0, FC) == pytest.approx(-0.4)


def test_compute_fitness_missing_signals_neutral():
    # utility=None→0.5, loss=None→0.5, params/budget=0.5
    # 0.6*0.5 + 0.3*(-0.5) + 0.1*(-0.5) = 0.10
    assert compute_fitness(None, None, 5.0, 10.0, FC) == pytest.approx(0.10)


def test_normalize_loss_monotonic():
    assert normalize_loss(0.0, scale=1.0) == pytest.approx(0.0)
    assert normalize_loss(1.0, scale=1.0) == pytest.approx(0.5)
    assert normalize_loss(9.0, scale=1.0) == pytest.approx(0.9)
    assert normalize_loss(None, scale=1.0) is None
    assert normalize_loss(-5.0, scale=1.0) == pytest.approx(0.0)  # 负数钳 0


def test_region_fitness_uses_utility():
    from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
    UtilitySignal.reset_instance()
    UtilitySignal.get_instance().record(1.0, source="language")
    # utility=1.0, loss=None→0.5, params/budget=0.1
    # 0.6*1 + 0.3*(-0.5) + 0.1*(-0.1) = 0.44
    f = region_fitness("language", params_m=1.0, budget_params_m=10.0,
                       policy={"fitness": FC})
    assert f == pytest.approx(0.44)
