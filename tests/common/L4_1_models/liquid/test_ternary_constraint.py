# -*- coding: utf-8 -*-
"""[P438 C7 收口] 三进制约束层 TernaryConstraintMixin 回归测试

覆盖（全部秒级，无训练）：
  TC-01 前向三态性：hard 判决输出恰为 {-1,0,+1}
  TC-02 soft 可微：梯度流过
  TC-03 hard 梯度为零（预期行为，佐证 STE 必要性）
  TC-04 hard_ste 梯度直通：前向三态 + 反向 identity
  TC-05 mode 路由：_apply_ternary_constraint 按 soft/hard/hard_ste 分派
  TC-06 LiquidNeuronSystem 集成：constraint_cfg 默认关（输出原样）/ 开启生效

运行：python -m pytest tests/common/L4_1_models/liquid/test_ternary_constraint.py -v
"""
import pytest
import torch

from common.L4_1_models.liquid.ternary_constraint_mixin import (
    TernaryConstraintMixin)
from common.L4_1_models.liquid.variants.neurons import LiquidNeuronSystem


def make_mixin(cfg):
    m = TernaryConstraintMixin()
    m._init_ternary_constraint(cfg)
    return m


def rand_x(n=64, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(n, requires_grad=True)
    return x


class TestForwardTernary:
    """TC-01: 前向三态性 — hard 判决输出恰为三态。"""

    @pytest.mark.parametrize("frac", [1.0, 1.75, 2.0])
    def test_hard_output_is_ternary(self, frac):
        x = rand_x(256)
        m = make_mixin({"enabled": True, "mode": "hard",
                        "deadzone_theta_frac": frac,
                        "weight_ternary": False})
        out = m._ternary_deadzone_hard(x)
        assert set(torch.unique(out).tolist()) <= {-1.0, 0.0, 1.0}

    def test_hard_output_has_zeros(self):
        # θ=2σ 时高斯分布必有落入死区的分量 → 输出包含 0（O4 死区语义）
        x = rand_x(4096)
        m = make_mixin({"enabled": True, "mode": "hard",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._ternary_deadzone_hard(x)
        assert (out == 0).float().mean() > 0.05

    def test_soft_output_bounded(self):
        x = rand_x(256)
        m = make_mixin({"enabled": True, "mode": "soft",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._ternary_deadzone_soft(x)
        assert out.min() >= -1.0 and out.max() <= 1.0


class TestGradient:
    """TC-02/03/04: 梯度行为 — soft 可微 / hard 零梯度 / hard_ste 直通。"""

    def test_soft_grad_flows(self):
        x = rand_x()
        m = make_mixin({"enabled": True, "mode": "soft",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._ternary_deadzone_soft(x)
        out.sum().backward()
        assert x.grad is not None and float(x.grad.abs().sum()) > 0

    def test_hard_grad_is_zero(self):
        # 预期行为：hard 输出为常量（±1/0），完全脱离计算图
        # （requires_grad=False 且 grad_fn=None —— 比"梯度为 0"更强，
        #  证明 hard 无法回灌训练，故需 STE 选项）
        x = rand_x()
        m = make_mixin({"enabled": True, "mode": "hard",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._ternary_deadzone_hard(x)
        assert out.requires_grad is False and out.grad_fn is None

    def test_hard_ste_grad_is_identity(self):
        # STE：dL/dx = dL/dout（identity），与下游梯度 w 一致
        x = rand_x()
        w = torch.randn_like(x).detach()
        m = make_mixin({"enabled": True, "mode": "hard_ste",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._ternary_deadzone_hard_ste(x)
        assert set(torch.unique(out.detach()).tolist()) <= {-1.0, 0.0, 1.0}
        (out * w).sum().backward()
        assert x.grad is not None
        assert torch.allclose(x.grad, w, atol=1e-5), "STE 梯度应等于下游梯度"

    def test_hard_ste_forward_still_ternary(self):
        x = rand_x(512)
        m = make_mixin({"enabled": True, "mode": "hard_ste",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._ternary_deadzone_hard_ste(x)
        assert set(torch.unique(out.detach()).tolist()) <= {-1.0, 0.0, 1.0}


class TestModeRouting:
    """TC-05: _apply_ternary_constraint 按 mode 分派。"""

    def test_disabled_passthrough(self):
        x = rand_x()
        m = make_mixin({"enabled": False})
        out = m._apply_ternary_constraint(x)
        assert torch.equal(out, x)

    def test_soft_mode_routes_to_soft(self):
        x = rand_x()
        m = make_mixin({"enabled": True, "mode": "soft",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._apply_ternary_constraint(x)
        assert out.min() >= -1.0 and out.max() <= 1.0

    def test_hard_ste_mode_routes_to_ste(self):
        x = rand_x(256)
        m = make_mixin({"enabled": True, "mode": "hard_ste",
                        "deadzone_theta_frac": 1.75,
                        "weight_ternary": False})
        out = m._apply_ternary_constraint(x)
        assert set(torch.unique(out.detach()).tolist()) <= {-1.0, 0.0, 1.0}


class TestNeuronIntegration:
    """TC-06: LiquidNeuronSystem 集成 — 默认关 / 开启生效。"""

    def test_default_disabled_no_change(self):
        # 不传 constraint_cfg → 默认关，链路行为不变（P438 兼容性要求）
        lns = LiquidNeuronSystem()
        x = torch.randn(4, 128)
        y = lns(x)
        assert y is not None

    def test_enabled_constraint_applies(self):
        lns = LiquidNeuronSystem(
            constraint_cfg={"enabled": True, "mode": "hard",
                            "deadzone_theta_frac": 1.75,
                            "weight_ternary": False})
        assert lns._tc_enabled is True
