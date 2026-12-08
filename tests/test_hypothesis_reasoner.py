# -*- coding: utf-8 -*-
"""
[P512 二期·深度接线] HypothesisReasoner 回归测试

覆盖：导入/实例化、TrainableComponent 接口、梯度回流、验证优先级输出、
      完整闭环（WiFiCsi → MultiHypothesisWorldModel → HypothesisReasoner）。
验证阶段允许独立训练循环（P297），产物权重不回流全脑模型。
"""
import pytest
import torch


def test_hypothesis_reasoner_import():
    from common.L4_1_models.reasoning.hypothesis_reasoner import HypothesisReasoner
    assert HypothesisReasoner is not None


def test_hypothesis_reasoner_instantiate():
    from common.L4_1_models.reasoning.hypothesis_reasoner import HypothesisReasoner
    comp = HypothesisReasoner(latent_dim=32, hidden_dim=64)
    assert comp.get_component_name() == "hypothesis_reasoner"
    assert comp.latent_dim == 32


def test_hypothesis_reasoner_train_step():
    from common.L4_1_models.reasoning.hypothesis_reasoner import HypothesisReasoner
    from common.L1_0_definitions.trainer_types import TrainStepResult
    comp = HypothesisReasoner(latent_dim=32, hidden_dim=64)
    hypotheses = {"ranked_samples": torch.randn(8, 2, 32),
                  "confidences": torch.rand(8, 2)}
    result = comp.train_step({"hypotheses": hypotheses}, 0)
    assert isinstance(result, TrainStepResult)
    assert result.loss.requires_grad
    assert "priority_loss" in result.metrics


def test_hypothesis_reasoner_gradient_flows():
    from common.L4_1_models.reasoning.hypothesis_reasoner import HypothesisReasoner
    comp = HypothesisReasoner(latent_dim=32, hidden_dim=64)
    hypotheses = {"ranked_samples": torch.randn(8, 2, 32),
                  "confidences": torch.rand(8, 2)}
    result = comp.train_step({"hypotheses": hypotheses}, 0)
    result.loss.backward()
    grads = [p.grad for p in comp.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(g.abs().sum() > 0 for g in grads)


def test_hypothesis_reasoner_prioritize():
    from common.L4_1_models.reasoning.hypothesis_reasoner import HypothesisReasoner
    comp = HypothesisReasoner(latent_dim=32, hidden_dim=64)
    # 构造低置信度假设集（模糊输入 → 高不确定性 → 应产生 verify）
    hypotheses = {"ranked_samples": torch.randn(8, 2, 32),
                  "confidences": torch.full((8, 2), 0.3),
                  "verification_tags": ["verify"] * 8}
    out = comp.prioritize_hypotheses(hypotheses)
    assert out["priorities"].shape == (8, 2)
    assert (out["priorities"] >= 0).all() and (out["priorities"] <= 1).all()
    assert len(out["actions"]) == 8
    assert len(out["reasons"]) == 8
    # 低置信度 → 高优先级 → verify 动作
    assert out["n_verify"] > 0
    assert any("验证" in a for a in out["actions"])


def test_hypothesis_reasoner_closed_loop():
    """完整闭环：WiFiCsi → MultiHypothesisWorldModel → HypothesisReasoner"""
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    from common.L4_1_models.reasoning.hypothesis_reasoner import HypothesisReasoner

    torch.manual_seed(0)  # 固定采样，保证可复现

    wifi = WiFiCsiComponent(input_dim=64, latent_dim=32, hidden_dim=64)
    wm = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64)
    reasoner = HypothesisReasoner(latent_dim=32, hidden_dim=64)

    # 1) 模糊 CSI → 多假设 latent
    csi_raw = torch.randn(4, 64)
    hyp = wifi.predict_hypotheses(csi_raw, n=8)
    csi_latent = hyp["mu"]
    state = torch.randn(4, 32)

    # 2) 世界模型 → 待验证假设集（含置信度/验证标签；传导 wifi logvar 感知不确定性）
    rank = wm.rank_hypotheses(csi_latent, state, csi_logvar=hyp["logvar"],
                              n=8, verify_threshold=0.5)

    # 3) 因果推理 → 验证优先级 + 动作
    out = reasoner.prioritize_hypotheses(rank)
    assert out["priorities"].shape == (8, 4)
    assert len(out["actions"]) == 8

    # 模糊输入同样传导 logvar，仍应产生待验证假设（诚实不确定性）
    noisy_csi = csi_raw + torch.randn(4, 64) * 3.0
    hyp_noisy = wifi.predict_hypotheses(noisy_csi, n=8)
    rank_noisy = wm.rank_hypotheses(hyp_noisy["mu"], state,
                                    csi_logvar=hyp_noisy["logvar"],
                                    n=8, verify_threshold=0.5)
    out_noisy = reasoner.prioritize_hypotheses(rank_noisy)
    assert out_noisy["n_verify"] > 0


def test_hypothesis_reasoner_config_section_present():
    """配置注册完整性：trainable_components 与统一超参段必须存在（规则F.1）"""
    import yaml
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "configs/services/training/trainable/trainable_components.yaml"),
              "r", encoding="utf-8") as f:
        tc = yaml.safe_load(f)
    ids = [c["id"] for c in tc["trainable_components"] if "id" in c]
    assert "hypothesis_reasoner" in ids
    with open(os.path.join(root, "configs/services/training/unified/unified_training.yaml"),
              "r", encoding="utf-8") as f:
        ut = yaml.safe_load(f)
    assert "hypothesis_reasoner_train" in ut
