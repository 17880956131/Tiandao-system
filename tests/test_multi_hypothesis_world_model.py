# -*- coding: utf-8 -*-
"""
[P512 二期] MultiHypothesisWorldModel 回归测试

覆盖：导入/实例化、TrainableComponent 接口、梯度回流、多假设场景预测、
      rank_hypotheses 待验证标记、与 WiFiCsiComponent 的完整闭环集成。
验证阶段允许独立训练循环（P297），产物权重不回流全脑模型。
"""
import pytest
import torch


def test_multi_hypothesis_import():
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    assert MultiHypothesisWorldModel is not None


def test_multi_hypothesis_instantiate():
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    comp = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64)
    assert comp.get_component_name() == "multi_hypothesis_world_model"
    assert comp.latent_dim == 32


def test_multi_hypothesis_train_step():
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    from common.L1_0_definitions.trainer_types import TrainStepResult
    comp = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64)
    batch = {"csi_hypothesis": torch.randn(4, 32), "world_state": torch.randn(4, 32)}
    result = comp.train_step(batch, 0)
    assert isinstance(result, TrainStepResult)
    assert result.loss.requires_grad
    assert "next_state_loss" in result.metrics


def test_multi_hypothesis_gradient_flows():
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    comp = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64)
    batch = {"csi_hypothesis": torch.randn(2, 32), "world_state": torch.randn(2, 32)}
    result = comp.train_step(batch, 0)
    result.loss.backward()
    grads = [p.grad for p in comp.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(g.abs().sum() > 0 for g in grads)


def test_multi_hypothesis_predict_scenarios():
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    comp = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64)
    csi, state = torch.randn(4, 32), torch.randn(4, 32)
    out = comp.predict_scenarios(csi, state, n=8)
    assert set(out) >= {"future_mu", "future_logvar", "samples", "confidence",
                        "predicted_next_state"}
    assert out["samples"].shape == (8, 4, 32)
    assert (out["confidence"] > 0).all() and (out["confidence"] < 1).all()


def test_multi_hypothesis_rank_verifies_low_confidence():
    """低置信度假设应被标记为待验证（开放问题驱动），杜绝自信断言"""
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    comp = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64,
                                     n_hypotheses=12)
    csi, state = torch.randn(2, 32), torch.randn(2, 32)
    rank = comp.rank_hypotheses(csi, state, n=12, verify_threshold=0.5)
    assert len(rank["verification_tags"]) == 12
    assert set(rank["verification_tags"]) <= {"verify", "accept"}
    assert len(rank["suggestions"]) == 12
    assert rank["ranked_samples"].shape == (12, 2, 32)
    # 待验证假设必须有对应"加传感器/移动探测/询问验证"建议
    assert all("验证" in s for s, t in zip(rank["suggestions"], rank["verification_tags"])
               if t == "verify")
    # 高方差输入(模糊)应产生更多待验证假设（诚实不确定性）
    noisy_csi = csi + torch.randn(2, 32) * 3.0
    rank_noisy = comp.rank_hypotheses(noisy_csi, state, n=12, verify_threshold=0.5)
    assert rank_noisy["n_verify"] > 0


def test_multi_hypothesis_closed_loop_with_wifi_csi():
    """完整闭环：WiFiCsiComponent 假设 latent → MultiHypothesisWorldModel 未来假设"""
    from common.L4_1_models.sensory.wifi_csi import WiFiCsiComponent
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    wifi = WiFiCsiComponent(input_dim=64, latent_dim=32, hidden_dim=64)
    wm = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64)

    csi_raw = torch.randn(4, 64)
    hyp = wifi.predict_hypotheses(csi_raw, n=8)          # 模糊感知 → 多假设 latent
    csi_latent = hyp["mu"]                               # 最可信假设作条件输入
    state = torch.randn(4, 32)
    out = wm.predict_scenarios(csi_latent, state, n=8)   # 世界模型 → 未来假设集
    assert out["samples"].shape == (8, 4, 32)
    assert (out["confidence"] > 0).all()

    # 端到端训练步（含梯度）也跑通
    batch = {"csi_hypothesis": csi_latent, "world_state": state}
    result = wm.train_step(batch, 0)
    result.loss.backward()
    assert any(p.grad is not None for p in wm.parameters())


def test_multi_hypothesis_config_section_present():
    """配置注册完整性：trainable_components 与统一超参段必须存在（规则F.1）"""
    import yaml
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "configs/services/training/trainable/trainable_components.yaml"),
              "r", encoding="utf-8") as f:
        tc = yaml.safe_load(f)
    ids = [c["id"] for c in tc["trainable_components"] if "id" in c]
    assert "multi_hypothesis_world_model" in ids
    with open(os.path.join(root, "configs/services/training/unified/unified_training.yaml"),
              "r", encoding="utf-8") as f:
        ut = yaml.safe_load(f)
    assert "multi_hypothesis_world_model_train" in ut


def test_multi_hypothesis_sensory_uncertainty_transfer():
    """感知不确定性端到端传导：wifi logvar 越大（越模糊）→ 未来假设越分散
    → 置信度越低 → 更多待验证假设（补齐 P512 设计局限）"""
    from common.L4_1_models.world_model.multi_hypothesis import MultiHypothesisWorldModel
    torch.manual_seed(0)  # 固定采样，保证可复现
    comp = MultiHypothesisWorldModel(latent_dim=32, state_dim=32, hidden_dim=64,
                                     n_hypotheses=16, sensory_unc_weight=0.5)
    csi = torch.randn(2, 32)
    state = torch.randn(2, 32)
    low_logvar = torch.full((2, 32), -2.0)   # 感知清晰（不确定性低）
    high_logvar = torch.full((2, 32), 2.0)   # 感知模糊（不确定性高）

    # 1) predict_scenarios：高 logvar → 置信度更低
    out_low = comp.predict_scenarios(csi, state, csi_logvar=low_logvar, n=16)
    out_high = comp.predict_scenarios(csi, state, csi_logvar=high_logvar, n=16)
    assert out_high["confidence"].mean() < out_low["confidence"].mean()

    # 2) rank_hypotheses：高 logvar → 更多待验证假设
    rank_low = comp.rank_hypotheses(csi, state, csi_logvar=low_logvar,
                                    n=16, verify_threshold=0.5)
    rank_high = comp.rank_hypotheses(csi, state, csi_logvar=high_logvar,
                                     n=16, verify_threshold=0.5)
    assert rank_high["n_verify"] > rank_low["n_verify"]
    assert rank_high["mean_confidence"] < rank_low["mean_confidence"]

    # 3) 训练步支持 batch 内传导 logvar（键 csi_logvar / wifi_csi_logvar）
    batch = {"csi_hypothesis": csi, "world_state": state, "csi_logvar": high_logvar}
    result = comp.train_step(batch, 0)
    assert result.loss.requires_grad
