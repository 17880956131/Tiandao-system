"""P441 存量契约修复回归测试（liquid 变体 ×3 + multimodal ×1）

覆盖：P373 协议签名（batch, global_step）、TrainStepResult 返回、
梯度流动、缺失输入零损失降级。
运行：python -m pytest tests/test_p441_contract_fix.py -q
"""
import importlib

import pytest
import torch

LIQUID_CASES = [
    ("common.L4_1_models.liquid.variants.coordination",
     "LiquidCoordinationEngine", 64),
    ("common.L4_1_models.liquid.variants.horizontal",
     "HorizontalLiquidNeurons", 128),
    ("common.L4_1_models.liquid.variants.vertical",
     "VerticalLiquidNeurons", 128),
]


class TestLiquidContractFix:
    @pytest.mark.parametrize("mod_path,cls_name,dim", LIQUID_CASES)
    def test_protocol_signature(self, mod_path, cls_name, dim):
        mod = importlib.import_module(mod_path)
        comp = getattr(mod, cls_name)()
        result = comp.train_step(torch.randn(8, dim), 1)  # 协议签名
        assert result is not None and result.loss is not None
        assert result.loss.requires_grad
        assert torch.isfinite(result.loss.detach())

    @pytest.mark.parametrize("mod_path,cls_name,dim", LIQUID_CASES)
    def test_grad_flow(self, mod_path, cls_name, dim):
        mod = importlib.import_module(mod_path)
        comp = getattr(mod, cls_name)()
        result = comp.train_step(torch.randn(8, dim), 1)
        comp.zero_grad()
        result.loss.backward()
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in comp.parameters())

    @pytest.mark.parametrize("mod_path,cls_name,dim", LIQUID_CASES)
    def test_degrade_path(self, mod_path, cls_name, dim):
        mod = importlib.import_module(mod_path)
        comp = getattr(mod, cls_name)()
        result = comp.train_step({}, 1)  # 空 batch → 零损失降级
        assert float(result.loss.detach()) == 0.0


class TestMultimodalContractFix:
    def _make(self):
        from common.L4_1_models.multimodal.fusion.multimodal_real_data_trainable_component import (
            MultimodalRealDataTrainableComponent,
            MultimodalRealDataConfig)
        core = torch.nn.Linear(128, 128)
        return MultimodalRealDataTrainableComponent(
            cognitive_matrix_core=core, config=MultimodalRealDataConfig())

    def test_train_step_forward(self):
        comp = self._make()
        batch = {
            "visual_features": torch.randn(4, 256),
            "audio_features": torch.randn(4, 128),
            "touch_features": torch.randn(4, 128),
            "keyboard_features": torch.randn(4, 128),
            "text_features": torch.randn(4, 128),
        }
        result = comp.train_step(batch, 1)
        assert torch.isfinite(result.loss.detach())
        assert float(result.loss.detach()) < 5.0

    def test_proj_layer_in_trainable_params(self):
        comp = self._make()
        comp.train_step({
            "visual_features": torch.randn(4, 256),
            "audio_features": torch.randn(4, 128),
        }, 1)
        proj = getattr(comp, "_p441_proj", None)
        assert proj is not None
        trainable_ids = {id(p) for p in comp.get_trainable_params()}
        assert any(id(p) in trainable_ids for p in proj.parameters())

    def test_degrade_path(self):
        comp = self._make()
        result = comp.train_step({}, 1)
        assert float(result.loss.detach()) == 0.0

    def test_cleanup_sensors_idempotent(self):
        comp = self._make()
        comp.cleanup_sensors()  # 无资源时幂等不抛异常
        comp.cleanup_sensors()
