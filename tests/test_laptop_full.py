import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import torch
import torch.nn as nn


class TestLaptopFullPipeline:
    def test_full_quantize_pipeline(self):
        from tiandao.toolkit.laptop_optimizer import (
            LaptopOptimizer, PrecisionLevel)
        from tiandao.toolkit.inference_pipeline import (
            InferencePipeline, InferenceConfig)

        small_model = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )

        opt = LaptopOptimizer(small_model, precision=PrecisionLevel.FP16)
        quantized = opt.quantize_model()
        assert opt.is_quantized

        pipe = InferencePipeline(
            model=quantized,
            config=InferenceConfig(max_seq_len=32),
        )
        sample = torch.randn(4, 16).to(
            dtype=next(quantized.parameters()).dtype)
        profile = opt.profile_model(sample_input=sample)
        assert "avg_latency_ms" in profile
        assert profile.get("quantized") is True

    def test_recommendation_with_small_ram(self):
        from tiandao.toolkit.laptop_optimizer import LaptopOptimizer
        opt = LaptopOptimizer()
        rec = opt.get_recommendation()
        assert "precision" in rec
        assert "strategy" in rec
        assert "batch_size" in rec
        assert isinstance(rec["batch_size"], int)
        assert rec["batch_size"] >= 1
        assert isinstance(rec["strategy"], str)
        assert len(rec["strategy"]) > 0
