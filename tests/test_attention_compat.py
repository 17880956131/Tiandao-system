import sys
import os
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import torch


class TestFourHeadCompat:
    def test_four_head_compat_forward(self):
        from tiandao.engines.modeling.models.transformer.four_head_compat import (
            FourHeadAttention,
        )

        model = FourHeadAttention(d_model=128, d_k=32, num_heads=4)
        x = torch.randn(2, 16, 128)
        output = model.forward(x)
        assert output is not None

    def test_enhanced_compat_forward(self):
        from tiandao.engines.modeling.models.transformer.four_head_compat import (
            EnhancedFourHeadAttention,
        )

        model = EnhancedFourHeadAttention(d_model=128, d_k=32, num_heads=4)
        x = torch.randn(2, 16, 128)
        out, info = model.forward(x)
        assert out is not None
        assert "attention_weights" in info

    def test_deprecation_warning(self):
        from tiandao.engines.modeling.models.transformer.four_head_compat import (
            FourHeadAttention,
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _model = FourHeadAttention(d_model=128, d_k=32, num_heads=4)
            deprecation_warnings = [
                x for x in w if issubclass(x.category, DeprecationWarning)
            ]
            assert len(deprecation_warnings) >= 1
