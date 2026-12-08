import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest


class TestCognitiveModeSplit:
    def test_cognitive_mode_from_name(self):
        from tiandao.engines.cognitive.mode.cognitive_mode import CognitiveMode
        assert CognitiveMode.from_name("SUBSYSTEM") == CognitiveMode.SUBSYSTEM

    def test_cognitive_mode_from_name_case_insensitive(self):
        from tiandao.engines.cognitive.mode.cognitive_mode import CognitiveMode
        assert CognitiveMode.from_name("prediction") == CognitiveMode.PREDICTION

    def test_cognitive_mode_from_name_unknown_fallback(self):
        from tiandao.engines.cognitive.mode.cognitive_mode import CognitiveMode
        assert CognitiveMode.from_name("NONEXISTENT") == CognitiveMode.MINIMAL


class TestCognitiveContextSplit:
    def test_context_urgency(self):
        from tiandao.engines.cognitive.context.cognitive_context import (
            CognitiveContext,
        )
        ctx = CognitiveContext()
        urgency = ctx.get_urgency()
        assert 0.0 <= urgency <= 1.0

    def test_context_low_energy_high_urgency(self):
        from tiandao.engines.cognitive.context.cognitive_context import (
            CognitiveContext,
        )
        ctx = CognitiveContext(energy_level=0.1, coherence=0.1)
        urgency = ctx.get_urgency()
        assert urgency > 0.8

    def test_context_high_energy_low_urgency(self):
        from tiandao.engines.cognitive.context.cognitive_context import (
            CognitiveContext,
        )
        ctx = CognitiveContext(energy_level=1.0, coherence=1.0)
        urgency = ctx.get_urgency()
        assert urgency < 0.2
