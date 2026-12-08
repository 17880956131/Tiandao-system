# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))
from common.L4_0_engines.safety.security.immune.gene._types import PostActivationVerdict
from common.L4_0_engines.safety.security.immune.gene.post_immunity import PostActivationImmunity
from common.L4_0_engines.safety.security.cognitive.immune.bridge import CognitiveImmuneBridge


def test_harmless_absorbed():
    bridge = CognitiveImmuneBridge()
    pi = PostActivationImmunity(bridge)
    out = {"behavior_score": 0.9, "harmful": False}
    verdict = pi.review("g1", out)
    assert verdict == PostActivationVerdict.ABSORB


def test_harmful_rollback_and_antibody():
    bridge = CognitiveImmuneBridge()
    pi = PostActivationImmunity(bridge)
    out = {"behavior_score": 0.1, "harmful": True}
    verdict = pi.review("g1", out)
    assert verdict == PostActivationVerdict.ROLLBACK
    assert bridge.get_immune_stats()["antibodies_count"] >= 1
