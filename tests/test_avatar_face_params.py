# tests/test_avatar_face_params.py
# -*- coding: utf-8 -*-
"""自我相貌(face)契约测试：face 存在性/取值域/可复现性/认知漂移/L8 中性。
先红后绿：当前实现无 face → 本测试应失败；实现后再过。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest

from common.L4_0_engines.cognitive.avatar_self_params import SelfAvatarIdentity

# 浅层可漂移项（认知态会细微改变；其余静态项应保持基线可复现）
FACE_SHALLOW = ("skinTone", "skinGlow", "eyeSparkle", "eyeBrightness", "hairColor", "hairCurly")


@pytest.fixture
def fresh():
    SelfAvatarIdentity._instance = None
    return SelfAvatarIdentity.get_instance()


class TestAvatarFaceParams:
    def test_derive_exposes_face_and_seed(self, fresh):
        p = fresh.derive_params({"energy": 0.6, "coherence": 0.7})
        assert "face" in p and isinstance(p["face"], dict)
        assert "faceSeed" in p and p["faceSeed"]

    def test_face_values_clamped(self, fresh):
        p = fresh.derive_params()
        assert p["face"], "face 不应为空"
        for k, v in p["face"].items():
            assert 0.0 <= v <= 1.0, f"{k}={v} 越界"

    def test_face_shape_stable_same_identity(self, fresh):
        p1 = fresh.derive_params({"emotion": "calm"})
        SelfAvatarIdentity._instance = None
        p2 = SelfAvatarIdentity.get_instance().derive_params({"emotion": "calm"})
        for k, v in p2["face"].items():
            if k not in FACE_SHALLOW:
                assert abs(p1["face"][k] - v) < 1e-6, f"{k} 不同身份应不同但同身份应可复现"

    def test_cognitive_drift_changes_shallow(self, fresh):
        p_low = fresh.derive_params({"energy": 0.2, "emotion": "sad"})
        SelfAvatarIdentity._instance = None
        p_high = SelfAvatarIdentity.get_instance().derive_params({"energy": 0.9, "emotion": "happy"})
        diffs = [abs(p_low["face"][k] - p_high["face"][k]) for k in FACE_SHALLOW if k in p_low["face"] and k in p_high["face"]]
        assert diffs, "浅层项应存在"
        assert any(d > 0.02 for d in diffs), f"认知态应引起浅层漂移, diffs={diffs}"

    def test_neutral_when_disabled(self, fresh, monkeypatch):
        import common.L4_0_engines.cognitive.avatar_self_params as m
        monkeypatch.setattr(m, "avatar_self_enabled", lambda: False)
        p = m.SelfAvatarIdentity.get_instance().derive_params()
        assert p["enabled"] == 0.0
        assert p["face"]["skinTone"] == 0.5
        assert p["face"]["skinGlow"] == 0.5

    def test_color_signature_still_present(self, fresh):
        p = fresh.derive_params()
        for k in ("hue", "sat", "light", "energy_base", "expression_bias", "generation"):
            assert k in p, f"缺失色彩签名项 {k}（零回归）"
