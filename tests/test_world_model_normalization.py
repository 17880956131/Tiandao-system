# -*- coding: utf-8 -*-
"""#69 WorldModel 重复概念归一化 — characterization / smoke 安全网

迁移前锁定 7 个 WorldModel base 角色类的可观察行为：
  - 权威: BaseWorldModel
  - 兼容层( deprecated ): IWorldModel / AbstractWorldModel / WorldModelBase /
    WorldModelMixin / RepresentationWorldModelCore /
    HierarchicalJEPAWorldModelTrainableMixin

覆盖：导入路径、实例化、关键前向 (encode/predict/forward)、
registry 字符串路径可解析、state_dict / 参数保存-加载一致性。

注意：本文件只做行为锁定，不验证设计取舍；deprecated 类在实例化/
继承时按实现发出 DeprecationWarning（测试环境默认忽略，这里用
catch_warnings 显式断言其存在）。
"""
import importlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")


# ──────────────────────────────────────────────────────────────────────────
# 权威类 BaseWorldModel
# ──────────────────────────────────────────────────────────────────────────

def test_authority_base_world_model_importable():
    from common.L3_0_base.base.world.model import BaseWorldModel
    assert issubclass(BaseWorldModel, torch.nn.Module)


def test_authority_base_world_model_forward_and_state_dict_roundtrip():
    from common.L3_0_base.base.world.model import BaseWorldModel

    wm = BaseWorldModel(latent_dim=16, hidden_dim=32)
    wm.eval()

    obs = np.random.randn(64, 64, 3).astype(np.float32)
    latent = wm.encode(obs)
    assert isinstance(latent, torch.Tensor)
    assert latent.shape[-1] == 16
    assert not torch.any(torch.isnan(latent))

    prediction = wm.predict(np.random.randn(16).astype(np.float32))
    assert prediction.next_state is not None

    # state_dict 保存 / 加载一致性（键名 + 形状）
    sd = wm.state_dict()
    assert len(sd) > 0
    restored = BaseWorldModel(latent_dim=16, hidden_dim=32)
    missing, unexpected = restored.load_state_dict(sd, strict=False)
    # 权威类 encoder/dynamics_predictor 结构固定，不应有意外键
    assert not unexpected
    for key, tensor in sd.items():
        assert torch.allclose(restored.state_dict()[key], tensor)


def test_authority_base_world_model_conforms_to_predict_protocol():
    """BaseWorldModel 结构性满足世界模型 predict/get_status 协议面。"""
    from common.L3_0_base.base.world.model import BaseWorldModel

    wm = BaseWorldModel(latent_dim=16, hidden_dim=32)
    assert callable(wm.predict)
    status = wm.get_status()
    assert isinstance(status, dict)
    assert "latent_dim" in status


# ──────────────────────────────────────────────────────────────────────────
# 兼容层：WorldModelBase（独立 GRU 旧实现，API 与权威不同，不能简单别名）
# ──────────────────────────────────────────────────────────────────────────

def test_world_model_base_legacy_emits_deprecation_and_forward():
    import warnings
    from common.L4_1_models.world_model.core.base_model import WorldModelBase

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        wb = WorldModelBase(state_dim=16, action_dim=4, hidden_dim=32)
    assert any(issubclass(w.category, DeprecationWarning) for w in rec)

    state = torch.randn(16)
    action = torch.tensor(2)
    next_state, reward = wb(state, action)
    assert next_state.shape[0] == 16
    assert reward.shape[0] == 1

    sd = wb.state_dict()
    restored = WorldModelBase(state_dim=16, action_dim=4, hidden_dim=32)
    restored.load_state_dict(sd, strict=True)


# ──────────────────────────────────────────────────────────────────────────
# 兼容层：RepresentationWorldModelCore（NumPy 多头表征预测旧核心）
# ──────────────────────────────────────────────────────────────────────────

def test_repr_world_model_core_legacy_emits_deprecation_and_params_roundtrip():
    import warnings
    from common.L4_1_models.world_model.models.repr.world.model import (
        RepresentationWorldModelCore,
    )

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        rc = RepresentationWorldModelCore(latent_dim=16, action_dim=4)
    assert any(issubclass(w.category, DeprecationWarning) for w in rec)

    pred = rc.predict(np.random.randn(16).astype(np.float32))
    assert pred.next_latent.shape[0] == 16

    params = rc.get_params()
    rc2 = RepresentationWorldModelCore(latent_dim=16, action_dim=4)
    rc2.set_params(params)
    assert np.allclose(rc2._fusion_weights, rc._fusion_weights)


# ──────────────────────────────────────────────────────────────────────────
# 兼容层：纯协议 ABC（AbstractWorldModel / IWorldModel）
# ──────────────────────────────────────────────────────────────────────────

def test_abstract_world_model_is_protocol_abc():
    from common.L3_0_base.base.world.model import AbstractWorldModel
    assert len(AbstractWorldModel.__abstractmethods__) > 0

    import warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")

        class _Sub(AbstractWorldModel):
            def predict(self, current_state, action):
                return None

            def learn(self, data):
                return None

            def get_state(self):
                return {}

            def set_state(self, state):
                pass

            def get_status(self):
                return {}

    assert any(issubclass(w.category, DeprecationWarning) for w in rec)


def test_i_world_model_is_protocol_abc():
    from common.L3_0_base.base.model.interface import IWorldModel
    assert len(IWorldModel.__abstractmethods__) > 0

    # 既有实现者（外部后端 / stub）仍可按旧协议继承；子类化时给出弃用告警。
    import warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")

        class _Sub(IWorldModel):
            def forward(self, *a, **k):
                return None

            def process(self, input_data):
                return None

            def get_status(self):
                return {}

            def shutdown(self):
                return True

            def predict(self, state, action):
                return None

            def simulate(self, initial_state, actions):
                return None

            def get_prediction_horizon(self):
                return 1

    assert any(issubclass(w.category, DeprecationWarning) for w in rec)


# ──────────────────────────────────────────────────────────────────────────
# 兼容层：WorldModelMixin（NumPy 噪声+EMA 伪预测 mixin）
# ──────────────────────────────────────────────────────────────────────────

def test_world_model_mixin_legacy_surface_and_deprecation_wiring():
    """WorldModelMixin 兼容层锁定。

    已知遗留（pre-existing，非 #69 引入）：init_world 引用的
    ``WorldModelState.INITIALIZING/RUNNING/STOPPED`` 枚举成员在类型迁移后
    已不存在（WorldModelState 现为 dataclass），活实例化路径会抛
    AttributeError。该 mixin 唯一 src 消费方 UnifiedWorldModelEnhanced 已用
    ``WorldModelMixin = object`` 兜底，故不在此驱动活实例化；仅锁定导入路径、
    方法面与 init_world 内的 DeprecationWarning 接线。
    """
    import inspect
    from common.L4_1_models.cognitive.unified.world.model_pkg.world_core import (
        WorldModelMixin,
    )

    for method in ("init_world", "initialize", "observe", "predict", "act",
                   "get_status", "shutdown"):
        assert hasattr(WorldModelMixin, method)

    src = inspect.getsource(WorldModelMixin.init_world)
    assert "DeprecationWarning" in src


# ──────────────────────────────────────────────────────────────────────────
# 兼容层：HierarchicalJEPAWorldModelTrainableMixin（JEPA 变体可训练适配 mixin）
# ──────────────────────────────────────────────────────────────────────────

def test_jepa_trainable_mixin_legacy_surface():
    import warnings
    from common.L4_1_models.cognitive.jepa.world_model.hierarchical.world.jepa_world_model_trainable_mixin import (
        HierarchicalJEPAWorldModelTrainableMixin,
    )

    for method in ("train_step", "get_component_name", "register_as_trainable_component",
                   "get_trainable_params", "is_trainable"):
        assert hasattr(HierarchicalJEPAWorldModelTrainableMixin, method)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")

        class _Sub(HierarchicalJEPAWorldModelTrainableMixin):
            pass

    assert any(issubclass(w.category, DeprecationWarning) for w in rec)


# ──────────────────────────────────────────────────────────────────────────
# registry 字符串装配路径可解析（与 module_registry / trainable_components 对齐）
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("python_path,class_name", [
    ("common.L3_0_base.base.world.model", "BaseWorldModel"),
    ("common.L4_1_models.world_model.core.base_model", "WorldModelBase"),
    ("common.L4_1_models.world_model.models.repr.world.model",
     "RepresentationWorldModelCore"),
    ("common.L4_1_models.cognitive.unified.world.model_pkg.world_core",
     "WorldModelMixin"),
])
def test_registry_class_paths_resolve(python_path, class_name):
    module = importlib.import_module(python_path)
    assert hasattr(module, class_name)
