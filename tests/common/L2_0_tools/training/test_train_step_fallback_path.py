"""
[回退段修复] train_step 回退段回归测试（桩对象，不加载真实模型）

背景：P168 拆分把回退段的前向主干（_whole_brain_forward / model.lm_forward /
hidden 写回 forward_core）整段抽走后，_wb_state、should_compute_aux、
multimodal_losses 等局部名失去定义，回退段一旦被执行必抛 NameError。
本测试用纯桩对象走通「workflow engine 与 training engine 均不可用」的路径，
锁住：前向主干存在、局部名已绑定、P345 组件损失真实累加。
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parents[4] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from common.L2_0_tools.training.self.evolving.orchestrator.trainer_step import (  # noqa: E402
    SelfEvolvingOrchestratorStepMixin,
)
from common.L2_0_tools.training.self.evolving.orchestrator import (  # noqa: E402
    trainer_checkpoint_mixin as _ck,
)
TrainerCheckpointMixin = _ck.TrainerCheckpointMixin

_VOCAB = 32
_DIM = 8


class _FakeLM(torch.nn.Module):
    """最小语言模型桩：仅提供 lm_forward / lm_head / parameters()"""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(_VOCAB, _DIM)
        self.lm_head = torch.nn.Linear(_DIM, _VOCAB)
        self.lm_forward_calls = 0

    def lm_forward(self, x, consciousness_state=None, sensory_context=None,
                   audio_context=None, return_hidden=False, **kwargs):
        self.lm_forward_calls += 1
        h = self.emb(x)
        logits = self.lm_head(h)
        return (logits, h) if return_hidden else logits


class _Replay:
    current_step = 0
    _recent_losses = []
    _seed = 0
    data_dir = Path("tmp")

    def log_step(self, *args, **kwargs):
        return None


class _StubLossComponent:
    name = "stub_component"
    weight = 1.0

    def compute(self, ctx):
        return (ctx.hidden ** 2).mean()


def _build_orchestrator():
    orch = object.__new__(SelfEvolvingOrchestratorStepMixin)
    model = _FakeLM()

    orch.model = model
    orch.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    orch.replay = _Replay()
    orch._initialized = True
    orch._yaml_config = {}
    orch._trainable_parts = [("model", model)]
    orch._extension_modules = {"deep_transformer": None}
    orch._call_orchestrator = None
    orch._workflow_engine = None
    orch._training_engine = None
    orch._health_inspector = None
    orch._sensory_context = None
    orch._audio_context = None
    orch._phase_index = 0
    orch._current_lr = 1e-3
    orch._grad_accum_counter = 0
    orch._last_hilbert_energy = None
    orch._should_compute_aux = True
    orch.H = None
    orch.n_concepts = 0
    orch.scheduler = None
    orch.godel = None
    orch.stack = None
    orch.concept_projector = None
    orch.field_energy = None
    orch.vision_model = None

    x = torch.randint(0, _VOCAB, (1, 12), dtype=torch.long)
    orch._prepare_text_and_concepts = lambda **kwargs: (
        x, {"text_input_tokens": x, "extracted_concepts": []})
    orch._acquire_multimodal_data = lambda *a, **k: None
    orch._get_amp_context = lambda: None
    orch._get_perf_monitor = lambda: None
    orch._get_memory_monitor = lambda: None
    orch._get_tensor_pool = lambda: None
    orch._get_kg_learning = lambda: None
    orch._compute_gradient_coverage = lambda: None
    orch._run_boundary_detection = lambda *a, **k: None
    orch._run_inference_stage = lambda *a, **k: None
    orch._is_module_executed = lambda key: False
    orch._is_whole_brain_training_enabled = lambda: False
    orch.save_checkpoint = lambda *a, **k: True
    orch.save_checkpoint_async = lambda *a, **k: True
    return orch, model


def test_pre_stages_without_call_orchestrator():
    """_call_pre_stages 在无 call orchestrator 时仍返回完整 state 与 None 调制向量"""
    orch, _ = _build_orchestrator()
    state, mod_vec = orch._call_pre_stages(text="t", _step_num=1, phase_name="core_language")
    assert state["hidden"] is None
    assert state["logits"] is None
    assert state["consciousness_state"] is None
    assert state["phase_name"] == "core_language"
    assert mod_vec is None

    # forward_core 无 orchestrator 时原样返回 state["hidden"]
    assert orch._call_forward_core(state) is None


def test_fallback_step_reaches_language_forward():
    """两个引擎均不可用时，回退段必须真的把 hidden 交给 lm_head（而非 None）"""
    orch, model = _build_orchestrator()
    before = model.emb.weight.detach().clone()
    result = orch.train_step("测试文本")

    assert result["loss"] is not None
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert model.lm_forward_calls == 1, "回退段必须走一次语言组件前向"
    # 优化器已 step（train_step 末尾 zero_grad 会清空 .grad，故用参数变化判定）
    assert not torch.equal(before, model.emb.weight.detach()), "优化器未真正 step"


def test_p345_component_loss_is_not_swallowed():
    """P345 组件损失必须真实并入 loss_total（原实现因 multimodal_losses 未定义被静默吞掉）"""
    orch, model = _build_orchestrator()
    orch._get_loss_components = lambda: [_StubLossComponent()]

    result = orch.train_step("测试文本")
    assert "stub_component" in result["sub_losses"], (
        "组件损失未进入 sub_losses，说明 multimodal_losses 写入仍被异常吞掉")
    assert result["loss"] is not None


def test_checkpoint_builder_binds_datetime(tmp_path):
    """checkpoint Mixin 的 datetime/Path/threading 导入必须可用（原为悬空名）"""
    ck = object.__new__(TrainerCheckpointMixin)
    ck.replay = _Replay()
    ck.replay.data_dir = tmp_path
    ck._trainable_parts = [("model", _FakeLM())]
    ck.optimizer = None
    ck.scheduler = None
    ck.H = None

    data = ck._build_checkpoint_data()
    assert isinstance(data["timestamp"], str) and data["timestamp"], "datetime 未绑定"
    assert "modules" in data

    # save_checkpoint_async 走 Path(path) 与 threading 分支，不抛异常即视为导入绑定可用
    ck.save_checkpoint_async(str(tmp_path / "ck.pt"))
    ck.stop_async_checkpoint()
