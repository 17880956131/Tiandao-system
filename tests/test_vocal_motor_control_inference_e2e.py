# -*- coding: utf-8 -*-
"""[P227] vocal_motor_control 推理消费端到端复验

复验目标（P227 §5.3「端到端（已加载模型 + 真实认知态）待联合训练后复验」）：
  训练好的 MotorCortex.vocal_planner 输出（16 维发音参数）能否在推理/TTS 链
  被真正消费，驱动 SAPI5 声学参数 —— 即补齐 P227 事故（vocal_control 只在
  train_step 内被调用、推理链从不消费）所缺失的「推理消费」闭环。

为什么不用「已加载模型」路径（证据见对话记录）：
  全仓候选 checkpoint（tiandao_main.pt / trunk_brain.pt / train_500_steps.pt /
  verify_60_steps.pt / quarantine step8）探查结果均为 MOTOR_KEYS=[]，
  且 scripts/start.py 的 _CKPT_INCLUDE_SUBSTRINGS 白名单不含 motor/vocal 前缀，
  vocal_planner 权重结构上不可能落盘。故按 P145 §3.3 用 tests/ + pytest，
  在进程内跑「真实训练片段」产出真实训练权重 + 真实认知态，做端到端复验。

覆盖（3 条主链路 + 2 条 L8 回归）：
  1. 端到端消费：真实训练 → 真实 ComponentRegistry 注册 → 真实 StreamingTTS
     → _get_voice_params() 的 source 必须为 motor_cortex，且 rate/volume/pitch
     与独立重算的 vocal_control 输出逐值一致（证明参数确由训练权重驱动）。
  2. 训练因果：同一 (状态, 情感) 输入，训练前后 vocal_control 输出必须变化
     （证明推理消费到的是"训练后"权重，而非随机初始化）。
  3. 优先级：motor_cortex 必须覆盖 identity/self_modulation（最高优先级）。
  4a. L8 回归：vocal_motor_control.enabled=false（仓库默认）时不消费、零回归。
  4b. L8 回归：enabled=true 但取不到 motor 实例 → 返回 None 不 crash。

运行：
  python -m pytest tests/test_vocal_motor_control_inference_e2e.py -v --runslow
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# 强制 CPU 后端（避免 xpu/cpu 设备分裂），跳过真实硬件检测
os.environ.setdefault("TIANDAO_NO_GPU", "1")
os.environ.setdefault("TIANDAO_NO_NPU", "1")
os.environ.setdefault("TIANDAO_SKIP_HW_DETECT", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

try:
    torch.set_default_device("cpu")
except Exception as e:
    _logger.debug("模块操作失败: %s", e)


STATE_DIM = 64
VOCAL_PARAM_DIM = 16
GLOBAL_DIM = 256
EMOTION_DIM = 8


# ══════════════════════════════════════════════════════════════
# Fixtures / helpers
# ══════════════════════════════════════════════════════════════

import logging
_logger = logging.getLogger(__name__)
def _singleton_classes():
    """收集本复验涉及的单例（测试隔离用，reset_instance 标注"仅用于测试"）"""
    out = []
    for mod, name in (
        ("common.L4_1_models.hilbert.registry", "ConsciousnessRegistry"),
        ("common.L4_0_engines.infra.component_set.component_registry", "ComponentRegistry"),
        ("common.L4_0_engines.cognitive.self_voice_identity", "SelfVoiceIdentity"),
        ("common.L4_0_engines.cognitive.voice_self_modulation", "VoiceSelfModulation"),
    ):
        try:
            out.append(getattr(__import__(mod, fromlist=[name]), name))
        except Exception as e:
            _logger.debug("_singleton_classes 操作失败: %s", e)
    return out


@pytest.fixture(autouse=True)
def _isolate_singletons():
    """每个用例前后重置相关单例，保证跨用例不串态"""
    classes = _singleton_classes()
    for cls in classes:
        try:
            cls.reset_instance()
        except Exception as e:
            _logger.debug("_isolate_singletons 操作失败: %s", e)
    yield
    for cls in classes:
        try:
            cls.reset_instance()
        except Exception as e:
            _logger.debug("_isolate_singletons 操作失败: %s", e)


@pytest.fixture
def real_cognitive_vec():
    """真实认知态：由 ConsciousnessRegistry 全局空间自身机制产出 256 维态矢"""
    from common.L4_1_models.hilbert.registry import ConsciousnessRegistry

    reg = ConsciousnessRegistry.get_instance()
    assert reg is not None, "ConsciousnessRegistry 未初始化"
    gs = reg.global_space
    assert gs is not None, "全局意识空间未启用（registry.enabled/global_space 不可用）"

    sv = getattr(gs, "_state_vec_param", None)
    assert sv is not None, "全局态矢 _state_vec_param 缺失"
    assert sv.numel() == GLOBAL_DIM, f"全局态矢维度应为 {GLOBAL_DIM}，实为 {sv.numel()}"

    vec = sv.data.detach().flatten().abs().float().cpu().numpy()
    assert float(vec.sum()) > 0.0, "全局态矢为零（无种子概念叠加）"
    return vec


def _make_tts(tmp_path, monkeypatch):
    """构造真实 StreamingTTS，绕过 PowerShell SAPI 探测（_check_sapi）"""
    from common.L4_0_engines.cognitive.streaming_voice_loop import StreamingTTS

    monkeypatch.setattr(StreamingTTS, "_check_sapi", lambda self: True)
    return StreamingTTS(cache_dir=str(tmp_path))


def _enable_vocal_motor(tts, enabled=True):
    """在真实配置基础上仅覆盖 enabled 开关（证明走真实配置读取路径）"""
    cfg = dict(tts._load_voice_yaml())
    vmc = dict(cfg.get("vocal_motor_control", {}) or {})
    vmc["enabled"] = enabled
    cfg["vocal_motor_control"] = vmc
    tts._vmc_yaml_cache = cfg
    return vmc


def _register_motor(motor):
    from common.L4_0_engines.infra.component_set.component_registry import ComponentRegistry

    reg = ComponentRegistry.get_instance()
    reg.register_instance(motor)
    assert reg.get_component_instance("motor_cortex") is motor
    return reg


def _one_hot(emotion_index, emo_name):
    idx = int(emotion_index.get(emo_name, 0))
    t = torch.zeros(1, EMOTION_DIM, dtype=torch.float32)
    t[0, idx] = 1.0
    return t


# ══════════════════════════════════════════════════════════════
# 1 + 2 + 3. 端到端消费 / 训练因果（真实训练片段 + 真实认知态）
# ══════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_e2e_inference_consumes_trained_vocal_planner(
        tmp_path, monkeypatch, real_cognitive_vec):
    """真实训练权重必须被推理链消费，且参数逐值可溯源"""
    from common.L4_1_models.neural.special.motor_cortex import MotorCortex

    # ── 真实认知态 → 真实情感标签（由 Mixin 自身方法推导）──
    tts = _make_tts(tmp_path, monkeypatch)
    vmc = _enable_vocal_motor(tts, True)
    state64 = real_cognitive_vec[:STATE_DIM]
    emo_name = tts._derive_emotion_label(state64)
    assert emo_name in vmc["emotion_index"], (
        f"推导情感 {emo_name!r} 不在 emotion_index 中，会静默落到索引 0")

    one_hot = _one_hot(vmc["emotion_index"], emo_name)
    state_t = torch.from_numpy(state64.astype(np.float32)).unsqueeze(0)

    # ── 真实训练片段（P145 §3.3：进程内真实训练，非 mock/非数组玩具）──
    torch.manual_seed(42)
    np.random.seed(42)
    motor = MotorCortex(state_dim=STATE_DIM, output_dim=STATE_DIM,
                        vocal_param_dim=VOCAL_PARAM_DIM)
    motor.train()
    opt = torch.optim.Adam(motor.parameters(), lr=1e-2)

    motor.eval()
    with torch.no_grad():
        vp_before = motor.vocal_control(state_t, one_hot).flatten().numpy()

    losses = []
    for step in range(150):
        x = torch.randn(8, STATE_DIM)
        labels = torch.randint(0, EMOTION_DIM, (8,))
        opt.zero_grad()
        loss, _metrics = motor.train_step(
            {"brain_state": x, "emotion_labels": labels}, global_step=step)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert np.isfinite(losses).all(), "训练出现 NaN/Inf"
    assert losses[-1] < losses[0], f"训练未收敛: {losses[0]:.4f} → {losses[-1]:.4f}"

    with torch.no_grad():
        vp_after = motor.vocal_control(state_t, one_hot).flatten().numpy()

    # ── 链路 2：训练因果（消费的是训练后权重）──
    assert not np.allclose(vp_before, vp_after, atol=1e-3), (
        "训练前后 vocal_control 输出无变化，无法证明消费训练权重")

    # ── 真实注册（ComponentRegistry 自命名 get_component_name()→motor_cortex）──
    _register_motor(motor)

    # ── 链路 1：真实消费（走完整身份→自调制→motor 优先级链）──
    params = tts._get_voice_params()
    assert params["source"] == "motor_cortex", (
        f"推理链未消费 MotorCortex，source={params['source']!r}")
    assert params["emotion"] == emo_name
    vp_param = params.get("vocal_params")
    assert vp_param is not None and len(vp_param) == VOCAL_PARAM_DIM, "发音参数未透传"
    assert all(0.0 <= float(v) <= 1.0 for v in vp_param), "发音参数超出 [0,1]"

    # ── 逐值举证：params 与独立重算的 vocal_control 输出一致 ──
    assert np.allclose(np.array(vp_param, dtype=np.float64),
                       np.round(vp_after.astype(np.float64), 4), atol=1e-4), (
        "消费到的发音参数与模型实际输出不一致（疑似走了硬编码默认）")

    rate_gain = float(vmc.get("rate_gain", 40.0))
    volume_floor = int(vmc.get("volume_floor", 30))
    pitch_gain = float(vmc.get("pitch_gain", 1.0))
    exp_rate = 150 + int(np.clip((float(vp_after[2]) - 0.5) * 2.0 * rate_gain, -10, 10))
    exp_vol = int(np.clip(float(vp_after[1]) * 100.0, volume_floor, 100.0))
    exp_pitch = float(np.clip((float(vp_after[0]) - 0.5) * 2.0 * pitch_gain, -0.5, 0.5))

    assert params["rate"] == exp_rate, f"rate 映射不符: {params['rate']} != {exp_rate}"
    assert params["volume"] == exp_vol, f"volume 映射不符: {params['volume']} != {exp_vol}"
    assert abs(params["pitch"] - exp_pitch) < 1e-6, (
        f"pitch 映射不符: {params['pitch']} != {exp_pitch}`")

    # ── 链路 3：emotion_index 覆盖全部可达情感（不静默落到默认 0）──
    from common.L4_1_models.tts.emotion_modulator import Emotion

    reachable = {e.value for e in Emotion}
    missing = reachable - set(vmc["emotion_index"].keys())
    assert not missing, f"emotion_index 缺失可达情感映射: {missing}"


# ══════════════════════════════════════════════════════════════
# 3'. 优先级：motor_cortex 必须覆盖 identity / self_modulation
# ══════════════════════════════════════════════════════════════

def test_motor_overrides_lower_priority_sources(
        tmp_path, monkeypatch, real_cognitive_vec):
    """开启后 motor 必须成为最高优先级来源（identity 被覆盖）"""
    from common.L4_1_models.neural.special.motor_cortex import MotorCortex

    tts = _make_tts(tmp_path, monkeypatch)

    # 未注册 motor：基线来源必不是 motor_cortex
    base_vmc = _enable_vocal_motor(tts, True)
    base = tts._get_voice_params()
    assert base["source"] != "motor_cortex"
    assert base.get("vocal_params") is None

    # 注册 motor 后：source 必须切换为 motor_cortex
    torch.manual_seed(7)
    motor = MotorCortex(state_dim=STATE_DIM, output_dim=STATE_DIM,
                        vocal_param_dim=VOCAL_PARAM_DIM)
    _register_motor(motor)
    on = tts._get_voice_params()
    assert on["source"] == "motor_cortex", (
        f"motor 未取得最高优先级，source={on['source']!r}")
    assert on.get("vocal_params") is not None


# ══════════════════════════════════════════════════════════════
# 4a. L8 回归：仓库默认 enabled=false 时不消费
# ══════════════════════════════════════════════════════════════

def test_default_disabled_does_not_consume(tmp_path, monkeypatch):
    """vocal_motor_control.enabled=false（仓库默认）→ 零回归，不消费"""
    from common.L4_1_models.neural.special.motor_cortex import MotorCortex

    tts = _make_tts(tmp_path, monkeypatch)
    # 不覆盖开关，直接读真实配置（enabled: false）
    real_vmc = tts._load_voice_yaml().get("vocal_motor_control", {}) or {}
    assert real_vmc.get("enabled", False) is False, "仓库默认应为 disabled（零回归前提）"

    _register_motor(MotorCortex(state_dim=STATE_DIM, output_dim=STATE_DIM,
                                vocal_param_dim=VOCAL_PARAM_DIM))
    assert tts._derive_vocal_motor_params() is None, "默认关闭时不应消费 motor"
    params = tts._get_voice_params()
    assert params["source"] != "motor_cortex"
    assert params.get("vocal_params") is None


# ══════════════════════════════════════════════════════════════
# 4b. L8 回归：enabled=true 但取不到 motor → None 不 crash
# ══════════════════════════════════════════════════════════════

def test_l8_fallback_when_motor_absent(tmp_path, monkeypatch):
    """开启但无 motor 实例 → 优雅降级 None，不 crash，保持前序来源"""
    tts = _make_tts(tmp_path, monkeypatch)
    _enable_vocal_motor(tts, True)
    # 未注册任何 motor
    assert tts._derive_vocal_motor_params() is None
    params = tts._get_voice_params()
    assert params["source"] != "motor_cortex"
