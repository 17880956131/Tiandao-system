# -*- coding: utf-8 -*-
"""P231 §六 验证 — 脑干延髓稳态 / 本体感觉 D1 回归（呼吸风扇内感受专项）

规范来源: docs/validation/P231_呼吸风扇内感受与整机硬件具身基础专项文档.md §六

用例（§六 表）:
  - D1 回归  : body 含 stress=0.9 → medulla_regulate() 触发 load_reduce；空 body 不触发。
  - D1 连通  : brainstem._body_state() 必须读到 EmbodiedSelfAwareness 的真实身体向量
               （当前 brainstem.py:129 误写 `esa._body_vec`，真实属性是 `esa._body`）。
  - D2 回归  : UnifiedPerceptionSpace().tick() / describe() 可正常执行。
               （已修复：spatial.py 五个通道类实现 + core.py:104 SensorFrame 补全必填参数）
  - D3 回归  : fan_probe.fan_rpm() 只读探测有接口返回 rpm∈[0,∞)、无接口返回 None 且不抛。
  - D4 回归  : 呼吸链路接入（本体 [7] + ESA._body["fan"]）；默认 enabled=false 时零回归。
  - D5 安全  : 呼吸"写"安全护栏验证——默认关零写入路径（不注册设备）；
               只读呼吸链路永不下发写指令；数值硬上限/痛觉反射优先/全程审计层层拦截。
  - D6 双通路: 呼吸主动写通路（fan allowlist + VirtualFanActuator，配置门控注册，默认关）
               + 下意识自动调节层（AutonomicRegulator，纯规则零 LLM，独立于只读 tick）。
               开关：configs/common/hardware/hardware_gateway.yaml → fan_control（enabled 默认 false）。
  - M2 落地  : 运动命令 → HardwareGateway.control 薄桥接（HardwareActionBridge：
               ActionExecutor(MotorCommand) 的"动作"映射为设备写指令）。默认关零回归；
               写目标复用 gateway 全套门控（能量域禁令不可绕过）；异常静默降级。
               开关：configs/common/hardware/hardware_gateway.yaml → action_bridge（enabled 默认 false）。

本文件为 P145 §3.3 验证用例；D1-D4/D5 为只读回归，D6 落地产线（默认关零回归）。
"""
import os
import sys
import math

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import pytest

from common.L4_0_engines.cognitive.brainstem import BrainstemRegulator


@pytest.fixture()
def brainstem():
    """干净的 rule 实现脑干（单例，测试前后重置）。"""
    BrainstemRegulator.reset_instance()
    bs = BrainstemRegulator({
        "enabled": True, "implement": "rule",
        "kan_grid": 8, "clock_seconds": 3600.0,
    })
    assert bs.ok, f"BrainstemRegulator 未激活: {bs.failed_reason}"
    yield bs
    BrainstemRegulator.reset_instance()


# ── D1 回归：规则层（§六 字面断言） ──────────────────────────────────

def test_d1_high_stress_triggers_load_reduce(brainstem):
    """body.stress=0.9 → 触发 load_reduce（类比生物体过载降载）。"""
    r = brainstem.medulla_regulate({"cpu": 0.1, "mem": 0.2,
                                    "battery": 0.9, "temp": 0.3, "stress": 0.9})
    assert r["load_action"] == "reduce"
    assert "load_reduce" in r["actions"]


def test_d1_empty_body_does_not_trigger(brainstem):
    """空 body → 不触发任何调节（§六 ‘空 dict 不触发’ 不变量）。"""
    r = brainstem.medulla_regulate({})
    assert r["thermal_action"] == "normal"
    assert r["battery_action"] == "normal"
    assert r["load_action"] == "normal"
    assert r["actions"] == []


def test_d1_rule_thresholds(brainstem):
    """三条阈值规则各自成立。"""
    assert brainstem.medulla_regulate({"temp": 0.9})["thermal_action"] == "throttle"
    assert brainstem.medulla_regulate({"battery": 0.1})["battery_action"] == "conserve"
    assert brainstem.medulla_regulate({"cpu": 0.9})["load_action"] == "reduce"


# ── D1 连通：缺陷探针（当前必红，修复后转绿） ────────────────────────

def test_d1_body_state_wired_to_esa(brainstem):
    """D1 探针：_body_state() 必须读到 EmbodiedSelfAwareness 的真实 5 维身体向量。

    现状 brainstem.py:129 读 `esa._body_vec`（不存在）→ 恒 None；
    真实属性是 `esa._body`（embodied_self_awareness.py:44/106）。
    修复前本用例失败 = D1 实锤；修复后应返回
    {cpu, mem, battery, temp, stress}。
    """
    state = brainstem._body_state()
    assert state is not None, (
        "D1 未修复：brainstem._body_state() 返回 None "
        "（brainstem.py:129 用了不存在的 esa._body_vec，应为 esa._body）")
    assert set(state) == {"cpu", "mem", "battery", "temp", "stress"}
    assert all(isinstance(v, float) for v in state.values())


# ── RAS / 脑桥：不崩 + 能量单调（顺带回归） ─────────────────────────

def test_ras_gain_energy_monotonic(brainstem):
    """energy = 1 - stress 单调：低压力增益 > 高压力增益。"""
    hi = brainstem.ras_gain(coherence=0.8, entropy=1.0, mode="awake",
                            body={"stress": 0.0})
    lo = brainstem.ras_gain(coherence=0.8, entropy=1.0, mode="awake",
                            body={"stress": 0.9})
    assert 0.0 <= lo < hi <= 1.0


def test_pons_rhythm_range(brainstem):
    """脑桥节律公式 pons_rhythm(p) = 0.5 + 0.4·sin(2πp)，真值域 [0.1, 0.9]。"""
    for p in (0.0, 0.25, 0.5, 0.75):
        v = brainstem.pons_rhythm(p)
        assert 0.1 - 1e-9 <= v <= 0.9 + 1e-9
        assert abs(v - (0.5 + 0.4 * math.sin(2 * math.pi * p))) < 1e-9


def test_regulate_no_crash(brainstem):
    r = brainstem.regulate()
    assert {"ras_gain", "pons_gain", "medulla"} <= set(r)


# ── D2 回归：UnifiedPerceptionSpace tick/describe 可执行（已修复） ────

def test_d2_perception_space_tick_no_crash():
    """D2 回归：UnifiedPerceptionSpace().tick() 不抛异常。

    修复前失败 = D2 实锤（通道类为存根 + core.py:104 SensorFrame 缺必填参数）；
    修复后正常返回 SensorFrame。
    """
    from common.L4_0_engines.cognitive.perception_space.unified.perception.space.core import (
        UnifiedPerceptionSpace,
    )
    UnifiedPerceptionSpace().tick()


def test_d2_describe_contains_proprio():
    """D2 回归：describe() 含 '[本体]' 且不崩。"""
    from common.L4_0_engines.cognitive.perception_space.unified.perception.space.core import (
        UnifiedPerceptionSpace,
    )
    assert "[本体]" in UnifiedPerceptionSpace().describe()


# ── D3 回归：只读风扇探测（fan_probe） ──────────────────────────────

def _fan_probe():
    from common.L4_0_engines.hardware.sensors.sensor.pool import fan_probe
    return fan_probe


def test_d3_fan_rpm_returns_rpm_or_none_without_crash():
    """D3 回归：fan_rpm() 有接口 → rpm∈[0,∞)；无接口 → None；任何情况不抛。

    §六 验证行：‘有风扇接口环境返回 rpm∈[0,∞)；无接口环境返回 None 且不抛’。
    只读探测，未修改产线行为。
    """
    probe = _fan_probe()
    v = probe.fan_rpm()
    assert v is None or (isinstance(v, float) and v >= 0.0)


def test_d3_fan_norm_none_and_illegal_are_none():
    """D3 回归：无法取得转速（None/负/非法）→ 归一化 None（诚实标注，不伪造）。"""
    probe = _fan_probe()
    assert probe.fan_norm(None) is None
    assert probe.fan_norm(-1.0) is None
    assert probe.fan_norm("abc") is None


def test_d3_fan_norm_clamps_to_unit_interval():
    """D3 回归：rpm/max → [0,1] 并截断。"""
    probe = _fan_probe()
    assert probe.fan_norm(0.0, 6000.0) == 0.0
    assert abs(probe.fan_norm(3000.0, 6000.0) - 0.5) < 1e-9
    assert probe.fan_norm(9000.0, 6000.0) == 1.0


def test_d3_config_default_disabled():
    """D3/D4 Rule E 回归：configs/model/sensory/interoception.yaml 默认 enabled=false。"""
    probe = _fan_probe()
    cfg = probe.load_interoception_cfg()
    assert isinstance(cfg, dict)
    assert cfg.get("enabled", False) is False
    assert probe.is_enabled() is False


# ── D4 回归：呼吸链路接入 + 零回归 ─────────────────────────────────

def test_d4_set_fan_norm_feeds_proprio_dim7():
    """D4 回归：set_fan_norm() 回填本体 [7]（关=0.0，开=归一化值）。"""
    from common.L4_0_engines.cognitive.perception_space.unified.spatial import (
        _ProprioChannel,
    )
    ch = _ProprioChannel()
    ch.set_fan_norm(None)
    assert ch._fan_norm == 0.0
    ch.set_fan_norm(0.5)
    assert abs(ch._fan_norm - 0.5) < 1e-9


def test_d4_disabled_zero_regression_no_producer():
    """D4 零回归：enabled=false 时 tick() 不触碰风扇，fan_speed_rpm 保持 None、proprio[7]=0。"""
    from common.L4_0_engines.cognitive.perception_space.unified.perception.space.core import (
        UnifiedPerceptionSpace,
    )
    ups = UnifiedPerceptionSpace()
    assert ups._breathing_enabled is False
    sf = ups.tick()
    assert sf.fan_speed_rpm is None
    assert ups.proprio._fan_norm == 0.0


def test_d4_esa_body_carries_fan_key():
    """D4 回归：ESA._body 携带 'fan' 键（关闭时为 None），激活报告含该字段。"""
    from common.L4_0_engines.cognitive.embodied_self_awareness import (
        EmbodiedSelfAwareness,
    )
    esa = EmbodiedSelfAwareness()
    assert esa._breathing_enabled is False
    assert "fan" in esa.get_activation_report()["body"]


# ── D5 安全：呼吸"写"护栏验证（默认关 + 多重门控，防"把自己搞炸"） ──
#
# 用户关切：模型控制自己的呼吸会不会把系统搞炸。
# 结论：**默认炸不了**。写通路默认关闭（fan_control.enabled=false → 不注册 fan
# 设备 → 写请求止于「设备不存在」，实际不通）；即便显式开启，仍有多重门控：
# (a) 数值硬上限（白名单绝对外层上限 0..100 + 实例 config max_pwm 再收紧）；
# (b) 痛觉反射优先阻断（最高优先级，先于一切）；(c) 全程审计留痕。
# 下列用例逐条验证：默认关零回归 / 只读链路永不下发写 / 门控顺序与硬上限。

def _hw():
    """硬件网关模块（唯一控制下行入口）。"""
    from common.L0_0_adapters.hardware.gateway import hardware_gateway
    return hardware_gateway


def test_d5_no_fan_write_path_in_production():
    """D5 核心不变量：默认配置（fan_control.enabled=false）→ 模型无法写"呼吸"。

    白名单=「能力登记」（静态在册，含绝对外层硬上限 0..100，作兜底）；真正的
    开关是**设备注册**：默认关 → 不注册 fan 设备 → 写请求止于「设备不存在」
    （ok=False）。故产线默认下 fan 写路径实际不通，零回归。
    """
    hw = _hw()
    assert "fan" in hw._ALLOWED_CONTROL, "fan 能力应静态登记（含绝对外层硬上限）"
    gw = hw.HardwareGateway()
    res = gw.control("fan", "set_speed", {"pwm": 1.0})
    assert res["ok"] is False
    assert "不存在" in res["error"]
    names = {d["name"] for d in gw.scan_devices()["devices"]}
    assert "fan" not in names


def test_d5_rejected_write_is_audited():
    """D5 全程审计：被拒的写尝试必须留痕（device/action/ok/reason）。"""
    hw = _hw()
    gw = hw.HardwareGateway()
    gw.control("fan", "set_speed", {"pwm": 100.0})
    audit = gw.get_audit()
    assert any(e["device"] == "fan" and e["ok"] is False
               and "不存在" in (e.get("reason") or "") for e in audit)


def test_d5_readonly_breathing_never_issues_control(monkeypatch):
    """D5 只读隔离：开启呼吸采集后 tick() 不得触发任何控制下行（写）。

    任何对 HardwareGateway.control 的调用都会被记录；呼吸链路 tick() 不得产生调用。
    """
    hw = _hw()
    calls = []

    def _spy(self, device, action, params=None):
        calls.append((device, action))
        return {"ok": False, "error": "spy"}

    monkeypatch.setattr(hw.HardwareGateway, "control", _spy)
    from common.L4_0_engines.cognitive.perception_space.unified.perception.space.core import (
        UnifiedPerceptionSpace,
    )
    ups = UnifiedPerceptionSpace()
    ups._breathing_enabled = True
    ups.tick()
    assert calls == [], f"只读呼吸链路不应下发写指令，却被调用: {calls}"


def test_d5_hard_ceiling_rejects_over_range(monkeypatch):
    """D5 数值硬上限：即便登记风扇白名单，超硬上限的写值仍被拒。

    仅测试内存注入假设白名单（monkeypatch 可回滚，不改产线）：
    设定 pwm∈[0,60] 硬上限 → pwm=100 必须被参数门控拒绝（"超出范围"）。
    """
    hw = _hw()
    gw = hw.HardwareGateway()
    monkeypatch.setitem(hw._ALLOWED_CONTROL, "fan",
                        {"set_speed": {"pwm": (0.0, 60.0)}})
    gw._devices["fan"] = {"type": "actuator", "modality": "cooling",
                          "channel": "open_protocol", "instance": object(),
                          "description": "假设风扇（仅测试内存）"}
    over = gw.control("fan", "set_speed", {"pwm": 100.0})
    assert over["ok"] is False and "范围" in over["error"]
    within = gw.control("fan", "set_speed", {"pwm": 30.0})
    assert "范围" not in (within.get("error") or ""), "合法值不应被范围门控拒绝"


def test_d5_reflex_block_precedes_allowlist(monkeypatch):
    """D5 痛觉反射优先：反射激活时，写指令在白名单门控之前即被阻断。

    证明门控顺序：痛觉反射（最高优先级）先于动作白名单。即便风扇已登记白名单，
    反射阻断仍先行拦截（返回 reflex_blocked=True）。
    """
    hw = _hw()
    from common.L4_0_engines.cognitive.nociception import NociceptionEngine
    gw = hw.HardwareGateway()
    monkeypatch.setitem(hw._ALLOWED_CONTROL, "fan",
                        {"set_speed": {"pwm": (0.0, 60.0)}})
    gw._devices["fan"] = {"type": "actuator", "modality": "cooling",
                          "channel": "open_protocol", "instance": object(),
                          "description": "假设风扇（仅测试内存）"}
    monkeypatch.setattr(NociceptionEngine, "is_reflex_blocked",
                        lambda self, action: True)
    res = gw.control("fan", "set_speed", {"pwm": 30.0})
    assert res["ok"] is False
    assert res.get("reflex_blocked") is True
    assert "痛觉反射阻断" in res["error"]


# ── D6 双通路：呼吸主动写通路 + 下意识自动调节层（落地产线，默认关） ──
#
# 用户决策（双通路）：既给模型「主动控制呼吸」的写通路，也加「下意识自动调节」层。
# 两条通路共用同一个 fan 设备 + 同一套门控，开关：configs/common/hardware/hardware_gateway.yaml
# → fan_control.enabled（默认 false → 零回归）。
# 通路：模型/自动层 → gateway.control("fan","set_speed") → 门控 → VirtualFanActuator
#       → read_sensor("fan") 回读（反馈上行）。

def _fan_cfg(enabled=True, max_pwm=60.0, auto_enabled=False, target_max_pwm=40.0):
    """构造 hardware_gateway 配置片段（fan_control 段，含 autonomic 子开关）。"""
    return {"fan_control": {
        "enabled": enabled, "backend": "virtual", "max_pwm": max_pwm,
        "autonomic": {"enabled": auto_enabled, "interval_s": 5.0,
                      "target_max_pwm": target_max_pwm}}}


def test_d6_config_file_default_disabled():
    """D6 Rule E：configs/common/hardware/hardware_gateway.yaml 的 fan_control 默认 enabled=false。"""
    from common.L0_0_adapters.hardware.gateway.hardware_gateway import _load_fan_cfg
    fc = _load_fan_cfg({})
    assert isinstance(fc, dict)
    assert fc.get("enabled", False) is False
    assert (fc.get("autonomic") or {}).get("enabled", False) is False


def test_d6_default_off_no_fan_device_registered():
    """D6 默认关零回归：未启用 fan_control → 不注册 fan 设备，scan 无 fan。

    白名单作为「能力登记」静态在册（外层硬上限兜底），但设备未注册 →
    主动写指令止于「设备不存在」（写路径实际不通）。
    """
    hw = _hw()
    gw = hw.HardwareGateway()
    names = {d["name"] for d in gw.scan_devices()["devices"]}
    assert "fan" not in names
    res = gw.control("fan", "set_speed", {"pwm": 30.0})
    assert res["ok"] is False
    assert "不存在" in res["error"]


def test_d6_enabled_registers_virtual_fan_actuator():
    """D6 主动写通路：启用 fan_control → 注册 fan 设备（虚拟执行体）。"""
    hw = _hw()
    gw = hw.HardwareGateway(_fan_cfg(enabled=True))
    names = {d["name"] for d in gw.scan_devices()["devices"]}
    assert "fan" in names
    assert hasattr(hw, "VirtualFanActuator"), "VirtualFanActuator 未定义"


def test_d6_active_write_within_ceiling_succeeds_and_audited():
    """D6 主动写通路：合法 pwm(=30 ≤ 硬上限 60) → 成功 + 审计留痕(ok=True)。"""
    hw = _hw()
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    res = gw.control("fan", "set_speed", {"pwm": 30.0})
    assert res["ok"] is True
    audit = gw.get_audit()
    assert any(e["device"] == "fan" and e["action"] == "set_speed"
               and e["ok"] is True for e in audit)


def test_d6_hard_ceiling_rejects_over_config_max():
    """D6 数值硬上限：pwm 超 config max_pwm → 被拒（"范围"）；边界值放行。"""
    hw = _hw()
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    over = gw.control("fan", "set_speed", {"pwm": 80.0})
    assert over["ok"] is False and "范围" in over["error"]
    edge = gw.control("fan", "set_speed", {"pwm": 60.0})
    assert edge["ok"] is True


def test_d6_feedback_uplink_read_sensor_returns_speed():
    """D6 反馈上行：read_sensor("fan") 回读当前 pwm（写后反馈通路成立）。"""
    hw = _hw()
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    gw.control("fan", "set_speed", {"pwm": 25.0})
    fb = gw.read_sensor("fan")
    assert fb is not None and abs(float(fb["pwm"]) - 25.0) < 1e-6


def test_d6_reflex_block_precedes_fan_write(monkeypatch):
    """D6 痛觉反射优先：反射关闭时 fan 写通路本身可用；反射激活 → 即便值合法仍阻断。

    先行证明「反射未激活 → 写通路通畅」，再对比「反射激活 → 阻断」，
    方能证明：阻断来自痛觉反射而非白名单/设备门控（反射优先级最高）。
    """
    hw = _hw()
    from common.L4_0_engines.cognitive.nociception import NociceptionEngine
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    ok = gw.control("fan", "set_speed", {"pwm": 30.0})
    assert ok["ok"] is True, "反射未激活时 fan 写通路应可用（否则无法证明是反射在阻断）"
    monkeypatch.setattr(NociceptionEngine, "is_reflex_blocked",
                        lambda self, action: True)
    res = gw.control("fan", "set_speed", {"pwm": 30.0})
    assert res["ok"] is False and res.get("reflex_blocked") is True


def test_d6_autonomic_regulator_default_disabled():
    """D6 下意识层默认关：fan_control.autonomic.enabled=false → 不生效。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway import AutonomicRegulator
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, auto_enabled=False))
    reg = AutonomicRegulator(gw, gw._cfg.get("fan_control"))
    assert reg.enabled is False
    assert reg.step(stress=0.9, force=True).get("skipped") == "disabled"


def test_d6_autonomic_regulator_requires_master_switch():
    """D6 依赖主开关：autonomic.enabled=true 但 fan_control.enabled=false → 不生效。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway import AutonomicRegulator
    gw = hw.HardwareGateway(_fan_cfg(enabled=False, auto_enabled=True))
    reg = AutonomicRegulator(gw, gw._cfg.get("fan_control"))
    assert reg.enabled is False


def test_d6_autonomic_regulator_drives_fan_by_body_stress():
    """D6 下意识层：按身体 stress 比例下发 fan set_speed（纯规则，零 LLM）。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway import AutonomicRegulator
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0,
                                     auto_enabled=True, target_max_pwm=40.0))
    reg = AutonomicRegulator(gw, gw._cfg.get("fan_control"))
    assert reg.enabled is True
    assert reg.step(stress=1.0, force=True)["ok"] is True
    assert abs(float(gw.read_sensor("fan")["pwm"]) - 40.0) < 1e-6
    reg.step(stress=0.5, force=True)
    assert abs(float(gw.read_sensor("fan")["pwm"]) - 20.0) < 1e-6


def test_d6_autonomic_regulator_reads_esa_body():
    """D6 数据源：未显式给 stress 时从 EmbodiedSelfAwareness 身体态读取（非伪造）。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway import AutonomicRegulator
    from common.L4_0_engines.cognitive.embodied_self_awareness import (
        EmbodiedSelfAwareness,
    )
    esa = EmbodiedSelfAwareness.get_instance()
    body = dict(getattr(esa, "_body", None) or {})
    body["stress"] = 0.5
    esa._body = body
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0,
                                     auto_enabled=True, target_max_pwm=40.0))
    reg = AutonomicRegulator(gw, gw._cfg.get("fan_control"))
    assert reg.step(force=True)["ok"] is True
    assert abs(float(gw.read_sensor("fan")["pwm"]) - 20.0) < 1e-6


def test_d6_autonomic_independent_of_readonly_tick(monkeypatch):
    """D6 独立性：只读呼吸 tick() 不写；写只由 AutonomicRegulator 触发。"""
    hw = _hw()
    calls = []
    orig = hw.HardwareGateway.control

    def _spy(self, device, action, params=None):
        calls.append((device, action))
        return orig(self, device, action, params)

    monkeypatch.setattr(hw.HardwareGateway, "control", _spy)
    from common.L4_0_engines.cognitive.perception_space.unified.perception.space.core import (
        UnifiedPerceptionSpace,
    )
    ups = UnifiedPerceptionSpace()
    ups._breathing_enabled = True
    ups.tick()
    assert calls == [], f"只读 tick 不应下发写指令，却被调用: {calls}"
    from common.L0_0_adapters.hardware.gateway import AutonomicRegulator
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, auto_enabled=True))
    reg = AutonomicRegulator(gw, gw._cfg.get("fan_control"))
    reg.step(stress=0.5, force=True)
    assert ("fan", "set_speed") in calls


# ── D7 能量域禁令：宿主电源/电池/供电 = 只读内感受（代码级硬拒绝，不可配置关闭） ──
#
# 用户关切：即便内核级打通，也最怕模型"不小心把自己搞爆炸/控制心跳（把电池搞爆）"。
# 已核查 _ALLOWED_CONTROL 无宿主电源/电池动作（唯一 power 是手机 keyevent 参数值，
# 网关里的 battery 是 VirtualDroneActuator 遥测）。本组验证：即便未来误登记该目标，
# control() 门控 0 也会硬拒绝 + 审计，且不可经配置关闭。详见专项文档 §15.4。

def _energy_cfg(extra_deny=None, read_only=True):
    """构造 hardware_gateway 配置片段（energy_domain 段）。"""
    return {"energy_domain": {"read_only": read_only,
                              "extra_deny": list(extra_deny or [])}}


def test_d7_guard_predicate_only_matches_device_action():
    """D7 谓词：只匹配 device/action 名，不匹配参数值（不误伤手机电源键）。"""
    hw = _hw()
    assert hw._is_energy_domain("host_power", "set") is True
    assert hw._is_energy_domain("battery", "charge") is True
    assert hw._is_energy_domain("电源", "关机") is True
    # device/action 合法，仅参数值含 power（受控非宿主外设）→ 不判能量域
    assert hw._is_energy_domain("phone", "keyevent") is False


def test_d7_host_power_rejected_as_gate0():
    """D7 核心：宿主电源目标被门控 0 硬拒绝（即使不在 allowlist 也走能量域分支）。"""
    hw = _hw()
    gw = hw.HardwareGateway()
    res = gw.control("host_power", "set_voltage", {"v": 5.0})
    assert res["ok"] is False
    assert res.get("energy_domain_blocked") is True
    assert "能量域禁令" in res["error"]


def test_d7_battery_charge_rejected_and_audited():
    """D7 审计：宿主电池充电动作被拒绝且留痕（reason 含"能量域禁令"）。"""
    hw = _hw()
    gw = hw.HardwareGateway()
    res = gw.control("battery", "charge", {})
    assert res["ok"] is False and res.get("energy_domain_blocked") is True
    reasons = [a.get("reason") for a in gw._audit]
    assert any(r and "能量域禁令" in r for r in reasons)


def test_d7_guard_unconditional_even_if_read_only_false():
    """D7 不可松动：read_only=false 也照样拒绝（配置非开关，禁令恒定生效）。"""
    hw = _hw()
    gw = hw.HardwareGateway(_energy_cfg(read_only=False))
    res = gw.control("host_power", "shutdown", {})
    assert res["ok"] is False and res.get("energy_domain_blocked") is True


def test_d7_extra_deny_only_tightens():
    """D7 只加严：extra_deny 追加词可收紧（本机特有供电动作名亦被拒）。"""
    hw = _hw()
    gw = hw.HardwareGateway(_energy_cfg(extra_deny=["mymotor"]))
    res = gw.control("mymotor", "spin", {})
    assert res["ok"] is False and res.get("energy_domain_blocked") is True


def test_d7_phone_power_keyevent_not_energy_blocked():
    """D7 例外：手机电源键（参数值 power）不被能量域禁令误伤（走常规设备门控）。"""
    hw = _hw()
    gw = hw.HardwareGateway()
    res = gw.control("phone", "keyevent", {"code": "power"})
    assert res.get("energy_domain_blocked") is None
    assert res["ok"] is False  # 未注册 phone（无 ADB）→ 止于设备不存在，非能量域拒绝


def test_d7_config_file_defaults_and_extra_deny():
    """D7 Rule E：configs/common/hardware/hardware_gateway.yaml 的 energy_domain 默认只读、extra_deny 为空表。"""
    from common.L0_0_adapters.hardware.gateway.hardware_gateway import _load_energy_cfg
    ec = _load_energy_cfg({})
    assert ec.get("read_only") is True
    assert isinstance(ec.get("extra_deny"), list)


# ── M2 行动落地硬件：运动命令 → HardwareGateway.control 桥接（默认关，门控复用） ──
#
# 目标（P231 §十一 M2）：把 ActionExecutor(MotorCommand) 的"动作"真正作用到设备。
# 桥接只做「命令 → (device, action, params)」映射并转交 gateway.control，安全门控全部
# 复用（能量域禁令/痛觉反射/动作白名单/参数硬上限/世界模型/审计），绝不绕过 gateway。
# 开关：configs/common/hardware/hardware_gateway.yaml → action_bridge.enabled（默认 false → 零回归）。

def _cmd(trigger="rest", confidence=0.5, mode=None):
    """构造运动命令（MotorCommand，桥接读取其 action_trigger/confidence）。"""
    from common.L4_1_models.neural.special._types import MotorCommand, MotorMode
    return MotorCommand(mode=mode or MotorMode.INTERNAL, content="",
                        confidence=confidence, action_trigger=trigger,
                        expected_reward=0.0)


def _bridge_cfg(enabled=True, mapping=None):
    """构造 action_bridge 配置片段（桥接开关 + 映射表）。"""
    return {"action_bridge": {"enabled": enabled, "map": dict(mapping or {})}}


def _fan_map(trigger="rest", scale=50.0):
    """rest → fan set_speed，pwm 由命令 confidence × scale 驱动。"""
    return {trigger: {"device": "fan", "action": "set_speed",
                      "params": {"pwm": {"from": "confidence", "scale": scale}}}}


def test_m2_config_file_default_disabled():
    """M2 Rule E：configs/common/hardware/hardware_gateway.yaml 的 action_bridge 默认 enabled=false、map 空。"""
    from common.L0_0_adapters.hardware.gateway.action_bridge import _load_bridge_cfg
    bc = _load_bridge_cfg({})
    assert bc.get("enabled", False) is False
    assert bc.get("map") == {}


def test_m2_default_off_zero_regression():
    """M2 默认关零回归：未启用 → forward() 恒 None，且永不构造 gateway（零副作用）。"""
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    br = HardwareActionBridge(_bridge_cfg(enabled=False, mapping=_fan_map()))
    assert br.enabled is False
    assert br.forward(_cmd("rest")) is None
    assert br._gateway is None, "默认关时不得构造 gateway"
    assert br.get_stats()["forwarded"] == 0


def test_m2_enabled_but_unmapped_action_skipped():
    """M2 未映射不下发：开启但映射表为空 → forward() None（不触碰硬件）。"""
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    br = HardwareActionBridge(_bridge_cfg(mapping={}))
    assert br.enabled is True
    assert br.forward(_cmd("dance")) is None


def test_m2_mapped_action_forwards_and_writes_through():
    """M2 落地：映射 rest→fan set_speed（pwm 由 confidence 驱动）→ 写穿到风扇并回读。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    br = HardwareActionBridge(_bridge_cfg(mapping=_fan_map(scale=50.0)), gateway=gw)
    res = br.forward(_cmd("rest", confidence=0.6))  # pwm = 0.6 × 50 = 30
    assert res is not None and res["ok"] is True
    assert abs(float(gw.read_sensor("fan")["pwm"]) - 30.0) < 1e-6
    assert br.get_stats()["forwarded"] == 1


def test_m2_literal_param_passthrough():
    """M2 字面量参数：params 为固定值（非 from）→ 原样下发。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    mp = {"rest": {"device": "fan", "action": "set_speed", "params": {"pwm": 20.0}}}
    br = HardwareActionBridge(_bridge_cfg(mapping=mp), gateway=gw)
    assert br.forward(_cmd("rest"))["ok"] is True
    assert abs(float(gw.read_sensor("fan")["pwm"]) - 20.0) < 1e-6


def test_m2_hard_ceiling_still_applies_to_bridge():
    """M2 硬上限继承：桥接下发的值仍受实例 max_pwm 收紧 → 超限被拒（"范围"）。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    br = HardwareActionBridge(_bridge_cfg(mapping=_fan_map(scale=100.0)), gateway=gw)
    res = br.forward(_cmd("rest", confidence=1.0))  # pwm = 100 > max_pwm 60
    assert res["ok"] is False and "范围" in res["error"]
    assert br.get_stats()["blocked"] == 1


def test_m2_energy_domain_cannot_be_bypassed():
    """M2 安全核心：即便把动作映射到宿主电源目标，门控 0 仍硬拒（桥接无法绕过）。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    gw = hw.HardwareGateway()
    mp = {"internal": {"device": "host_power", "action": "set_voltage",
                       "params": {"v": 5.0}}}
    br = HardwareActionBridge(_bridge_cfg(mapping=mp), gateway=gw)
    res = br.forward(_cmd("internal"))
    assert res is not None and res["ok"] is False
    assert res.get("energy_domain_blocked") is True


def test_m2_forwarded_write_is_audited():
    """M2 审计留痕：经桥接下发的写指令在 gateway 审计中留痕（ok=True）。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    br = HardwareActionBridge(_bridge_cfg(mapping=_fan_map(scale=50.0)), gateway=gw)
    br.forward(_cmd("rest", confidence=0.4))  # pwm 20
    assert any(e["device"] == "fan" and e["action"] == "set_speed"
               and e["ok"] is True for e in gw.get_audit())


def test_m2_incomplete_mapping_returns_none():
    """M2 配置不完整：映射缺 device/action → resolve None → forward None（不下发）。"""
    hw = _hw()
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge
    gw = hw.HardwareGateway(_fan_cfg(enabled=True, max_pwm=60.0))
    mp = {"rest": {"device": "fan"}}  # 缺 action
    br = HardwareActionBridge(_bridge_cfg(mapping=mp), gateway=gw)
    assert br.forward(_cmd("rest")) is None


def test_m2_gateway_exception_degrades_gracefully():
    """M2 L8 优雅降级：网关异常 → forward 返回 None，绝不向上抛（仿真闭环零回归）。"""
    from common.L0_0_adapters.hardware.gateway.action_bridge import HardwareActionBridge

    class _BoomGateway:
        def control(self, device, action, params=None):
            raise RuntimeError("boom")

    br = HardwareActionBridge(_bridge_cfg(mapping=_fan_map()), gateway=_BoomGateway())
    assert br.forward(_cmd("rest")) is None
    assert br.get_stats()["skipped"] == 1
