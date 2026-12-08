# -*- coding: utf-8 -*-
"""P278 §6.4 工具调用轨迹记录 — 单元测试

规范来源：docs/validation/P278_工具调用与智能体优化双端专项文档.md
  - §6.4 步骤②「构造工具调用轨迹数据 → SFT → 以任务完成度为可验证奖励做 RLVR」
  - §七 外部交互轨迹 = (state, thought, action=tool_call(参数), observation) × N

用例：
  TR-01 默认关：record_step 空操作、不落盘
  TR-02 开启：落盘一行且字段齐全
  TR-03 可验证奖励：成功=1.0 / 错误=0.0
  TR-04 奖励回灌 UtilitySignal(source=tool_outcome)
  TR-05 截断：超长 state/thought/observation 存预览
  TR-06 L8：落盘路径非法 → 返回 False 不抛
  TR-07 L13 激活报告
  TR-08 接线零回归：工具调用桥接开启轨迹记录后返回文本不变
  TR-09 接线零回归：脚本工具桥接开启轨迹记录后返回文本不变
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("TIANDAO_TOOLCALL_ENABLED", "1")
os.environ.setdefault("TIANDAO_TOOLSCRIPT_ENABLED", "1")

import pytest  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src"))

from common.L4_0_engines.cognitive.tool_trajectory_recorder import (  # noqa: E402
    ToolTrajectoryRecorder,
    record_tool_call_step,
)
from common.L4_0_engines.cognitive.utility_signal import UtilitySignal  # noqa: E402


# ── 测试替身 ──

class _Tool:
    def __init__(self, name: str):
        self.name = name
        self.description = f"{name} 工具"
        self.parameters: list = []


class _StubRegistry:
    def __init__(self):
        self._tools = {"echo": _Tool("echo")}

    def __len__(self):
        return len(self._tools)

    def has_tool(self, name):
        return name in self._tools

    def list_tools(self):
        return list(self._tools.values())

    def execute(self, name, **args):
        return {"ok": True, "echo": args}


class _StubBridge:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def generate_with_intent(self, core, prompt, **kw):
        self.calls.append(prompt)
        i = min(len(self.calls) - 1, len(self.responses) - 1)
        return {"text": self.responses[i]}


_CALL = '<|tool_call_start|>[{"name": "echo", "arguments": {"x": 1}}]<|tool_call_end|>'
_SCRIPT = "<|tool_script_start|>x = tool('echo', x=1)<|tool_script_end|>"


def _lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


@pytest.fixture()
def recorder(tmp_path):
    ToolTrajectoryRecorder.reset_instance()
    rec = ToolTrajectoryRecorder({
        "enabled": True,
        "path": str(tmp_path / "tool_trajectory.jsonl"),
        "signal_source": "tool_outcome",
    })
    yield rec
    ToolTrajectoryRecorder.reset_instance()


# ── 用例 ──

def test_tr01_default_off(tmp_path):
    ToolTrajectoryRecorder.reset_instance()
    rec = ToolTrajectoryRecorder({"enabled": False,
                                  "path": str(tmp_path / "off.jsonl")})
    assert rec.ok is False
    assert rec.record_step("tool_call", "u", "t", "echo", {"x": 1},
                           {"ok": True}) is False
    assert record_tool_call_step("tool_call", "u", "t", "echo", {}, {"ok": 1}) is False
    assert not os.path.exists(str(tmp_path / "off.jsonl"))
    ToolTrajectoryRecorder.reset_instance()


def test_tr02_enabled_writes(recorder):
    assert recorder.record_step("tool_call", "用户问题", "模型思考", "echo",
                                {"x": 1}, {"ok": True, "echo": 1}) is True
    rows = _lines(recorder.path)
    assert len(rows) == 1
    r = rows[0]
    assert r["source"] == "tool_call"
    assert r["state"] == "用户问题"
    assert r["thought"] == "模型思考"
    assert r["action"] == {"tool": "echo", "args": {"x": 1}}
    assert r["observation"] == {"ok": True, "echo": 1}
    assert r["reward"] == 1.0 and r["ok"] is True
    assert isinstance(r["id"], str) and len(r["id"]) == 12


def test_tr03_reward_proxy(recorder):
    recorder.record_step("tool_call", "u", "t", "echo", {}, {"error": "boom"})
    rows = _lines(recorder.path)
    assert rows[-1]["reward"] == 0.0 and rows[-1]["ok"] is False
    recorder.record_step("tool_call", "u", "t", "echo", {}, {"value": 42})
    rows = _lines(recorder.path)
    assert rows[-1]["reward"] == 1.0 and rows[-1]["ok"] is True


def test_tr04_utility_signal(recorder):
    UtilitySignal.reset_instance()
    recorder.record_step("tool_call", "u", "t", "echo", {}, {"ok": 1})
    recorder.record_step("tool_call", "u", "t", "echo", {}, {"error": "x"})
    us = UtilitySignal.get_instance()
    assert us.source_mean("tool_outcome") == pytest.approx(0.5)
    UtilitySignal.reset_instance()


def test_tr05_truncation(tmp_path):
    ToolTrajectoryRecorder.reset_instance()
    rec = ToolTrajectoryRecorder({
        "enabled": True, "path": str(tmp_path / "t.jsonl"),
        "max_state": 8, "max_thought": 8, "max_obs": 12,
    })
    rec.record_step("tool_call", "S" * 100, "T" * 100, "echo", {},
                    {"blob": "Z" * 100})
    r = _lines(rec.path)[0]
    assert r["state"] == "S" * 8
    assert r["thought"] == "T" * 8
    assert r["observation"]["truncated"] is True
    assert r["observation"]["preview"].startswith('{"blob":')
    ToolTrajectoryRecorder.reset_instance()


def test_tr06_l8_no_raise(tmp_path):
    bad = tmp_path / "afile"
    bad.write_text("x", encoding="utf-8")
    ToolTrajectoryRecorder.reset_instance()
    rec = ToolTrajectoryRecorder({"enabled": True, "path": str(bad / "t.jsonl")})
    assert rec.record_step("tool_call", "u", "t", "echo", {}, {"ok": 1}) is False
    assert rec._stats["record_failed"] == 1
    ToolTrajectoryRecorder.reset_instance()


def test_tr07_activation_report(recorder):
    rep = recorder.get_activation_report()
    assert rep["activation"]["ok"] is True
    assert rep["config"]["enabled"] is True
    assert rep["config"]["signal_source"] == "tool_outcome"


def test_tr08_gateway_zero_regression(tmp_path, monkeypatch):
    import common.L4_0_engines.cognitive.tool_call_patch as tcp
    monkeypatch.setattr(tcp, "_ensure_registry", lambda: _StubRegistry())

    ToolTrajectoryRecorder.reset_instance()
    ToolTrajectoryRecorder({"enabled": False, "path": str(tmp_path / "off.jsonl")})
    out_off = tcp.tool_call_gateway(_StubBridge(["最终答复"]), None,
                                    "问题", _CALL)
    assert out_off == "最终答复"
    assert not os.path.exists(str(tmp_path / "off.jsonl"))

    ToolTrajectoryRecorder.reset_instance()
    rec = ToolTrajectoryRecorder({"enabled": True, "path": str(tmp_path / "on.jsonl")})
    out_on = tcp.tool_call_gateway(_StubBridge(["最终答复"]), None,
                                   "问题", _CALL)
    assert out_on == out_off
    rows = _lines(rec.path)
    assert len(rows) == 1
    assert rows[0]["source"] == "tool_call"
    assert rows[0]["action"]["tool"] == "echo"
    assert rows[0]["action"]["args"] == {"x": 1}
    ToolTrajectoryRecorder.reset_instance()


def test_tr09_script_gateway_zero_regression(tmp_path, monkeypatch):
    import common.L4_0_engines.cognitive.tool_script_patch as tsp
    monkeypatch.setattr(tsp, "_ensure_registry", lambda: _StubRegistry())

    ToolTrajectoryRecorder.reset_instance()
    ToolTrajectoryRecorder({"enabled": False, "path": str(tmp_path / "off2.jsonl")})
    out_off = tsp.tool_script_gateway(_StubBridge(["脚本答复"]), None,
                                      "问题", _SCRIPT)
    assert out_off == "脚本答复"
    assert not os.path.exists(str(tmp_path / "off2.jsonl"))

    ToolTrajectoryRecorder.reset_instance()
    rec = ToolTrajectoryRecorder({"enabled": True, "path": str(tmp_path / "on2.jsonl")})
    out_on = tsp.tool_script_gateway(_StubBridge(["脚本答复"]), None,
                                     "问题", _SCRIPT)
    assert out_on == out_off
    rows = _lines(rec.path)
    assert len(rows) == 1
    assert rows[0]["source"] == "tool_script"
    assert rows[0]["action"]["tool"] == "echo"
    assert rows[0]["action"]["args"] == {"x": 1}
    ToolTrajectoryRecorder.reset_instance()
