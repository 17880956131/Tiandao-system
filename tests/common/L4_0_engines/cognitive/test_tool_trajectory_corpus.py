# -*- coding: utf-8 -*-
"""P278 §6.4 工具调用轨迹语料读取端 — 单元测试

规范来源：docs/validation/P278_工具调用与智能体优化双端专项文档.md
  - §6.4 步骤②「构造工具调用轨迹数据 → SFT → 以任务完成度为可验证奖励做 RLVR」
  - §七 外部交互轨迹 = (state, thought, action=tool_call(参数), observation) × N

用例：
  TC-01 默认关：不读盘、不采样（零成本空操作）
  TC-02 开启：读回账本，字段齐全
  TC-03 去重：重复 id 只收一条
  TC-04 奖励门：min_reward 过滤
  TC-05 成功门：success_only 过滤
  TC-06 池上限：max_pool 截断（丢最旧）
  TC-07 SFT 形状样本：context/thought/target/reward/ok/id
  TC-08 可验证奖励统计：mean/success_rate/by_tool/by_source
  TC-09 L8：账本缺失 → 空池；损坏行 → 跳过，不抛
  TC-10 读写闭环：ToolTrajectoryRecorder 写 → ToolTrajectoryCorpus 读回逐字一致
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src"))

import pytest  # noqa: E402

from common.L4_0_engines.cognitive.tool_trajectory_corpus import (  # noqa: E402
    ToolTrajectoryCorpus,
)
from common.L4_0_engines.cognitive.tool_trajectory_recorder import (  # noqa: E402
    ToolTrajectoryRecorder,
)


def _write(path, rows):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _row(rid, reward=1.0, ok=True, tool="echo", source="tool_call", state="u"):
    return {
        "time": "2026-09-13 10:00:00", "source": source, "round": 0,
        "state": state, "thought": "t",
        "action": {"tool": tool, "args": {"x": 1}},
        "observation": {"ok": ok}, "reward": reward, "ok": ok, "id": rid,
    }


@pytest.fixture(autouse=True)
def _isolate():
    ToolTrajectoryCorpus.reset_instance()
    ToolTrajectoryRecorder.reset_instance()
    yield
    ToolTrajectoryCorpus.reset_instance()
    ToolTrajectoryRecorder.reset_instance()


# ── 用例 ──

def test_tc01_default_off(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row("a"), _row("b")])
    c = ToolTrajectoryCorpus({"enabled": False, "path": str(p)})
    assert c.ok is False
    assert c.size == 0
    assert c.sample() is None
    assert c.sample_sft() is None


def test_tc02_enabled_reads(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row("a"), _row("b")])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p)})
    assert c.ok is True
    assert c.size == 2
    rec = c.sample()
    assert rec["action"] == {"tool": "echo", "args": {"x": 1}}
    assert rec["state"] == "u"


def test_tc03_dedupe_by_id(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row("dup"), _row("dup"), _row("other")])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p)})
    assert c.size == 2
    assert c._stats["rejected_dup"] == 1


def test_tc04_min_reward_gate(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row("a", reward=1.0), _row("b", reward=0.0)])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p), "min_reward": 0.5})
    assert c.size == 1
    assert c._stats["rejected_reward"] == 1


def test_tc05_success_only_gate(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row("a", ok=True), _row("b", ok=False, reward=0.0)])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p), "success_only": True})
    assert c.size == 1
    assert c._stats["rejected_ok"] == 1


def test_tc06_max_pool(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row(f"r{i}") for i in range(10)])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p), "max_pool": 3})
    assert c.size == 3
    ids = [r["id"] for r in c.iter_records()]
    assert ids == ["r7", "r8", "r9"]


def test_tc07_sample_sft_shape(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [_row("a")])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p)})
    sft = c.sample_sft()
    assert sft["context"] == "u"
    assert sft["thought"] == "t"
    assert sft["target"] == '{"tool": "echo", "args": {"x": 1}}'
    assert sft["reward"] == 1.0 and sft["ok"] is True
    assert sft["id"] == "a"


def test_tc08_reward_stats(tmp_path):
    p = tmp_path / "corpus.jsonl"
    _write(p, [
        _row("a", reward=1.0, ok=True, tool="echo", source="tool_call"),
        _row("b", reward=0.0, ok=False, tool="echo", source="tool_script"),
        _row("c", reward=1.0, ok=True, tool="read", source="tool_call"),
    ])
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(p)})
    st = c.reward_stats()
    assert st["count"] == 3
    assert st["mean"] == pytest.approx(2.0 / 3.0)
    assert st["success_rate"] == pytest.approx(2.0 / 3.0)
    assert st["by_tool"] == {"echo": 2, "read": 1}
    assert st["by_source"] == {"tool_call": 2, "tool_script": 1}


def test_tc09_l8_no_raise(tmp_path):
    c = ToolTrajectoryCorpus({"enabled": True, "path": str(tmp_path / "missing.jsonl")})
    assert c.size == 0
    assert c.reward_stats()["count"] == 0

    bad = tmp_path / "bad.jsonl"
    with open(bad, "w", encoding="utf-8") as f:
        f.write("{not json\n\n")
        f.write(json.dumps(_row("good")) + "\n")
    ToolTrajectoryCorpus.reset_instance()
    c2 = ToolTrajectoryCorpus({"enabled": True, "path": str(bad)})
    assert c2.size == 1
    assert c2._stats["skipped_bad"] == 1


def test_tc10_write_read_closed_loop(tmp_path):
    p = str(tmp_path / "loop.jsonl")
    rec = ToolTrajectoryRecorder({"enabled": True, "path": p,
                                  "signal_source": "tool_outcome"})
    rec.record_step("tool_call", "用户问题", "模型思考", "echo",
                    {"x": 1}, {"ok": True, "echo": 1})
    rec.record_step("tool_call", "用户问题", "模型思考", "echo",
                    {}, {"error": "boom"})

    c = ToolTrajectoryCorpus({"enabled": True, "path": p})
    assert c.size == 2
    stats = c.reward_stats()
    assert stats["count"] == 2
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["success_rate"] == pytest.approx(0.5)
    assert stats["by_tool"] == {"echo": 2}
    sft = c.sample_sft()
    assert sft["context"] == "用户问题"
    assert sft["thought"] == "模型思考"
    assert '"tool": "echo"' in sft["target"]
