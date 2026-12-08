# -*- coding: utf-8 -*-
"""[政务助手闭环] 本地政务助手最小闭环真实测试（无 mock，全部基于三份真实政策原文）。

覆盖：BM25 真实检索、三态（支持/矛盾/未找到）、验证闸门（verified 才进经验、
falsified 压下剔除）、2023 vs 2026 真实版本冲突按最新发文裁决、禁止自证（纯标准库）。
"""
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from common.L3_0_base.loop import civic_assistant as ca_mod
from common.L3_0_base.loop.civic_assistant import (
    CivicAssistantLoop,
    CivicVoiceEntry,
    answer,
    answer_voice,
    build_tool_def,
    build_voice_tool_def,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
REAL_VOICE_WAV = REPO_ROOT / "data/datasets/audio/ser/corpus/angry_exclamation_0.wav"
REAL_SPEAKER_WAV = REPO_ROOT / "data/datasets/audio/speaker/corpus/speaker_0_low_1.wav"
requires_real_voice = pytest.mark.skipif(
    not REAL_VOICE_WAV.exists(), reason="真实语音数据集 data/datasets 不在盘（gitignored）")

Q_ACCOUNT = "农村危房改造补助资金支付到农户的什么账户？"
Q_PROHIBIT = "补助资金能不能用来单纯提升住房品质？"
Q_PERIOD = "危房改造补助资金的实施期限到哪一年？"
Q_NOT_FOUND = "城乡居民医保住院报销比例是多少？"


@pytest.fixture
def loop(tmp_path):
    # 隔离运行时台账，避免污染真实 data/loop_ledger
    return CivicAssistantLoop(ledger_dir=str(tmp_path / "ledger"))


def test_retrieval_returns_real_authoritative_chunks(loop):
    evidence = loop.draw(loop.imagine(Q_ACCOUNT))
    assert evidence, "真实检索必须返回证据块"
    assert all(c["layer"] == "authoritative" for c in evidence)
    assert all(c["source_url"].startswith("http") for c in evidence)
    assert all(float(c["score"]) > 0 for c in evidence)


def test_support_answer_with_real_citation(loop):
    rec = loop.ask(Q_ACCOUNT)
    assert rec["verdict"] == "support"
    assert rec["grounded"] is True
    assert rec["status"] == "verified"
    assert "一卡通" in rec["answer"]
    assert rec["citations"], "支持答案必须带出处"
    top = rec["citations"][0]
    assert top["article"] == "第十条"
    assert top["source_url"].startswith("https://www.gov.cn/")


def test_prohibition_is_negative_support(loop):
    rec = loop.ask(Q_PROHIBIT)
    assert rec["verdict"] == "support"
    assert rec["polarity"] == "prohibition"
    assert "不得" in rec["answer"]
    assert rec["status"] == "verified"


def test_version_conflict_resolved_by_latest(loop):
    rec = loop.ask(Q_PERIOD)
    assert rec["verdict"] == "contradict"
    assert rec["polarity"] == "version_conflict"
    assert rec["grounded"] is True
    doc_ids = {c["doc_id"] for c in rec["citations"]}
    assert "rural_housing_fund_management_2023" in doc_ids
    assert "rural_housing_fund_budget_notice_2026" in doc_ids
    assert rec["resolved_doc_id"] == "rural_housing_fund_budget_notice_2026"
    assert "最新" in rec["answer"]


def test_not_found_is_honest_no_citation(loop):
    rec = loop.ask(Q_NOT_FOUND)
    assert rec["verdict"] == "not_found"
    assert rec["grounded"] is False
    assert rec["citations"] == []
    assert "无依据" in rec["answer"]


def test_gate_only_verified_promoted_to_experience(loop):
    loop.ask(Q_ACCOUNT)          # support → 应回流
    loop.ask(Q_NOT_FOUND)        # not_found → 不得回流
    exp_rows = loop._read_jsonl(loop.exp_path)
    assert len(exp_rows) == 1
    assert exp_rows[0]["status"] == "verified"
    assert exp_rows[0]["source_url"].startswith("http")
    raw_rows = loop._read_jsonl(loop.raw_path)
    assert len(raw_rows) == 2     # 两条使用记录都先落原始层
    assert {r["verdict"] for r in raw_rows} == {"support", "not_found"}


def test_falsified_record_suppressed_and_excluded(loop):
    rec = loop.ask(Q_ACCOUNT)
    rid = rec["record_id"]
    fb = loop.apply_feedback(rid, confirmed=False, reason="现场核对错误")
    assert fb["outcome"] == "falsified_suppressed"
    fals_rows = loop._read_jsonl(loop.fals_path)
    assert any(r["record_id"] == rid and r["status"] == "falsified" for r in fals_rows)
    # 该记录对应的经验块被从索引剔除
    assert all(c.get("record_id") != rid for c in loop.store.chunks)
    assert rid in loop._falsified_ids


def test_no_self_citation_evidence_always_authoritative(loop):
    loop.ask(Q_ACCOUNT)  # 沉淀一条已验证经验
    again = loop.ask(Q_ACCOUNT)
    # 即便经验库有条目，事实证据仍只来自权威层，不拿自身产物当证据
    assert all(c["layer"] == "authoritative" for c in again["citations"])
    assert all(c["source_url"].startswith("http") for c in again["citations"])


def test_pure_stdlib_no_torch_numpy():
    src = inspect.getsource(ca_mod)
    assert "import torch" not in src
    assert "import numpy" not in src
    assert not hasattr(ca_mod, "torch")
    assert not hasattr(ca_mod, "np")


# ── 真实消费入口：可编程函数 / 工具注册表路由 / CLI 子进程 ──
def test_answer_function_programmatic_entry(tmp_path):
    rec = answer(Q_ACCOUNT, ledger_dir=str(tmp_path / "ledger"))
    assert rec["verdict"] == "support"
    assert rec["grounded"] is True
    assert rec["citations"][0]["source_url"].startswith("http")


def test_answer_function_rejects_blank_question():
    with pytest.raises(ValueError):
        answer("   ")


def test_outer_registry_routes_capability_via_call_tool(tmp_path):
    from common.L2_0_tools.agent.tool.registry import L2AgentToolRegistry

    registry = L2AgentToolRegistry()
    registry.register(build_tool_def())
    assert registry.check_available("civic_policy_answer")
    out = registry.call_tool(
        "civic_policy_answer",
        {"question": Q_ACCOUNT, "ledger_dir": str(tmp_path / "ledger")},
    )
    assert out["verdict"] == "support"
    assert out["citations"][0]["article"] == "第十条"


def test_cli_subprocess_emits_json(tmp_path):
    repo_root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "pyc")
    env["TIANDAO_NO_GPU"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "common.L3_0_base.loop.civic_assistant", Q_NOT_FOUND],
        capture_output=True, text=True, env=env, cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stderr
    rec = json.loads(proc.stdout)
    assert rec["verdict"] == "not_found"
    assert rec["citations"] == []
    assert "无依据" in rec["answer"]


# ── 扩充语料（7 份）与数值答案闸门 ──
def test_authoritative_library_has_seven_documents(loop):
    doc_ids = {c["doc_id"] for c in loop.store.chunks}
    assert len(doc_ids) == 7


def test_numeric_gate_blocks_unanswered_amount(tmp_path):
    # 无任何文件给出全国统一每户金额，流程块即便词面命中也必须判未找到
    rec = answer("农村危房改造每户补助标准是多少元？", ledger_dir=str(tmp_path / "ledger"))
    assert rec["verdict"] == "not_found"
    assert rec["citations"] == []


def test_quantity_question_support_with_real_value(tmp_path):
    rec = answer("重建农房基础埋深不得小于多少毫米？", ledger_dir=str(tmp_path / "ledger"))
    assert rec["verdict"] == "support"
    assert "500" in rec["answer"]


def test_prohibition_technical_guide(tmp_path):
    rec = answer(
        "8度及以上地区能不能使用传统预制钢筋混凝土楼板？",
        ledger_dir=str(tmp_path / "ledger"),
    )
    assert rec["verdict"] == "support"
    assert rec["polarity"] == "prohibition"


# ── 语音入口：真实 wav → 本地 ASR → 三态（无 mock）──
@requires_real_voice
def test_voice_real_wav_end_to_end(tmp_path):
    out = answer_voice(str(REAL_VOICE_WAV), ledger_dir=str(tmp_path / "ledger"))
    assert out["asr_available"] is True
    assert out["transcript"].strip()  # 真实转写非空
    # 真实录音内容为通用句、非政务问题 → 三态核对诚实判未找到，不伪造出处
    assert out["verdict"] == "not_found"
    assert out["citations"] == []
    assert out["grounded"] is False


@requires_real_voice
def test_voice_chain_fidelity_matches_direct_asr_and_answer(tmp_path):
    import soundfile as sf
    from common.L4_0_engines.cognitive import local_stt_bridge
    audio, sr = sf.read(str(REAL_SPEAKER_WAV))
    direct_text = (local_stt_bridge.faster_transcribe(audio, sr) or "").strip()
    out = answer_voice(str(REAL_SPEAKER_WAV), ledger_dir=str(tmp_path / "ledger"))
    assert out["transcript"].strip() == direct_text  # 语音链路转写与直接 ASR 一致
    expected = answer(direct_text, ledger_dir=str(tmp_path / "other"))
    assert out["verdict"] == expected["verdict"]    # 下游三态与直接问答一致


@requires_real_voice
def test_voice_registry_routes_via_call_tool(tmp_path):
    from common.L2_0_tools.agent.tool.registry import L2AgentToolRegistry
    registry = L2AgentToolRegistry()
    registry.register(build_voice_tool_def())
    assert registry.check_available("civic_policy_answer_voice")
    out = registry.call_tool(
        "civic_policy_answer_voice",
        {"audio_path": str(REAL_VOICE_WAV), "ledger_dir": str(tmp_path / "ledger")},
    )
    assert out["asr_available"] is True
    assert out["transcript"].strip()


def test_voice_missing_file_degrades(tmp_path):
    out = CivicVoiceEntry().answer_voice(str(tmp_path / "nope.wav"))
    assert out["verdict"] == "no_speech"
    assert out["reason"] == "audio_missing"
    assert out["grounded"] is False


def test_voice_unreadable_zero_byte_degrades(tmp_path):
    zb = tmp_path / "zero.wav"
    zb.write_bytes(b"")
    out = answer_voice(str(zb))
    assert out["verdict"] == "no_speech"
    assert out["reason"] == "audio_unreadable"


def test_voice_silent_wav_degrades(tmp_path):
    import numpy as np
    import soundfile as sf
    sil = tmp_path / "silent.wav"
    sf.write(str(sil), np.zeros(16000, dtype="float32"), 16000)  # 确定性零振幅=空音频
    out = answer_voice(str(sil))
    assert out["verdict"] == "no_speech"
    assert out["reason"] == "no_speech"
    assert out["asr_available"] is True


def test_voice_non_speech_tone_degrades(tmp_path):
    import numpy as np
    import soundfile as sf
    t = np.arange(32000) / 16000
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32")  # 确定性非语音
    ton = tmp_path / "tone.wav"
    sf.write(str(ton), tone, 16000)
    out = answer_voice(str(ton))
    assert out["verdict"] == "no_speech"
    assert out["citations"] == []


def test_voice_disabled_via_config(tmp_path):
    entry = CivicVoiceEntry()
    entry.cfg["voice"]["enabled"] = False
    out = entry.answer_voice("anything.wav")
    assert out["verdict"] == "no_speech"
    assert out["reason"] == "voice_disabled"


def test_answer_voice_blank_path_raises():
    with pytest.raises(ValueError):
        answer_voice("   ")


@requires_real_voice
def test_voice_cli_subprocess_json(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "pyc")
    env["TIANDAO_NO_GPU"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "common.L3_0_base.loop.civic_assistant",
         "--voice", str(REAL_VOICE_WAV)],
        capture_output=True, text=True, env=env, cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    rec = json.loads(proc.stdout)
    assert rec["asr_available"] is True
    assert rec["transcript"].strip()
