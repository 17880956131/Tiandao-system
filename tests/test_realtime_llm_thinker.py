# tests/test_realtime_llm_thinker.py
# -*- coding: utf-8 -*-
"""RealtimeLlmThinker 契约测试：配置映射 / think 返回 / preheat 保活 payload /
失败软失败 / 线程安全。

不联网、不加载真实模型：reasoner 与 HTTP opener 全部 monkeypatch 替换。
"""

import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from common.L3_0_base.base.reasoner.reasoner import ReasonResponse
from common.L4_0_engines.cognitive import realtime_llm_thinker as rmt


class _FakeReasoner:
    """记录请求的桩 reasoner，模拟 OllamaReasoner 的 reason() 接口。"""

    def __init__(self, text: str = "回答", ok: bool = True, error: str = ""):
        self.text = text
        self.ok = ok
        self.error = error
        self.requests = []

    def reason(self, request):
        self.requests.append(request)
        return ReasonResponse(text=self.text, ok=self.ok, error=self.error, backend="fake")


@pytest.fixture(autouse=True)
def _no_real_reasoner(monkeypatch):
    """构造阶段不落地真实 OllamaReasoner（不扫模型、不联网）。"""
    monkeypatch.setattr(rmt.RealtimeLlmThinker, "_build_reasoner", lambda self, model: None)


def _make(config=None):
    return rmt.RealtimeLlmThinker(config=config if config is not None else {})


class TestConfigMapping:
    def test_defaults_when_empty(self):
        t = _make({})
        assert t.enabled is True
        assert t.base_url == "http://localhost:11434"
        assert t.model == "qwen2.5:0.5b"
        assert t.fallback_model == "qwen2.5:1.5b-instruct"
        assert t.timeout_s == 30.0
        assert t.keep_alive == "30m"
        assert t.temperature == 0.3
        assert t.max_tokens == 128
        assert t.preheat_enabled is True
        assert t.preheat_prompt == "准备就绪，请待命。"
        assert "ChatGPT" in t.system_prompt

    def test_overrides_mapped(self):
        cfg = {
            "enabled": False,
            "base_url": "http://127.0.0.1:9999",
            "model": "m:1",
            "fallback_model": "fb:1",
            "timeout_s": 5.0,
            "keep_alive": "10m",
            "temperature": 0.9,
            "max_tokens": 16,
            "system_prompt": "身份锚定",
            "preheat": {"enabled": False, "prompt": "ping"},
        }
        t = _make(cfg)
        assert t.enabled is False
        assert t.base_url == "http://127.0.0.1:9999"
        assert t.model == "m:1"
        assert t.fallback_model == "fb:1"
        assert t.timeout_s == 5.0
        assert t.keep_alive == "10m"
        assert t.temperature == 0.9
        assert t.max_tokens == 16
        assert t.system_prompt == "身份锚定"
        assert t.preheat_enabled is False
        assert t.preheat_prompt == "ping"


class TestThink:
    def test_think_returns_trimmed_text(self):
        t = _make({})
        fake = _FakeReasoner(text="  你好，天道在。  ")
        t._reasoner = fake
        out = t.think("在吗")
        assert out == "你好，天道在。"
        assert len(fake.requests) == 1
        # system_prompt 已带入请求
        assert fake.requests[0].system == t.system_prompt
        assert fake.requests[0].prompt == "在吗"

    def test_empty_input_returns_empty(self):
        t = _make({})
        fake = _FakeReasoner()
        t._reasoner = fake
        assert t.think("") == ""
        assert t.think("   ") == ""
        assert t.think(None) == ""
        assert fake.requests == []

    def test_disabled_returns_empty(self):
        t = _make({"enabled": False})
        t._reasoner = _FakeReasoner()
        assert t.think("hi") == ""

    def test_failure_returns_empty(self):
        t = _make({})
        t._reasoner = _FakeReasoner(text="", ok=False, error="boom")
        assert t.think("hi") == ""

    def test_exception_returns_empty_not_raise(self):
        t = _make({})

        class _Boom:
            def reason(self, request):
                raise RuntimeError("network down")

        t._reasoner = _Boom()
        assert t.think("hi") == ""

    def test_fallback_model_retry(self):
        t = _make({"fallback_model": "fb:1"})
        primary = _FakeReasoner(text="", ok=False)
        backup = _FakeReasoner(text="备用回答")
        t._reasoner = primary
        t._fallback_reasoner = backup
        out = t.think("hi")
        assert out == "备用回答"
        assert len(primary.requests) == 1
        assert len(backup.requests) == 1


class TestPreheat:
    def test_preheat_sends_keep_alive_and_disables_proxy(self, monkeypatch):
        captured = {}

        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class _FakeOpener:
            def open(self, req, timeout=None):
                captured["req"] = req
                captured["timeout"] = timeout
                return _FakeResp()

        def _fake_build_opener(*handlers):
            captured["handlers"] = handlers
            return _FakeOpener()

        monkeypatch.setattr(rmt.urllib.request, "build_opener", _fake_build_opener)

        t = _make(
            {
                "model": "qwen2.5:0.5b",
                "keep_alive": "30m",
                "timeout_s": 7.0,
                "preheat": {"enabled": True, "prompt": "ping"},
            }
        )
        assert t.preheat() is True

        payload = json.loads(captured["req"].data.decode("utf-8"))
        assert payload["model"] == "qwen2.5:0.5b"
        assert payload["keep_alive"] == "30m"
        assert payload["think"] is False
        assert payload["stream"] is False
        assert payload["messages"][0]["content"] == "ping"
        assert captured["timeout"] == 7.0

        # 禁代理：构造了 ProxyHandler({})（空代理字典）
        proxies = [getattr(h, "proxies", None) for h in captured["handlers"]]
        assert {} in proxies

    def test_preheat_disabled_no_request(self, monkeypatch):
        called = {"n": 0}

        def _fake_build_opener(*handlers):
            called["n"] += 1
            raise AssertionError("disabled 时不应发起请求")

        monkeypatch.setattr(rmt.urllib.request, "build_opener", _fake_build_opener)
        t = _make({"preheat": {"enabled": False}})
        assert t.preheat() is False
        assert called["n"] == 0

    def test_preheat_failure_returns_false(self, monkeypatch):
        def _fake_build_opener(*handlers):
            class _Opener:
                def open(self, req, timeout=None):
                    raise OSError("connection refused")

            return _Opener()

        monkeypatch.setattr(rmt.urllib.request, "build_opener", _fake_build_opener)
        t = _make({})
        assert t.preheat() is False


class TestThreadSafety:
    def test_concurrent_think(self):
        t = _make({})
        fake = _FakeReasoner(text="r")
        t._reasoner = fake
        n = 20
        results = [None] * n

        def worker(i):
            results[i] = t.think(f"q{i}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert all(r == "r" for r in results)
        assert len(fake.requests) == n
