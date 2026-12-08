# -*- coding: utf-8 -*-
"""实时本地 LLM 思考器 (RealtimeLlmThinker) — 语音闭环 think 回调适配器

定位（端到端数字人链路断点 a）：
    streaming_voice_loop 的 think_callback 签名为 ``Callable[[str], str]``，
    此前未接本地 LLM。本组件把本地 Ollama 大模型适配成可直接注入的 think
    回调：``think(text) -> str``。进程内不加载任何模型权重（Ollama 是独立
    进程），自身占用极小。

职责边界（L0 查重，2026-12-01）：
    - OllamaReasoner：``/api/chat`` 推理封装（think=false），本组件复用，
      不重造 HTTP 推理；
    - OllamaBridge：单例兜底桥（ollama_verify.ollama_generate，带统计/端点
      注册表），职责不同，不重复；
    - 本组件：语音环 think 回调适配 + 配置驱动 + 预热常驻(keep_alive) +
      L8 软失败。只做薄适配与常驻保活，不另起推理链路。

配置：configs/services/realtime_llm.yaml（段 ``realtime_llm``）。
L8：路由缺失/配置缺键/推理异常/超时 → think 返回 ``""``，不抛异常打断
语音闭环。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import urllib.request
from typing import Any, Dict, Optional

logger = logging.getLogger("RealtimeLlmThinker")

_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
)
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "services", "realtime_llm.yaml")

# L8 内置缺省（配置缺键兜底；软失败不崩）
_DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "base_url": "http://localhost:11434",
    "model": "qwen2.5:0.5b",
    "fallback_model": "qwen2.5:1.5b-instruct",
    "timeout_s": 30.0,
    "keep_alive": "30m",
    "temperature": 0.3,
    "max_tokens": 128,
    "vision_model": "qwen2.5vl:3b",
    "vision_num_ctx": 4096,
    "system_prompt": (
        "你是天道系统（Tiandao System）端侧全脑认知模型的语音助手界面。"
        "你不是 ChatGPT、不是 GPT、不是任何 OpenAI 或第三方模型——"
        "你是天道系统自研全脑模型驱动的人工智能助手。"
        "回答诚实、简洁、自然，用中文短句。"
    ),
}
_PREHEAT_DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "prompt": "准备就绪，请待命。",
}


def _load_config() -> Dict[str, Any]:
    """读取 realtime_llm 配置段；路由/文件任一不可用都退化为空 dict（L8）。"""
    try:
        from common.L3_0_base.config.config_router import load_yaml_config

        c = load_yaml_config("realtime_llm", required=False) or {}
        section = c.get("realtime_llm") or {}
        if isinstance(section, dict):
            return section
    except Exception as e:  # noqa: BLE001 — L8 路由不可用走降级直读
        logger.debug("realtime_llm 配置路由读取失败(用缺省): %s", e)
    try:
        import yaml

        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            section = c.get("realtime_llm") or {}
            if isinstance(section, dict):
                return section
    except Exception as e:  # noqa: BLE001 — L8 直读失败仍走内置缺省
        logger.debug("realtime_llm 配置直读失败(用缺省): %s", e)
    return {}


class RealtimeLlmThinker:
    """配置驱动的本地 Ollama 实时思考器（think 回调适配器，线程安全）。"""

    BACKEND_NAME = "ollama"

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.enabled = bool(cfg.get("enabled", _DEFAULTS["enabled"]))
        self.base_url = str(cfg.get("base_url") or _DEFAULTS["base_url"]).rstrip("/")
        self.model = str(cfg.get("model") or _DEFAULTS["model"])
        self.fallback_model = str(cfg.get("fallback_model") or _DEFAULTS["fallback_model"])
        self.timeout_s = float(cfg.get("timeout_s", _DEFAULTS["timeout_s"]))
        self.keep_alive = str(cfg.get("keep_alive") or _DEFAULTS["keep_alive"])
        self.temperature = float(cfg.get("temperature", _DEFAULTS["temperature"]))
        self.max_tokens = int(cfg.get("max_tokens", _DEFAULTS["max_tokens"]))
        self.vision_model = str(cfg.get("vision_model") or _DEFAULTS["vision_model"])
        self.vision_num_ctx = int(cfg.get("vision_num_ctx", _DEFAULTS["vision_num_ctx"]))
        self.system_prompt = str(cfg.get("system_prompt") or _DEFAULTS["system_prompt"])

        preheat_cfg = cfg.get("preheat") or {}
        if not isinstance(preheat_cfg, dict):
            preheat_cfg = {}
        self.preheat_enabled = bool(preheat_cfg.get("enabled", _PREHEAT_DEFAULTS["enabled"]))
        self.preheat_prompt = str(preheat_cfg.get("prompt") or _PREHEAT_DEFAULTS["prompt"])

        self._lock = threading.RLock()
        self._reasoner = self._build_reasoner(self.model)
        self._fallback_reasoner: Optional[Any] = None
        logger.info(
            "RealtimeLlmThinker 初始化: enabled=%s model=%s base_url=%s",
            self.enabled,
            self.model,
            self.base_url,
        )

    # ── 内部 ──────────────────────────────────────────────────────────────

    def _build_reasoner(self, model: str) -> Any:
        """构造 OllamaReasoner（复用既有 /api/chat 封装，不重造 HTTP）。"""
        try:
            from common.L4_0_engines.agents.reasoners.ollama_reasoner import (
                OllamaReasoner,
            )

            return OllamaReasoner(model=model, host=self.base_url, timeout_s=self.timeout_s)
        except Exception as e:  # noqa: BLE001 — L8 构造失败置空，think 软失败
            logger.warning("OllamaReasoner 构造失败: %s", e)
            return None

    def _reason(self, reasoner: Any, text: str) -> str:
        """走既有 reasoner 跑一轮，返回 trim 后文本；失败/空返回 ""。"""
        from common.L3_0_base.base.reasoner.reasoner import ReasonRequest

        request = ReasonRequest(
            prompt=text,
            system=self.system_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        resp = reasoner.reason(request)
        if getattr(resp, "ok", False) and resp.text:
            return resp.text.strip()
        return ""

    # ── 公共 API ───────────────────────────────────────────────────────────

    def think(self, text: str) -> str:
        """同步 think 回调：输入一句话，返回 trim 后的本地模型回答。

        签名严格为 ``(str) -> str``；不可用/空回答/任何异常都返回 ``""``，
        不抛异常打断语音闭环。线程安全。
        """
        if not self.enabled or self._reasoner is None:
            return ""
        if text is None:
            return ""
        text = str(text)
        if not text.strip():
            return ""
        try:
            with self._lock:
                answer = self._reason(self._reasoner, text)
                if answer:
                    return answer
                # 主模型空回答/失败 → 备用模型兜底一次（若配置）
                if self.fallback_model:
                    if self._fallback_reasoner is None:
                        self._fallback_reasoner = self._build_reasoner(self.fallback_model)
                    if self._fallback_reasoner is not None:
                        answer = self._reason(self._fallback_reasoner, text)
                        if answer:
                            return answer
            return ""
        except Exception as e:  # noqa: BLE001 — L8 软失败，不打断语音环
            logger.warning("think 调用失败(返回空): %s", e)
            return ""

    def think_with_image(self, prompt: str, image_path: str) -> str:
        """视觉推理：一张本地图片 base64 随消息走 /api/chat，返回 trim 后文本。

        复用既有 ``base_url/timeout/system_prompt``；模型取 ``vision_model``，
        ``options.num_ctx=vision_num_ctx`` 控内存。不经 OllamaReasoner（其 messages
        不支持 images 字段）。keep_alive=0：视觉模型推理后即卸载，不与文本模型
        同时常驻（规则W）。任何异常/空回答/缺图都返回 ``""``，L8 软失败不抛。线程安全。
        """
        if not self.enabled or not self.vision_model:
            return ""
        if not prompt or not image_path:
            return ""
        prompt = str(prompt)
        image_path = str(image_path)
        if not prompt.strip() or not os.path.exists(image_path):
            return ""
        try:
            import base64

            with open(image_path, "rb") as fh:
                img_b64 = base64.b64encode(fh.read()).decode("utf-8")
            payload = {
                "model": self.vision_model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt.strip(), "images": [img_b64]},
                ],
                "stream": False,
                "think": False,
                "keep_alive": 0,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "num_ctx": self.vision_num_ctx,
                },
            }
            with self._lock:
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.base_url}/api/chat",
                    data=data,
                    headers={"Content-Type": "application/json"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            msg = body.get("message") or {}
            return (msg.get("content") or "").strip()
        except Exception as e:  # noqa: BLE001 — L8 软失败，不抛断调用方
            logger.warning("think_with_image 失败(返回空): %s", e)
            return ""

    def preheat(self) -> bool:
        """发起一次最小请求完成模型加载并常驻（payload 带 keep_alive）。

        访问 localhost 走 urllib + ``ProxyHandler({})`` 禁代理；不改动
        OllamaReasoner 的公开行为。返回请求是否成功。线程安全。
        """
        if not self.enabled or not self.preheat_enabled:
            return False
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": self.preheat_prompt}],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": 1,
            },
        }
        try:
            with self._lock:
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.base_url}/api/chat",
                    data=data,
                    headers={"Content-Type": "application/json"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=self.timeout_s) as resp:
                    return getattr(resp, "status", 200) == 200
        except Exception as e:  # noqa: BLE001 — L8 预热失败不崩
            logger.warning("preheat 请求失败: %s", e)
            return False

    def is_available(self) -> bool:
        """配置启用且 reasoner 已构造（不做网络探测，探测由 reasoner 负责）。"""
        return self.enabled and self._reasoner is not None


__all__ = ["RealtimeLlmThinker"]
