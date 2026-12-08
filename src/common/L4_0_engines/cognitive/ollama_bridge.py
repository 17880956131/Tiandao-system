# -*- coding: utf-8 -*-
"""Ollama 桥接补丁 — 系统侧接入阿里 Qwen（第三方模型作推理后端）

定位（用户拍板 2026-08-10）：
  - 模型侧不需要第三方权重（文件只作准则，不注入主模型）
  - 系统侧用第三方模型（阿里 Qwen via Ollama）做智能体系统能力增强：
    · /api/brain/think 全脑模型沉默时的兜底回复（Qwen 生成）
    · 深度思考链（补丁31）的 CoT 生成优先走 Qwen

复用不重造：调用 ollama_verify.ollama_generate（已有 HTTP 封装 + 模型
回退链），本模块只做配置驱动 + L8 降级 + L13 激活报告 + 统一出口。

配置：configs/model/cognitive/ollama_bridge.yaml（enabled / base_url / model /
      temperature / max_tokens / timeout_s）
L8：Ollama 不可用/超时/异常 → 返回 None，调用方走原降级路径，不 crash。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("OllamaBridge")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive", "ollama_bridge.yaml")
# [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("ollama_bridge", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("ollama_bridge 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("ollama_bridge", {}) or {})
    except Exception as e:
        logger.warning("Ollama 桥配置加载失败（用缺省）: %s", e)
    return {}


class OllamaBridge(BaseSingleton):
    """Ollama 桥接（单例）— 配置驱动 + L8 降级 + L13 激活报告"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.base_url = cfg.get("base_url", "http://localhost:11434")
        self.model = cfg.get("model", "qwen2.5:7b")
        # P1 统一接入层：endpoint_ref 引用 model_endpoints.yaml 注册表端点，
        # base_url/model 以注册表为准（消除「写死已删模型」断联）。L8：注册表
        # 不可用/未配置 → 兜底用本 yaml 缺省，不 crash。
        endpoint_ref = cfg.get("endpoint_ref") or ""
        if endpoint_ref:
            try:
                from common.L4_0_engines.cognitive.model_access import (
                    ModelEndpointRegistry,
                )
                _reg = ModelEndpointRegistry.get_instance()
                _ep = _reg.resolve_endpoint(endpoint_ref)
                if _ep and _ep.get("type") == "openai_compatible":
                    # 注册表 base_url 为 OpenAI 兼容 /v1 形态 → 还原为 ollama 根地址
                    _ep_url = (_ep.get("base_url") or "").rstrip("/")
                    if _ep_url:
                        self.base_url = _ep_url.rsplit("/v1", 1)[0] or _ep_url
                    self.model = _ep.get("model") or self.model
                    logger.info("OllamaBridge 引用注册表端点 %s: model=%s base_url=%s",
                                endpoint_ref, self.model, self.base_url)
            except Exception as e:  # noqa: BLE001 — L8 注册表不可用走缺省
                logger.warning("OllamaBridge 引用注册表端点失败(用缺省): %s", str(e)[:80])
        self.temperature = float(cfg.get("temperature", 0.3))
        self.max_tokens = int(cfg.get("max_tokens", 256))
        self.timeout_s = float(cfg.get("timeout_s", 45))
        self._call_stats = {"calls": 0, "ok": 0, "fail": 0, "last_latency_ms": 0.0}
        # 运行时探测（L8：失败仅标记不可用，不抛错）
        try:
            from common.L2_0_tools.training.teaching.ollama_verify import (
                check_ollama_alive,
            )
            alive = check_ollama_alive()
            if alive:
                self.ok = True
            else:
                self.failed_reason = "Ollama 服务不可达（check_ollama_alive=False）"
                self.ok = False
        except Exception as e:
            self.failed_reason = f"Ollama 探测异常: {str(e)[:80]}"
            self.ok = False
        logger.info("OllamaBridge 初始化: enabled=%s ok=%s model=%s",
                    self.enabled, self.ok, self.model)

    # ── 主入口 ──

    def chat(self, prompt: str, system_prompt: str = "") -> Optional[str]:
        """调用 Ollama 生成文本（L8：不可用/失败返回 None）

        Args:
            prompt: 用户/任务输入
            system_prompt: 可选系统提示（拼接到 prompt 前）

        Returns:
            生成文本；Ollama 不可用或异常 → None
        """
        if not self.ok or not self.enabled:
            self._call_stats["fail"] += 1
            return None
        full = f"{system_prompt}\n{prompt}" if system_prompt else prompt
        t0 = time.time()
        self._call_stats["calls"] += 1
        try:
            from common.L2_0_tools.training.teaching.ollama_verify import (
                ollama_generate,
            )
            text = ollama_generate(
                full, model=self.model,
                temperature=self.temperature, max_tokens=self.max_tokens,
            )
            self._call_stats["last_latency_ms"] = round((time.time() - t0) * 1000, 1)
            if text and text.strip():
                self._call_stats["ok"] += 1
                return text
            self._call_stats["fail"] += 1
            self.failed_reason = "Ollama 返回空文本"
            return None
        except Exception as e:
            self._call_stats["fail"] += 1
            self.failed_reason = f"Ollama 调用异常: {str(e)[:80]}"
            logger.warning("Ollama 调用失败: %s", e)
            return None

    def is_available(self) -> bool:
        return self.ok and self.enabled

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "OllamaBridge (系统侧第三方模型桥，补丁)",
            "ok": self.ok,
            "enabled": self.enabled,
            "failed_reason": self.failed_reason,
            "model": self.model,
            "base_url": self.base_url,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["OllamaBridge"]
