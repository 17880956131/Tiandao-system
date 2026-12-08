# -*- coding: utf-8 -*-
"""统一模型接入层 — 模型端点注册表 + 存在性自检 + 统一调用分发

定位（P1，2026-08-20）：
  Tiandao 系统↔模型三路径（全脑 internal / 本地 ollama / 云端 API）接入契约
  分散硬编码，存在断联（如 OllamaBridge 写死已删的 qwen2.5:7b）。本模块
  收敛为「配置驱动端点注册表 + 存在性自检 + OpenAI 兼容统一调用」，
  对齐白龙马 custom provider 模式（显式 base_url + model，apiKey 可 'none'）。

设计：
  - ModelEndpointRegistry 单例：加载 configs/model/model_endpoints.yaml，
    提供 resolve_endpoint(name)/check_all()/get_activation_report()。
  - chat(endpoint, prompt, ...)：按 type 分发——
      openai_compatible → POST {base_url}/chat/completions（requests，零新依赖，
      复刻白龙马 llm.js OpenAI SDK 形态）；
      internal → 由调用方现成路径处理（chat.py _try_internal_model），本层只做
      路由描述与自检登记，不重造全脑调用。
  - L8：端点缺失/调用失败 → 记录 degraded/missing，调用方走原降级链，不 crash。
  - L12：本地端点零流量；云端 key 走环境变量（api_key_env），不落盘明文。
  - enabled=false → 注册表不生效（resolve 返回 None，调用方原行为零回归）。

配置：configs/model/model_endpoints.yaml（enabled / default / endpoints.*）
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ModelEndpointRegistry")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "model", "model_endpoints.yaml")

# [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("model_endpoints", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("model_access 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("model_endpoints", {}) or {})
    except Exception as e:
        logger.warning("模型端点注册表加载失败（用缺省）: %s", e)
    return {}


def _resolve_api_key(ep: Dict[str, Any]) -> Optional[str]:
    """解析端点密钥：api_key_env（环境变量）> api_key（显式，可 'none'）。

    云端 key 走环境变量（不落盘明文）；本地端点显式 'none' 与白龙马语义对齐。
    """
    env_key = ep.get("api_key_env")
    if env_key:
        val = os.environ.get(env_key, "").strip()
        return val if val else None
    return ep.get("api_key", "none")


def _resolve_model(ep: Dict[str, Any]) -> Optional[str]:
    """解析端点实际模型：显式 model > model=='auto' → 扫描器按 prefer 分配。

    [2026-08-21 专项修复] 模型指向从「配置硬编码」升级为「扫描器名单驱动 + 偏好分配」——
    ollama 库 pull/rm 动态变化，写死的 model 会在模型删除后静默断联
    （granite4.1:8b 404 → Agent 工具调用恒 0 的根因）。auto 模式每次解析时
    从扫描名单按 prefer 分配实际在库模型。L8：扫描失败 → None。
    """
    model = ep.get("model")
    if model and str(model).strip().lower() != "auto":
        return str(model).strip()
    base_url = (ep.get("base_url") or "").rstrip("/")
    if not base_url:
        return None
    try:
        from common.L4_0_engines.cognitive.model_scanner import OllamaModelScanner
        return OllamaModelScanner.get_instance().resolve_auto(
            base_url, prefer=ep.get("prefer"))
    except Exception as e:
        logger.warning("端点 auto 模型分配失败: %s", str(e)[:100])
        return None


class ModelEndpointRegistry(BaseSingleton):
    """模型端点注册表（单例）— 配置驱动 + 存在性自检 + 激活报告"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.enabled = bool(cfg.get("enabled", True))
        self.default = cfg.get("default") or "whole_brain"
        # [P831] 乱码止血 kill switch：brain_soul 输出不可读时是否降级 llama.cpp 外部 worker
        self.garbled_fallback = bool(cfg.get("garbled_fallback_to_llama", True))
        endpoints = (cfg.get("endpoints", {}) or {})
        self.endpoints: Dict[str, Dict[str, Any]] = {
            str(k): dict(v or {}) for k, v in endpoints.items()
        }
        self._status: Dict[str, Dict[str, Any]] = {}
        self._call_stats = {"calls": 0, "ok": 0, "fail": 0, "last_latency_ms": 0.0}
        if self.enabled:
            self.check_all()
        logger.info("ModelEndpointRegistry 初始化: enabled=%s default=%s endpoints=%s",
                    self.enabled, self.default, sorted(self.endpoints.keys()))

    # ── 注册表查询 ──

    def resolve_endpoint(self, name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """解析端点描述（缺省 default；未启用/不存在 → None 零回归）。

        model=='auto' 的端点在此解析为扫描分配的实际模型（运行时事实），
        调用方（chat/自检）拿到的 ep['model'] 永远是在库模型。
        """
        if not self.enabled:
            return None
        key = name or self.default
        ep = self.endpoints.get(key)
        if ep is None:
            return None
        resolved = {**ep, "name": key}
        if ep.get("type") == "openai_compatible":
            resolved["model"] = _resolve_model(ep)
        return resolved

    def get_default_name(self) -> Optional[str]:
        return self.default if self.enabled else None

    # ── 存在性自检（P2 门禁：启动即登记 + warning，防「引用已删模型」断联复发）──

    def check_all(self) -> Dict[str, Dict[str, Any]]:
        for name in self.endpoints:
            self._status[name] = self._check_endpoint(name, self.endpoints[name])
        # P2 门禁：缺失/降级端点 → warning 日志（静默断联必须可见）
        for name, st in self._status.items():
            if st.get("status") != "ok":
                logger.warning(
                    "模型端点自检 [%s] 状态=%s reason=%s",
                    name, st.get("status"), st.get("reason"))
        return dict(self._status)

    def _check_endpoint(self, name: str, ep: Dict[str, Any]) -> Dict[str, Any]:
        """单端点自检 → {status, reason}。status ∈ ok / degraded / missing。"""
        kind = ep.get("kind")
        etype = ep.get("type")
        if kind == "internal":
            # 内部端点：soul 装配由调用方延迟加载，自检只做语义登记（不强装配）
            return {"status": "ok" if etype == "brain_soul" else "degraded",
                    "reason": "internal" if etype == "brain_soul" else f"未知 internal 类型 {etype}"}
        if etype != "openai_compatible":
            return {"status": "degraded", "reason": f"未知 type={etype}"}
        # 本地 ollama 端点：校验 model 在库（GET /api/tags，根 base_url）
        # model=='auto' → 先经扫描器分配实际模型再校验（分配失败=库空/离线 → missing）
        model = _resolve_model(ep) if ep.get("model") == "auto" else ep.get("model")
        base_url = (ep.get("base_url") or "").rstrip("/")
        if not base_url or not model:
            return {"status": "missing", "reason": "base_url/model 未配置或 auto 分配失败"}
        api_key = _resolve_api_key(ep)
        if not api_key:
            return {"status": "missing", "reason": f"api_key_env={ep.get('api_key_env')} 未设置"}
        try:
            root = base_url.rsplit("/v1", 1)[0] or base_url
            import urllib.request
            import json as _json
            req = urllib.request.Request(root.rstrip("/") + "/api/tags")
            r = urllib.request.urlopen(req, timeout=3)
            data = _json.loads(r.read())
            names = {m.get("name", "") for m in data.get("models", [])}
            if not names:
                return {"status": "degraded", "reason": "ollama 在线但模型列表为空"}
            hit = any(n == model or n.split(":")[0] == model.split(":")[0]
                      for n in names)
            if hit:
                return {"status": "ok", "reason": f"model={model} 在库"}
            return {"status": "missing",
                    "reason": f"model={model} 不在库（现有: {sorted(names)[:5]}…）"}
        except Exception as e:
            return {"status": "degraded", "reason": f"ollama 探测失败: {str(e)[:60]}"}

    def endpoint_status(self, name: Optional[str] = None) -> Dict[str, Any]:
        """取单端点自检状态（未自检过 → 现场自检）"""
        key = name or self.default
        if not self.enabled or key not in self.endpoints:
            return {"status": "missing", "reason": "未启用或端点不存在"}
        if key not in self._status:
            self._status[key] = self._check_endpoint(key, self.endpoints[key])
        return dict(self._status[key])

    def scan_available_models(self, name: Optional[str] = None) -> Dict[str, Any]:
        """暴露端点可用的模型名单（扫描器运行时事实，供诊断/前端/审计）。

        Returns:
            {"endpoint": key, "models": [名称...], "assigned": 实际分配模型, "ok": bool}
        """
        key = name or self.default
        ep = self.endpoints.get(key) if self.enabled else None
        if ep is None:
            return {"endpoint": key, "models": [], "assigned": None, "ok": False,
                    "reason": "端点不存在或注册表未启用"}
        base_url = (ep.get("base_url") or "").rstrip("/")
        try:
            from common.L4_0_engines.cognitive.model_scanner import OllamaModelScanner
            _sc = OllamaModelScanner.get_instance()
            models = _sc.names(base_url)
            assigned = _resolve_model(ep)
            return {"endpoint": key, "models": models, "assigned": assigned,
                    "ok": bool(models)}
        except Exception as e:
            return {"endpoint": key, "models": [], "assigned": None, "ok": False,
                    "reason": str(e)[:100]}

    # ── 统一调用分发 ──

    def chat(self, name: str, prompt: str, system_prompt: str = "",
             max_tokens: int = 1024, temperature: float = 0.3) -> Optional[str]:
        """统一端点调用（L8：失败返回 None，调用方走原降级链，不 crash）。

        - openai_compatible：POST {base_url}/chat/completions（requests，零新依赖）
        - internal：返回 None + 登记调用统计——内部全脑调用由 chat.py 现成路径
          （_try_internal_model）处理，本层不重造全脑调用。
        """
        ep = self.resolve_endpoint(name)
        if ep is None or ep.get("type") != "openai_compatible":
            self._call_stats["fail"] += 1
            return None
        import time as _time
        t0 = _time.time()
        self._call_stats["calls"] += 1
        try:
            import requests
            payload = {
                "model": ep.get("model"),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ] if system_prompt else [
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
            headers = {"Content-Type": "application/json"}
            api_key = _resolve_api_key(ep)
            if api_key and api_key != "none":
                headers["Authorization"] = f"Bearer {api_key}"
            resp = requests.post(
                ep["base_url"].rstrip("/") + "/chat/completions",
                json=payload, headers=headers, timeout=180,
            )
            data = resp.json()
            msg = (data.get("choices") or [{}])[0].get("message", {}) or {}
            text = msg.get("content") or ""
            # 思考型模型（qwen3.5 等）在 max_tokens 偏小时预算全被 reasoning 吃掉，
            # content 为空 → 回退取 reasoning 作为可读输出（如实标记来源）
            if not text.strip():
                reason_txt = msg.get("reasoning") or msg.get("reasoning_content") or ""
                if reason_txt and reason_txt.strip():
                    text = f"〔思考过程〕{reason_txt.strip()}"
            self._call_stats["last_latency_ms"] = round((_time.time() - t0) * 1000, 1)
            if text and text.strip():
                self._call_stats["ok"] += 1
                return text.strip()
            self._call_stats["fail"] += 1
            return None
        except Exception as e:
            self._call_stats["fail"] += 1
            logger.warning("端点 %s 调用失败: %s", name, str(e)[:100])
            return None

    # ── L13 激活报告（endpoint_status 面板）──

    def get_activation_report(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"module": "ModelEndpointRegistry (统一模型接入层)",
                    "ok": False, "enabled": False,
                    "reason": "model_endpoints.enabled=false（调用方原行为零回归）"}
        ok = all(s.get("status") == "ok" for s in self._status.values())
        return {
            "module": "ModelEndpointRegistry (统一模型接入层)",
            "ok": ok,
            "enabled": True,
            "default": self.default,
            "endpoint_status": {k: dict(v) for k, v in self._status.items()},
            "call_stats": dict(self._call_stats),
        }


__all__ = ["ModelEndpointRegistry"]
