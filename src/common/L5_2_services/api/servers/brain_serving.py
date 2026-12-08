# -*- coding: utf-8 -*-
"""[P1037] 对外服务核心 — 配置、请求校验、推理后端分发（无 Flask 依赖）

本模块是 `openai_compat.py` 路由层的内核：只做「配置读取 + OpenAI 请求校验 +
后端分发 + 响应字段组装」，不含任何 Flask 路由注册，便于探针在无 Web 环境下直测。

铁律遵循：
  · 配置化优先：开关/后端映射/模型清单/生成默认值/鉴权全部走
    load_yaml_config("brain_serving")（configs/services/brain_serving.yaml），
    端口广告信息走 load_yaml_config("server_ports")，代码零硬编码路径与超参。
  · 训练孤岛禁令：只调推理入口（WholeBrainSystem.chat / provider.chat），
    本模块零 optimizer、零 backward、零训练循环。
  · 层级：HTTP/服务语义只在 L5_2_services，绝不写进 L5_1_system。

后端路由（配置驱动，外部改 configs 即可切换后端，代码零改动）：
  whole_brain → WholeBrainSystem.chat —— 与 configs/model/parameter_pass.yaml
                backend.model_inference.routing.primary_handler 声明的是同一入口。
                实例经服务定位器 system_registry.get_system() **只读**获取，
                绝不触发系统构建（未启动 → None → 结构化降级）。
  provider    → common.L3_0_base.base.model_provider.get_provider()
                契约层单例，具体后端由 configs/model/model_providers.yaml 的
                active 决定；mock/mock_fallback 为零联网自检占位实现，
                默认不冒充生产输出（与方向一 chat_helpers 守卫同口径）。
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_VALID_ROLES = ("system", "user", "assistant", "tool")

# 配置缺失时的兜底（配置在则一律以配置为准）
_CFG_FALLBACK: Dict[str, Any] = {
    "enabled": True,
    "default_backend": "whole_brain",
    "fallback_backend": "provider",
    "allow_placeholder_output": False,
    "default_model_id": "tiandao-whole-brain",
    "models": {
        "tiandao-whole-brain": {"backend": "whole_brain", "owned_by": "tiandao"},
    },
    "generation": {
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 512,
        "max_input_messages": 32,
        "max_content_chars": 8000,
        "teacher_enabled": True,
    },
    "auth": {"enabled": False, "header": "Authorization",
             "scheme": "Bearer", "token_env": "TIANDAO_SERVING_TOKEN"},
    "stream": {"enabled": False},
    "health": {"register_if_absent": True},
    # [P496§12.9] booting 窗口对 POST 的等待装配策略：实测本台冷启动装配 ≈233s，
    # max_wait_s 为上限（Event 在装配完成瞬间唤醒，快 boot 不空等满窗口）。
    "boot_wait": {
        "enabled": True,
        "max_wait_s": 240.0,
        "notify_interval_s": 2.0,
    },
}

_CFG_CACHE: Optional[Dict[str, Any]] = None


# ── 配置读取（走路由，禁硬编码路径）────────────────────────

def _get_serving_cfg() -> Dict[str, Any]:
    """读取 brain_serving.yaml 的 openai_compat 段（带进程内缓存）。

    L8：配置名未注册 / 文件缺失 / 解析失败 → 用兜底默认值，服务仍可用。
    """
    global _CFG_CACHE
    if _CFG_CACHE is not None:
        return _CFG_CACHE
    cfg: Dict[str, Any] = {}
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        raw = load_yaml_config("brain_serving", required=False) or {}
        cfg = dict(raw.get("openai_compat") or {})
    except Exception as e:  # noqa: BLE001 — L8：配置路由不可用不阻断
        logger.warning("[P1037] brain_serving 配置加载失败，用兜底默认值: %s", str(e)[:120])
    merged = dict(_CFG_FALLBACK)
    for key, val in cfg.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            sub = dict(merged[key])
            sub.update(val)
            merged[key] = sub
        else:
            merged[key] = val
    if not merged.get("models"):
        merged["models"] = dict(_CFG_FALLBACK["models"])
    _CFG_CACHE = merged
    return _CFG_CACHE


def _reset_cfg_cache() -> None:
    """清空配置缓存（配置热切换 / 探针注入后刷新用）。"""
    global _CFG_CACHE
    _CFG_CACHE = None


def ports_advertise() -> Dict[str, Any]:
    """读取 server_ports.yaml 的 openai_compat_server 段（对外广告信息）。

    本服务**不新建监听端口**：mode=mounted_on_existing，advertise_port 复用既有 app 端口。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        raw = load_yaml_config("server_ports", required=False) or {}
        return dict(raw.get("openai_compat_server") or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("[P1037] server_ports 读取失败: %s", str(e)[:120])
        return {}


# ── OpenAI 规范错误结构 ────────────────────────────────────

def err_body(message: str, etype: str = "invalid_request_error",
             param: Optional[str] = None, code: Optional[str] = None,
             status: int = 400) -> Tuple[Dict[str, Any], int]:
    """构造 OpenAI 规范错误体（4xx/5xx 一律结构化，绝不裸 500 崩）。"""
    return ({"error": {"message": message, "type": etype,
                       "param": param, "code": code}}, status)


# ── 鉴权（配置驱动，token 只从环境变量读，不落配置文件）──────

def check_auth(get_header: Callable[[str], Optional[str]]) -> Optional[Tuple[Dict[str, Any], int]]:
    """配置开启鉴权时校验 Authorization；返回 None 表示放行。"""
    auth = _get_serving_cfg().get("auth") or {}
    if not auth.get("enabled"):
        return None
    token = os.environ.get(str(auth.get("token_env") or ""), "")
    if not token:
        return err_body("服务已开启鉴权但未配置 token 环境变量，拒绝服务",
                        "server_error", None, "auth_not_configured", 503)
    header = get_header(auth.get("header") or "Authorization") or ""
    if header != f"{auth.get('scheme') or 'Bearer'} {token}":
        return err_body("缺少或错误的 Authorization 头", "authentication_error",
                        "Authorization", "invalid_api_key", 401)
    return None


# ── 请求解析与校验 ─────────────────────────────────────────

def _extract_text(content: Any) -> Tuple[Optional[str], Optional[str]]:
    """从 message.content 提取纯文本（支持 str 与 [{"type":"text",...}] 两形态）。

    返回 (text, error)；error 非空表示含不支持的内容形态。
    """
    if content is None:
        return "", None
    if isinstance(content, str):
        return content, None
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                return None, "数组元素必须是字符串或对象"
            if item.get("type") != "text":
                return None, "仅支持 text 类型内容块（图像/音频入站本轮未实现）"
            txt = item.get("text")
            if not isinstance(txt, str):
                return None, "text 内容块缺少字符串 text 字段"
            parts.append(txt)
        return "".join(parts), None
    return None, "必须是字符串或内容块数组"


def validate_body(data: Any) -> Tuple[Optional[Tuple[Dict[str, Any], int]],
                                      List[Dict[str, str]], str]:
    """校验 OpenAI 请求体。返回 (err_or_None, 归一化 messages, model_id)。"""
    if not isinstance(data, dict):
        return err_body("请求体必须是 JSON 对象"), [], ""
    cfg = _get_serving_cfg()
    gen = cfg.get("generation") or {}

    raw_model = data.get("model")
    if raw_model is not None and not isinstance(raw_model, str):
        return err_body("model 必须是字符串", param="model"), [], ""
    model_id = raw_model or str(cfg.get("default_model_id") or "")

    messages = data.get("messages")
    if messages is None:
        return err_body("缺少必填字段 messages", param="messages",
                        code="missing_required_parameter"), [], model_id
    if not isinstance(messages, list):
        return err_body("messages 必须是数组", param="messages",
                        code="invalid_type"), [], model_id
    if not messages:
        return err_body("messages 不能为空数组", param="messages",
                        code="empty_messages"), [], model_id

    max_msgs = int(gen.get("max_input_messages") or 32)
    max_chars = int(gen.get("max_content_chars") or 8000)
    norm: List[Dict[str, str]] = []
    for i, msg in enumerate(messages[-max_msgs:]):
        if not isinstance(msg, dict):
            return err_body(f"messages[{i}] 必须是对象", param="messages",
                            code="invalid_type"), [], model_id
        role = msg.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            return err_body(f"messages[{i}].role 非法（允许: {', '.join(_VALID_ROLES)}）",
                            param="messages", code="invalid_role"), [], model_id
        text, perr = _extract_text(msg.get("content"))
        if perr is not None:
            return err_body(f"messages[{i}].content {perr}", param="messages",
                            code="invalid_content"), [], model_id
        if text and len(text) > max_chars:
            return err_body(f"messages[{i}].content 超长（上限 {max_chars} 字符）",
                            param="messages", code="content_too_long"), [], model_id
        norm.append({"role": role, "content": text or ""})

    if bool(data.get("stream")) and not bool((cfg.get("stream") or {}).get("enabled")):
        return err_body("当前版本不支持流式返回（stream=true）", param="stream",
                        code="stream_not_supported"), [], model_id
    return None, norm, model_id


def resolve_backend(model_id: str) -> Tuple[str, Dict[str, Any]]:
    """按配置解析模型对应的后端与元信息（未登记的模型名降级到默认后端）。"""
    cfg = _get_serving_cfg()
    entry = (cfg.get("models") or {}).get(model_id)
    if isinstance(entry, dict):
        return str(entry.get("backend") or cfg.get("default_backend") or "whole_brain"), entry
    return str(cfg.get("default_backend") or "whole_brain"), {"owned_by": "tiandao"}


# ── 推理后端（只调推理入口，零训练逻辑）────────────────────

def get_whole_brain_system():
    """经服务定位器**只读**取全脑系统单例（未启动 → None）。

    刻意不用 IntegrationOrchestrator.get_system() / WholeBrainSystem.get_instance()：
    后两者在无单例时会触发整套系统构建（实测峰值 15GB / 1.5B 权重反量化），
    对外服务只准读已装配好的单例，绝不因一次 HTTP 请求拉起全量后端。
    """
    try:
        from common.L3_0_base.base.module.system_registry import get_system
        return get_system()
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("[P1037] system_registry 不可用: %s", str(e)[:120])
        return None


def _is_placeholder(provider_id: str) -> bool:
    """mock / mock_fallback = 契约层零联网自检占位实现，不冒充生产输出。"""
    return str(provider_id or "") in ("mock", "mock_fallback")


def estimate_tokens(text: str) -> int:
    """token 数启发式估算（≈4 字符/token）。

    诚实标注：这是**估算值**，不是真实分词计数。全脑入口返回的 token_count
    与契约层 usage 优先采用；usage 字段必须有值才符合 OpenAI 规范。
    """
    return max(1, len(text or "") // 4) if text else 0


def _await_whole_brain_system() -> Dict[str, Any]:
    """[P496§12.9] booting 窗口对 POST 等待真实装配就绪（Event 通知，多请求共享、不忙等）。

    Returns: {"system": obj|None, "outcome": ready|timeout|boot_failed|not_booted|wait_disabled,
              "wait_seconds": float, "reason": str, "boot_state": str}
    一切判定只来自 system_registry 真实 registry/boot_state/Event，无 mock。
    """
    cfg = _get_serving_cfg()
    bw = cfg.get("boot_wait") or {}
    out: Dict[str, Any] = {"system": None, "outcome": "not_booted",
                           "wait_seconds": 0.0, "reason": "", "boot_state": "unknown"}
    t_start = time.time()
    # 先取一次，已就绪直接返回
    system = get_whole_brain_system()
    if system is not None and hasattr(system, "chat"):
        out.update({"system": system, "outcome": "ready", "boot_state": "ready"})
        return out
    try:
        from common.L3_0_base.base.module.system_registry import (
            get_boot_state, get_boot_completion_event)
        bs = get_boot_state()
    except Exception:  # noqa: BLE001
        bs = {"state": "not_started"}
    boot_state = str(bs.get("state") or "not_started")
    out["boot_state"] = boot_state
    if not bw.get("enabled", True):
        out["outcome"] = "wait_disabled"
        return out
    if boot_state == "failed":
        out["outcome"] = "boot_failed"
        out["reason"] = str(bs.get("reason") or "unknown")[:200]
        return out
    if boot_state != "booting":
        # not_started：分离部署纯服务进程从未打点，不干等
        out["outcome"] = "not_booted"
        return out
    max_wait = float(bw.get("max_wait_s", 170.0))
    interval = float(bw.get("notify_interval_s", 2.0))
    deadline = t_start + max_wait
    evt = get_boot_completion_event()
    logger.info("[P1037] booting 窗口等待全脑装配 max_wait=%.0fs...", max_wait)
    while True:
        system = get_whole_brain_system()
        if system is not None and hasattr(system, "chat"):
            out.update({"system": system, "outcome": "ready",
                        "wait_seconds": round(time.time() - t_start, 1)})
            return out
        remaining = deadline - time.time()
        if remaining <= 0:
            out.update({"outcome": "timeout",
                        "wait_seconds": round(time.time() - t_start, 1)})
            return out
        # Event 通知等待（多请求共享同一 Event，唤醒后统一复取 system）
        try:
            if evt is not None:
                evt.wait(timeout=min(remaining, interval))
            else:
                time.sleep(min(remaining, interval))
        except Exception:  # noqa: BLE001
            time.sleep(min(remaining, interval))
        # 唤醒后复核 boot_state 是否转 failed
        try:
            bs2 = get_boot_state()
        except Exception:  # noqa: BLE001
            bs2 = {}
        if str(bs2.get("state") or "") == "failed":
            out.update({"outcome": "boot_failed",
                        "reason": str(bs2.get("reason") or "unknown")[:200],
                        "wait_seconds": round(time.time() - t_start, 1)})
            return out


def _backend_whole_brain(payload: Dict[str, Any]) -> Dict[str, Any]:
    """后端一：自研全脑推理入口 WholeBrainSystem.chat（dict in / dict out）。"""
    system = get_whole_brain_system()
    if system is None or not hasattr(system, "chat"):
        awaited = _await_whole_brain_system()
        system = awaited.get("system")
        wait_s = float(awaited.get("wait_seconds") or 0.0)
        if system is not None and hasattr(system, "chat"):
            logger.info("[P1037] booting 窗口等待 %.1fs 后命中 whole_brain", wait_s)
        else:
            outcome = awaited.get("outcome")
            if outcome == "timeout":
                return {"ok": False, "status": 503, "code": "whole_brain_boot_timeout",
                        "message": f"全脑装配等待 {wait_s:.0f}s 仍未就绪，降级 provider",
                        "wait_seconds": wait_s}
            if outcome == "boot_failed":
                return {"ok": False, "status": 503, "code": "whole_brain_boot_failed",
                        "message": f"全脑装配失败: {str(awaited.get('reason') or '')[:160]}",
                        "wait_seconds": wait_s}
            # not_booted / wait_disabled：保持原 unavailable 语义
            return {"ok": False, "status": 503, "code": "whole_brain_unavailable",
                    "message": "全脑系统未启动或未装配 chat 推理入口",
                    "wait_seconds": wait_s, "boot_state": awaited.get("boot_state")}
    try:
        result = system.chat(
            user_input=payload["user_input"],
            session_id=payload["session_id"],
            context=payload["context"],
            teacher_enabled=payload["teacher_enabled"],
            generation_config=payload["generation_config"],
        )
    except Exception as e:  # noqa: BLE001 — L8：推理异常转结构化错误，不裸 500
        logger.error("[P1037] WholeBrainSystem.chat 异常: %s", e, exc_info=True)
        return {"ok": False, "status": 502, "code": "inference_error",
                "message": f"全脑推理异常: {type(e).__name__}: {str(e)[:120]}"}
    if not isinstance(result, dict):
        return {"ok": False, "status": 502, "code": "inference_error",
                "message": "全脑推理入口返回非 dict"}
    if result.get("error"):
        return {"ok": False, "status": 502, "code": "inference_error",
                "message": str(result["error"])[:200]}
    text = str(result.get("response_text") or "")
    return {
        "ok": True,
        "content": text,
        "model": str(result.get("model_used") or payload["model_id"]),
        "finish_reason": "stop" if text.strip() else "length",
        "prompt_tokens": payload["prompt_tokens"],
        "completion_tokens": int(result.get("token_count") or 0) or estimate_tokens(text),
        "latency_ms": float(result.get("latency_ms") or 0.0),
        "extra": {"intent": result.get("intent") or "", "backend": "whole_brain"},
    }


def _backend_provider(payload: Dict[str, Any]) -> Dict[str, Any]:
    """后端二：统一模型契约层 get_provider()（后端由 model_providers.yaml 决定）。"""
    cfg = _get_serving_cfg()
    try:
        from common.L3_0_base.base.model_provider import ChatMessage, get_provider
    except Exception as e:  # noqa: BLE001 — L8：契约层缺失
        return {"ok": False, "status": 503, "code": "provider_unavailable",
                "message": f"模型契约层不可用: {str(e)[:120]}"}
    try:
        provider = get_provider()
    except Exception as e:  # noqa: BLE001 — L8
        return {"ok": False, "status": 503, "code": "provider_unavailable",
                "message": f"模型提供者构建失败: {str(e)[:120]}"}
    if provider is None:
        return {"ok": False, "status": 503, "code": "provider_unavailable",
                "message": "模型提供者为 None"}
    pid = str(getattr(provider, "provider_id", ""))
    if _is_placeholder(pid) and not bool(cfg.get("allow_placeholder_output")):
        return {"ok": False, "status": 503, "code": "placeholder_provider",
                "message": (f"当前 active provider 为占位实现({pid})，不接管对外生产输出；"
                            "请在 configs/model/model_providers.yaml 切换真实后端，"
                            "或设 brain_serving.openai_compat.allow_placeholder_output=true")}
    try:
        msgs = [ChatMessage(role=m["role"], content=m["content"]) for m in payload["messages"]]
        resp = provider.chat(msgs, temperature=payload["temperature"],
                             max_tokens=payload["max_tokens"])
    except Exception as e:  # noqa: BLE001 — L8
        return {"ok": False, "status": 502, "code": "inference_error",
                "message": f"模型契约层调用异常: {type(e).__name__}: {str(e)[:120]}"}
    if not bool(getattr(resp, "ok", False)):
        return {"ok": False, "status": 502, "code": "inference_error",
                "message": f"模型契约层返回失败: {str(getattr(resp, 'error', ''))[:200]}"}
    content = str(getattr(resp, "content", "") or "")
    usage = getattr(resp, "usage", None) or {}
    return {
        "ok": True,
        "content": content,
        "model": str(getattr(resp, "model", "") or payload["model_id"]),
        "finish_reason": str(getattr(resp, "finish_reason", "") or "stop"),
        "prompt_tokens": int(usage.get("prompt_tokens") or payload["prompt_tokens"]),
        "completion_tokens": int(usage.get("completion_tokens") or 0) or estimate_tokens(content),
        "latency_ms": 0.0,
        "extra": {"provider_id": pid, "backend": "provider",
                  "tool_calls": [tc.to_dict() for tc in (getattr(resp, "tool_calls", None) or [])]},
    }


_BACKENDS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "whole_brain": _backend_whole_brain,
    "provider": _backend_provider,
}


def dispatch(payload: Dict[str, Any]) -> Dict[str, Any]:
    """按配置分发到后端；主后端不可用时按 fallback_backend 降级一次。

    错误诚实性：降级链全部失败时，**上报主后端的错误**（更有可操作性），
    并把降级尝试的失败原因附在 message 里 —— 否则主后端真炸（如 inference_error）
    却对外报 fallback 的占位守卫错误，运维会被误导。
    """
    cfg = _get_serving_cfg()
    backend = payload["backend"]
    order = [backend]
    fallback = str(cfg.get("fallback_backend") or "")
    if fallback and fallback != backend:
        order.append(fallback)
    primary: Dict[str, Any] = {}
    attempted: List[str] = []
    for name in order:
        fn = _BACKENDS.get(name)
        if fn is None:
            attempted.append(f"{name}:未注册")
            continue
        out = fn(payload)
        if out.get("ok"):
            return out
        if not primary:
            primary = dict(out)
        attempted.append(f"{name}:{out.get('code') or 'unavailable'}")
    if not primary:
        return {"ok": False, "status": 503, "code": "no_backend",
                "message": "无可用推理后端"}
    if len(attempted) > 1:
        primary["message"] = (f"{primary.get('message') or '推理后端不可用'}"
                              f"（降级链均已尝试: {', '.join(attempted)}）")
    return primary


# ── 请求载荷组装 ───────────────────────────────────────────

def build_payload(messages: List[Dict[str, str]], model_id: str,
                  session_id: str) -> Dict[str, Any]:
    """把 OpenAI messages 拍平成推理入口参数（system/历史走 context）。"""
    gen = _get_serving_cfg().get("generation") or {}
    backend, entry = resolve_backend(model_id)
    system_parts = [m["content"] for m in messages if m["role"] == "system" and m["content"]]
    turn = [m for m in messages if m["role"] != "system"]
    user_input = ""
    for msg in reversed(turn):
        if msg["role"] == "user":
            user_input = msg["content"]
            break
    return {
        "backend": backend,
        "model_id": model_id,
        "model_label": str(entry.get("description") or model_id),
        "user_input": user_input,
        "messages": messages,
        "session_id": session_id,
        "context": {"system_prompt": "\n".join(system_parts),
                    "history": [{"role": m["role"], "content": m["content"]}
                                for m in turn][:-1],
                    "source": "openai_compat"},
        "teacher_enabled": bool(gen.get("teacher_enabled", True)),
        "generation_config": {"temperature": float(gen.get("temperature", 0.7)),
                              "top_p": float(gen.get("top_p", 0.95)),
                              "max_tokens": int(gen.get("max_tokens", 512))},
        "temperature": float(gen.get("temperature", 0.7)),
        "max_tokens": int(gen.get("max_tokens", 512)),
        "prompt_tokens": estimate_tokens("".join(m["content"] for m in messages)),
    }


# ── 响应组装（OpenAI 规范字段名）───────────────────────────

def completion_response(out: Dict[str, Any], model_id: str,
                        completion_id: str, created: int) -> Dict[str, Any]:
    """把后端输出映射成 OpenAI chat.completion 响应体。"""
    prompt_tokens = int(out.get("prompt_tokens") or 0)
    completion_tokens = int(out.get("completion_tokens")
                            or estimate_tokens(out.get("content") or ""))
    backend_name = (out.get("extra") or {}).get("backend", "unknown")
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": out.get("model") or model_id,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": out.get("content") or ""},
            "logprobs": None,
            "finish_reason": out.get("finish_reason") or "stop",
        }],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "system_fingerprint": f"tiandao-{backend_name}",
    }


def models_response() -> Dict[str, Any]:
    """构造 GET /v1/models 的标准清单体。"""
    cfg = _get_serving_cfg()
    now = int(time.time())
    data = [{"id": str(mid), "object": "model", "created": now,
             "owned_by": str((info or {}).get("owned_by") or "tiandao")}
            for mid, info in (cfg.get("models") or {}).items()]
    if not data:
        data = [{"id": str(cfg.get("default_model_id") or "tiandao-whole-brain"),
                 "object": "model", "created": now, "owned_by": "tiandao"}]
    return {"object": "list", "data": data}


def _boot_evidence() -> Dict[str, Any]:
    """[P1037/P496§12.8] 只读 boot 相位信号；分离部署纯服务进程读不到则 not_started。"""
    try:
        from common.L3_0_base.base.module.system_registry import get_boot_state
        return get_boot_state()
    except Exception:  # noqa: BLE001 — L8
        return {"state": "not_started", "error": "registry_unavailable"}


def health_response() -> Dict[str, Any]:
    """构造 GET /health 的服务状态体（只读，不触发系统构建）。

    backends.whole_brain 三态（P496§12.8）：
      - ready    : system 单例已注册且带 chat；
      - booting  : 本进程已 mark_boot_started 但 system 尚未注册（装配窗口，带 phase/耗时）；
      - unavailable : 未打点/装配失败，带 failed reason 或 not_booted_in_this_process。
    """
    cfg = _get_serving_cfg()
    system = get_whole_brain_system()
    ready = system is not None and hasattr(system, "chat")
    bs = _boot_evidence()
    boot_state = bs.get("state") or "not_started"
    if ready:
        wb_state = "ready"
    elif boot_state == "booting":
        wb_state = "booting"
    else:
        wb_state = "unavailable"
    boot_detail = {
        "state": boot_state,
        "phase": bs.get("phase"),
        "elapsed_s": bs.get("elapsed_s"),
        "reason": bs.get("reason"),
        # 分离部署/纯服务进程从未打点：明确标注，不得把"未启动"伪装成装配失败
        "not_booted_in_this_process": (boot_state == "not_started"),
    }
    return {
        "status": "ok" if cfg.get("enabled", True) else "disabled",
        "service": "tiandao-openai-compat",
        "p_ref": "P1037",
        "endpoints": ["/v1/chat/completions", "/v1/models", "/health"],
        "default_backend": cfg.get("default_backend"),
        "default_model": cfg.get("default_model_id"),
        "models": list((cfg.get("models") or {}).keys()),
        "backends": {"whole_brain": wb_state,
                     "provider": "config_driven(model_providers.yaml active)"},
        "boot": boot_detail,
        "stream": bool((cfg.get("stream") or {}).get("enabled")),
        "auth": bool((cfg.get("auth") or {}).get("enabled")),
        "advertise": {k: ports_advertise().get(k)
                      for k in ("host", "advertise_port", "mode")},
    }


__all__ = [
    "err_body", "check_auth", "validate_body", "resolve_backend", "dispatch",
    "build_payload", "completion_response", "models_response", "health_response",
    "get_whole_brain_system", "estimate_tokens", "ports_advertise",
    "_get_serving_cfg", "_reset_cfg_cache",
]
