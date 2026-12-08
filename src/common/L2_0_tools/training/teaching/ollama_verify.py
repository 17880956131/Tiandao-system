from __future__ import annotations
from common.L1_0_definitions.brand import get_logger
r"""
Ollama 本地模型验证线 — 接入三线验证系统

本地已安装模型:
  llama3.1:8b, qwen2.5:7b-instruct, granite4.1:8b, minicpm-v, llava:7b

集成到 TripleLineVerification 的三条线:
  线1 频率线: 已有 (传感器→认知频率)
  线2 KG线: 已有 + OwnThink 扩展
  线3 回路线: 已有 (Transformer隐藏状态)
  ── 新增 ──
  线4 LLM验证: Ollama本地模型 → 事实校验 + 知识推理 + 矛盾检测

使用方式:
  POST /api/verify/ollama
    {"query": "北京是中国的首都吗?", "model": "qwen2.5:7b-instruct"}
"""

import json, logging, re, time
from typing import Any, Dict, List, Optional, Tuple

# L4 知识图谱验证桥（可选 — 缺失时降级为无 KG 验证）
try:
    from common.L4_0_engines.knowledge.graph.kg.verify.bridge import query_kg_facts
except ImportError:
    def query_kg_facts(query: str) -> Dict:  # type: ignore
        return {}

_logger = get_logger("ollama_verify")

OLLAMA_URL = "http://localhost:11434"


def check_ollama_alive() -> bool:
    try:
        # [2026-10-08 加固] 先 socket 层短超时探活，避免 urlopen 在 Windows
        # connect 阶段挂起（实测本地无 ollama 时 connect 可阻塞 30s+）
        import socket
        with socket.create_connection(("localhost", 11434), timeout=2):
            pass
        import urllib.request
        r = urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=2)
        data = json.loads(r.read())
        return len(data.get("models", [])) > 0
    except Exception:
        return False


def list_ollama_models() -> List[Dict]:
    try:
        import urllib.request
        r = urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3)
        data = json.loads(r.read())
        return [{"name": m["name"], "size": m.get("size", 0)}
                for m in data.get("models", [])]
    except Exception:
        return []


def ollama_generate(prompt: str, model: str = "qwen2.5-coder:3b",
                    temperature: float = 0.3, max_tokens: int = 1024) -> str:
    """调用 Ollama 生成 (自动回退到可用模型)"""
    import urllib.request
    # 优先尝试 api/chat 接口 (兼容更多模型)
    for api, build_body in [
        ("/api/chat", lambda: json.dumps({
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens}
        }).encode()),
        ("/api/generate", lambda: json.dumps({
            "model": model, "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens}
        }).encode()),
    ]:
        try:
            body = build_body()
            req = urllib.request.Request(OLLAMA_URL + api, data=body,
                                          headers={"Content-Type": "application/json"})
            r = urllib.request.urlopen(req, timeout=120)
            result = json.loads(r.read())
            resp = result.get("response") or result.get("message", {}).get("content", "")
            if resp:
                return resp
        except urllib.error.HTTPError as e:
            err = e.fp.read(300).decode() if e.fp else ""
            if "not support" in err.lower():
                continue
        except Exception:
            continue

    # 最终回退到已知可用的模型
    for fallback_model in ["qwen2.5-coder:3b", "qwen3.5:latest", "qwen3.5-8k:latest", "qwen3.5-16k:latest"]:
        try:
            body = json.dumps({
                "model": fallback_model, "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens}
            }).encode()
            req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=body,
                                          headers={"Content-Type": "application/json"})
            r = urllib.request.urlopen(req, timeout=120)
            result = json.loads(r.read())
            return result.get("response", "")
        except Exception:
            continue

    return ""


def ollama_fact_check(claim: str, kg_facts: Dict[str, Any],
                      model: str = "qwen2.5-coder:3b") -> Dict[str, Any]:
    """用 Ollama 验证事实 vs KG"""
    facts_text = json.dumps(kg_facts, ensure_ascii=False, indent=2)[:800] if kg_facts else "(无已知知识)"
    prompt = f"""判断以下陈述是否正确。

已知: {facts_text}
陈述: "{claim}"

只输出: TRUE 或 FALSE，然后一行解释。"""
    try:
        response = ollama_generate(prompt, model=model, temperature=0.1, max_tokens=200)
        if not response:
            return {"consistent": True, "confidence": 0.5, "reason": "模型未响应",
                    "model": model, "fallback": True}
        response_upper = response.strip().upper()
        is_true = response_upper.startswith("TRUE")
        # 简单关键词判断
        if not is_true and not response_upper.startswith("FALSE"):
            is_true = "TRUE" in response_upper.split("\n")[0]
        return {
            "consistent": is_true,
            "confidence": 0.85 if "TRUE" in response_upper else 0.3,
            "reason": response.strip().split("\n")[0][:200] if response else "",
            "model": model,
            "raw_response": response[:300],
        }
    except Exception as e:
        _logger.debug("Ollama fact check failed: %s", e)
    return {"consistent": True, "confidence": 0.5,
            "reason": "异常回退", "model": model, "fallback": True}


def ollama_knowledge_extract(text: str, model: str = "qwen2.5-coder:3b") -> List[Dict]:
    """用 Ollama 从文本中提取三元组"""
    prompt = f"""从以下文本中提取知识三元组。每行一条，格式: 主语|谓语|宾语

文本:
{text[:500]}

只输出三元组，每行一个，用 | 分隔:"""
    try:
        response = ollama_generate(prompt, model=model, temperature=0.2, max_tokens=300)
        triples = []
        for line in response.split("\n"):
            line = line.strip()
            if "|" in line and not line.startswith("#"):
                parts = line.split("|", 2)
                if len(parts) >= 3:
                    triples.append({"subject": parts[0].strip(), "predicate": parts[1].strip(),
                                    "object": parts[2].strip(), "source": "ollama_extract"})
        return triples
    except Exception:
        return []


def ollama_verify_three_lines(claim: str, kg_facts: Optional[Dict] = None,
                              model: str = "qwen2.5-coder:3b") -> Dict[str, Any]:
    """四线联合验证: KG + Ollama 双模型交叉"""

    if not kg_facts:
        kg_facts = query_kg_facts(claim.split("是")[0].strip() if "是" in claim else claim)

    # 线2: KG 验证
    kg_result = {"has_facts": len(kg_facts) > 0, "fact_count": len(kg_facts),
                 "sample": dict(list(kg_facts.items())[:5])}

    # 线4: Ollama 验证
    ollama_result = ollama_fact_check(claim, kg_facts, model=model)

    # 计算一致性
    agreement = 1.0
    if kg_result["has_facts"] and not ollama_result.get("consistent", True):
        agreement = 0.3
    elif not kg_result["has_facts"] and ollama_result.get("consistent", True):
        agreement = 0.7

    return {
        "claim": claim,
        "kg_line": kg_result,
        "ollama_line": ollama_result,
        "cross_agreement": round(agreement, 3),
        "model_used": model,
    }


# [2026-10-08 修复] 原顶层 import 即连 ollama（探测挂起会阻塞导入方；训练主循环
# 导入本模块被卡数分钟，实测 faulthandler 抓 socket connect 30s+）。改为惰性探测：
# 模块导入零网络 IO，首次真正使用时才探测并缓存结果，失败不重试。
_OLLAMA_PROBE_CACHE: Optional[bool] = None
_OLLAMA_MODELS_CACHE: Optional[List[Dict]] = None
_OLLAMA_PREFERRED_CACHE: Optional[List[str]] = None


def _ensure_ollama() -> bool:
    """惰性探测 ollama 可用性（首次调用探测，结果缓存；失败缓存 False 不阻塞）"""
    global _OLLAMA_PROBE_CACHE, _OLLAMA_MODELS_CACHE, _OLLAMA_PREFERRED_CACHE
    if _OLLAMA_PROBE_CACHE is None:
        _OLLAMA_PROBE_CACHE = check_ollama_alive()
        if _OLLAMA_PROBE_CACHE:
            _OLLAMA_MODELS_CACHE = list_ollama_models()
            _OLLAMA_PREFERRED_CACHE = [
                m["name"] for m in _OLLAMA_MODELS_CACHE
                if any(x in m["name"].lower()
                       for x in ("qwen", "llama", "granite", "glm"))]
            _logger.info("Ollama ready: %d models, preferred: %s",
                         len(_OLLAMA_MODELS_CACHE), _OLLAMA_PREFERRED_CACHE[:3])
        else:
            _logger.debug("Ollama 不可用（惰性探测失败，缓存 False）")
    return _OLLAMA_PROBE_CACHE


# 兼容旧接口：模块级常量（惰性填充，导入不联网）
OLLAMA_AVAILABLE = False
MODELS: List[Dict] = []
PREFERRED_MODELS: List[str] = []
