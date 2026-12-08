"""
轻量外部教导验证器 — 本地Ollama + 免费开源API 作为验证教师

设计原则:
  1. 不依赖外部模型 — 外部API仅作为"教导信号", 核心推理仍在本地
  2. 本地优先 — 先尝试 Ollama, 再尝试免费开源 API
  3. 优雅降级 — 外部不可用时自动回退, 不影响系统运行
  4. 离线可用 — 无网络时完全跳过外部验证, 由三线验证独立工作

支持的教导源 (优先级从高到低):
  1. Ollama 本地     → http://localhost:11434  (免费, 隐私)
  2. HuggingFace 免费  → inference API           (免费, 需token)
  3. 完全离线           → 跳过外部验证, 信任三线结果

用法:
  from common.L4_1_models.cognitive.optimization.external_teacher import ExternalTeacher
  teacher = ExternalTeacher()
  guidance = teacher.ask("这张图片里是什么?", context="...")
  # → {"answer": "...", "confidence": 0.85, "source": "ollama", ...}
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L2_0_tools.path.canon import path_canon

import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib import request, error as urllib_error

import numpy as np

from common.L1_0_definitions.constants.path_constants import DATA_DIR

from ._types import TeacherGuidance

logger = logging.getLogger("ExternalTeacher")

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

_TEACHER_CACHE_DIR: Optional[str] = None

def _get_teacher_cache_dir() -> str:
    global _TEACHER_CACHE_DIR
    if _TEACHER_CACHE_DIR is None:
        _TEACHER_CACHE_DIR = str(path_canon.get_data_dir("teacher_cache"))
        os.makedirs(_TEACHER_CACHE_DIR, exist_ok=True)
    return _TEACHER_CACHE_DIR

def __getattr__(name: str):
    if name == "TEACHER_CACHE_DIR":
        return _get_teacher_cache_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ExternalTeacher(BaseModule):
    """外部教导器 — 为三线验证提供辅助判断

    不替代本地推理, 只提供"第二条意见"来提高验证质量。
    """

    def __init__(self, timeout: float = 15.0, max_retries: int = 2):
        self._timeout = timeout
        self._max_retries = max_retries
        self._available = None
        self._preferred_source = None
        self._cache: Dict[str, TeacherGuidance] = {}
        self._cache_lock = threading.Lock()
        self._stats = {"ollama_hits": 0, "hf_hits": 0, "cache_hits": 0, "fallbacks": 0, "total": 0}

    def is_available(self) -> bool:
        if self._available is None:
            self._available = self._probe_ollama()
            if self._available:
                self._preferred_source = "ollama"
            else:
                self._available = self._probe_huggingface()
                if self._available:
                    self._preferred_source = "huggingface"
        return self._available

    def ask(self, question: str, context: str = "",
            options: List[str] = None) -> Optional[TeacherGuidance]:
        """向外部教师提问

        Args:
          question: 验证问题 (如 "这两个描述是否一致?")
          context:  上下文信息 (感知结果、知识图谱抽取等)
          options:  可选答案列表, 用于约束输出

        Returns:
          TeacherGuidance 或 None (外部不可用时)
        """
        self._stats["total"] += 1

        cache_key = hashlib.md5(
            f"{question}|{context}|{str(options)}".encode()
        ).hexdigest()[:16]

        with self._cache_lock:
            if cache_key in self._cache:
                self._stats["cache_hits"] += 1
                cached = self._cache[cache_key]
                cached.cached = True
                return cached

        if not self.is_available():
            self._stats["fallbacks"] += 1
            return None

        result = None
        for attempt in range(self._max_retries + 1):
            try:
                if self._preferred_source == "ollama":
                    result = self._ask_ollama(question, context, options)
                else:
                    result = self._ask_huggingface(question, context, options)
                if result:
                    break
            except Exception as e:
                logger.debug("教导请求失败 (attempt %d/%d): %s",
                            attempt + 1, self._max_retries + 1, str(e)[:80])
                if attempt < self._max_retries:
                    time.sleep(1.0 * (attempt + 1))

        if result:
            with self._cache_lock:
                self._cache[cache_key] = result
                if len(self._cache) > 500:
                    oldest = sorted(self._cache.keys(),
                                   key=lambda k: self._cache[k].latency_ms)[:100]
                    for k in oldest:
                        del self._cache[k]
        else:
            self._stats["fallbacks"] += 1

        return result

    def teach_verification(self, line1_vector: np.ndarray,
                           line2_vector: np.ndarray,
                           line3_vector: np.ndarray,
                           context: str = "") -> Optional[TeacherGuidance]:
        """教导三线验证 — 让外部模型判断三线输出是否一致"""
        question = (
            "三条验证线分别产生了编码向量。请判断它们是否相互一致: "
            f"Line1(频率): {line1_vector[:8].tolist()}... "
            f"Line2(知识): {line2_vector[:8].tolist()}... "
            f"Line3(回路): {line3_vector[:8].tolist()}... "
            "回答 YES(一致) 或 NO(矛盾), 并给出简短理由。"
        )
        return self.ask(question, context=context,
                       options=["YES - 三条线编码一致",
                                "NO - 存在矛盾",
                                "PARTIAL - 部分一致"])

    def _probe_ollama(self) -> bool:
        try:
            req = request.Request(
                f"{OLLAMA_BASE}/api/tags",
                headers={"Content-Type": "application/json"}
            )
            with request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode())
                models = [m.get("name", "") for m in data.get("models", [])]
                logger.info("Ollama 可用, 模型: %s", models[:3] if models else "无")
                return len(models) > 0
        except Exception as e:
            logger.debug("_probe_ollama 执行失败: %s", e)
            return False

    def _probe_huggingface(self) -> bool:
        if not HF_TOKEN:
            return False
        try:
            req = request.Request(
                "https://api-inference.huggingface.co/models/microsoft/Phi-3-mini-4k-instruct",
                headers={"Authorization": f"Bearer {HF_TOKEN}"}
            )
            with request.urlopen(req, timeout=5):
                return True
        except Exception as e:
            logger.debug("_probe_huggingface 执行失败: %s", e)
            return False

    def _ask_ollama(self, question: str, context: str,
                    options: List[str] = None) -> Optional[TeacherGuidance]:
        t0 = time.time()

        system_prompt = (
            "You are a verification teacher for an AI system. "
            "Your role is to judge whether the system's internal verification lines agree. "
            "Be concise. Prefer short answers like YES/NO/PARTIAL with a brief reason. "
            "Reply in the same language as the question."
        )
        full_prompt = question
        if context:
            full_prompt = f"Context: {context}\n\nQuestion: {question}"
        if options:
            full_prompt += f"\n\nChoose one of: {' | '.join(options)}"

        payload = json.dumps({
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_prompt}
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 128}
        }).encode("utf-8")

        req = request.Request(
            f"{OLLAMA_BASE}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"}
        )

        with request.urlopen(req, timeout=self._timeout) as resp:
            result = json.loads(resp.read().decode())

        answer = result.get("message", {}).get("content", "")
        latency = (time.time() - t0) * 1000

        confidence = self._estimate_confidence(answer, options)
        self._stats["ollama_hits"] += 1

        return TeacherGuidance(
            answer=answer.strip(),
            confidence=confidence,
            source="ollama",
            latency_ms=round(latency, 1),
            model=OLLAMA_MODEL,
        )

    def _ask_huggingface(self, question: str, context: str,
                         options: List[str] = None) -> Optional[TeacherGuidance]:
        t0 = time.time()

        full_prompt = question
        if context:
            full_prompt = f"Context: {context}\nQuestion: {question}"

        payload = json.dumps({
            "inputs": full_prompt,
            "parameters": {"max_new_tokens": 64, "temperature": 0.3}
        }).encode("utf-8")

        req = request.Request(
            "https://api-inference.huggingface.co/models/microsoft/Phi-3-mini-4k-instruct",
            data=payload,
            headers={"Authorization": f"Bearer {HF_TOKEN}",
                     "Content-Type": "application/json"}
        )

        with request.urlopen(req, timeout=self._timeout) as resp:
            result = json.loads(resp.read().decode())

        answer = ""
        if isinstance(result, list) and len(result) > 0:
            answer = result[0].get("generated_text", "")
        elif isinstance(result, dict):
            answer = result.get("generated_text", "")

        latency = (time.time() - t0) * 1000

        answer = answer.replace(full_prompt, "").strip()
        confidence = self._estimate_confidence(answer, options)
        self._stats["hf_hits"] += 1

        return TeacherGuidance(
            answer=answer,
            confidence=confidence,
            source="huggingface",
            latency_ms=round(latency, 1),
            model="Phi-3-mini-4k",
        )

    @staticmethod
    def _estimate_confidence(answer: str, options: List[str] = None) -> float:
        answer_lower = answer.lower()
        if options:
            for opt in options:
                if any(w in answer_lower for w in opt.lower().split()[:3]):
                    return 0.75
        if any(w in answer_lower for w in ["yes", "no", "partial", "一致", "矛盾"]):
            return 0.70
        if len(answer) > 5:
            return 0.50
        return 0.35

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self._stats,
            "available": self._available or False,
            "preferred": self._preferred_source or "none",
            "cache_size": len(self._cache),
        }


class TeacherGuidedVerification(BaseModule):
    """教师引导的三线验证 — 将外部教导与三线验证融合

    外部教师不取代三线验证, 而是:
      - 当三线结果矛盾时, 用教师判断来调解
      - 当三线结果置信度低时, 用教师来增强
    """

    def __init__(self, teacher: ExternalTeacher = None, threshold: float = 0.5):
        self.teacher = teacher or ExternalTeacher()
        self.threshold = threshold

    def verify(self, triple_result, context: str = "") -> Dict[str, Any]:
        """融合外部教导的验证"""
        # [修复 2026-08-17 懒加载死引用] .verification_types 无实现 → 真实落点
        from common.L1_0_definitions.types.verification_types import ConsistencyCheck

        raw = triple_result
        guided = {
            "raw_passed": raw.passed if hasattr(raw, 'passed') else False,
            "raw_similarity": raw.overall_similarity if hasattr(raw, 'overall_similarity') else 0.0,
            "teacher_consulted": False,
            "teacher_verdict": None,
            "final_passed": raw.passed if hasattr(raw, 'passed') else False,
        }

        if guided["raw_passed"]:
            return guided

        guidance = self.teacher.ask(
            question="The triple verification failed. Should I trust the raw sensor data anyway?",
            context=f"Similarity={guided['raw_similarity']:.3f}, Context={context}",
            options=["YES - trust raw data", "NO - reject", "RETRY - need more data"]
        )

        if guidance is None:
            return guided

        guided["teacher_consulted"] = True
        guided["teacher_verdict"] = guidance.answer
        guided["teacher_confidence"] = guidance.confidence

        if "yes" in guidance.answer.lower() and guidance.confidence > 0.5:
            guided["final_passed"] = True

        return guided


__all__ = ["ExternalTeacher", "TeacherGuidance", "TeacherGuidedVerification"]
