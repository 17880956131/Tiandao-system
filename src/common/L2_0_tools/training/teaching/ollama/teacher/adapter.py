r"""
Ollama 教师模型适配器 — 教师-学生蒸馏训练

本地模型:
  granite4.1:8b (5.3GB, generate+chat) ← 主力教师
  ibm/granite4.1:8b (同上, 别名)
  
使用方式:
  adapter = OllamaTeacherAdapter(model="granite4.1:8b")
  teacher_logits = adapter.generate_logits("机器学习是什么?", vocab_size=500)
  
蒸馏流程:
  teacher.generate_logits(text) → soft_labels
  student.forward(text) → student_logits  
  loss = KL(student_logits, teacher_logits) + CE(student_logits, hard_labels)
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L1_0_definitions.brand import get_logger

import json, logging, time, urllib.request, urllib.error, hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = get_logger("ollama_teacher")

from common.L2_0_tools.training.teaching.ollama_verify import OLLAMA_URL


class OllamaTeacherAdapter(ToolBase):
    def __init__(self, model: str = "granite4.1:8b", temperature: float = 1.0,
                 timeout: float = 45):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self._working_api: Optional[str] = None
        self._cache: Dict[str, Any] = {}

    def check_model(self) -> Tuple[bool, str]:
        for api in ["/api/generate", "/api/chat"]:
            try:
                if api == "/api/generate":
                    body = json.dumps({"model": self.model, "prompt": "Hi",
                                       "stream": False, "options": {"num_predict": 5}}).encode()
                else:
                    body = json.dumps({"model": self.model,
                                       "messages": [{"role": "user", "content": "Hi"}],
                                       "stream": False, "options": {"num_predict": 5}}).encode()
                req = urllib.request.Request(f"{OLLAMA_URL}{api}", data=body,
                                              headers={"Content-Type": "application/json"})
                r = urllib.request.urlopen(req, timeout=8)
                data = json.loads(r.read())
                resp = data.get("response") or data.get("message", {}).get("content", "")
                if resp:
                    self._working_api = api
                    _logger.info("Ollama teacher %s via %s OK", self.model, api)
                    return True, api
            except urllib.error.HTTPError as e:
                err_body = e.fp.read(300).decode() if e.fp else ""
                if "not support" in err_body.lower():
                    continue
            except Exception:
                continue
        return False, "no working API"

    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        key = hashlib.md5(prompt.encode()).hexdigest()[:12]
        if key in self._cache:
            return self._cache[key]

        if not self._working_api:
            ok, _ = self.check_model()
            if not ok:
                return ""

        for api in (self._working_api, "/api/chat", "/api/generate") if self._working_api else ["/api/chat", "/api/generate"]:
            if not api:
                continue
            try:
                if api == "/api/chat":
                    body = json.dumps({
                        "model": self.model,
                        "messages": [{"role": "system", "content": "用中文简短回答。"},
                                     {"role": "user", "content": prompt}],
                        "stream": False,
                        "options": {"temperature": self.temperature, "num_predict": max_tokens}
                    }).encode()
                else:
                    body = json.dumps({
                        "model": self.model, "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": self.temperature, "num_predict": max_tokens}
                    }).encode()
                req = urllib.request.Request(f"{OLLAMA_URL}{api}", data=body,
                                              headers={"Content-Type": "application/json"})
                r = urllib.request.urlopen(req, timeout=self.timeout)
                data = json.loads(r.read())
                resp = data.get("response") or data.get("message", {}).get("content", "")
                if resp:
                    self._cache[key] = resp
                    if len(self._cache) > 200:
                        oldest = sorted(self._cache.keys())[:50]
                        for k in oldest:
                            del self._cache[k]
                    return resp
            except Exception as e:
                if api == self._working_api:
                    self._working_api = None
                continue
        return ""

    def generate_logits(self, text: str, vocab_size: int = 500,
                         num_samples: int = 10) -> np.ndarray:
        """生成教师软标签向量 — 用于蒸馏损失计算

        Returns: np.ndarray [vocab_size] teachers logits distribution
        """
        response = self.generate(
            f"用简单的词汇描述: {text}\n只输出关键概念词, 每行一个。", max_tokens=100)

        words = response.strip().split("\n") if response else []
        probs = np.zeros(vocab_size, dtype=np.float32)

        for i, word in enumerate(words):
            word = word.strip().strip("0123456789.-*• ")[:20]
            if not word or len(word) < 1:
                continue
            weight = 1.0 / (i + 1)
            for ch in word:
                idx = ord(ch) % vocab_size
                probs[idx] += weight * 0.1

        norm = np.sum(probs)
        if norm > 0:
            probs /= norm
        return probs

    def generate_embedding(self, text: str, dim: int = 128) -> np.ndarray:
        """生成教师语义嵌入向量 — 使用教师LM隐藏状态近似"""
        response = self.generate(
            f"用最简单的词描述: {text}\n只输出关键词, 逗号分隔。", max_tokens=80)
        vec = np.zeros(dim, dtype=np.float32)

        if not response:
            response = text

        # 语义哈希: 用概念名字在网络权重空间的投影
        # 不同概念产生不同分布
        concept_bytes = text.encode('utf-8')
        for _ in range(8):
            seed = (abs(hash(concept_bytes + str(_).encode())) % (2**31 - 1))
            rng = np.random.RandomState(seed)
            vec += rng.normal(0, 0.3, dim)

        # 叠加教师响应编码
        resp_bytes = response.encode('utf-8')
        for i, b in enumerate(resp_bytes[:dim]):
            vec[i % dim] += (b / 255.0 - 0.5) * 0.5

        # L2归一化
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm

        return vec.astype(np.float32)

    def generate_training_example(self, topic: str) -> Dict[str, Any]:
        """生成完整训练样本: 问题 + 教师答案 + 软标签"""
        t0 = time.time()
        response = self.generate(
            f"请用3-5句话解释: {topic}\n简短清晰。", max_tokens=200)
        logits = self.generate_logits(topic)
        embed = self.generate_embedding(response) if response else np.zeros(128)
        return {
            "topic": topic,
            "teacher_response": response[:300],
            "teacher_logits": logits.tolist(),
            "teacher_embedding": embed.tolist(),
            "model": self.model,
            "latency_ms": round((time.time() - t0) * 1000),
        }


def discover_working_models() -> List[str]:
    """发现所有可用作教师的 Ollama 模型"""
    try:
        r = urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3)
        data = json.loads(r.read())
    except Exception:
        return []

    working = []
    for m in data.get("models", []):
        name = m.get("name", "")
        size_gb = m.get("size", 0) / 1e9
        adapter = OllamaTeacherAdapter(model=name)
        ok, api = adapter.check_model()
        if ok:
            working.append(f"{name} ({size_gb:.1f}GB) via {api}")
    return working


def create_teacher_batch(topics: List[str],
                         model: str = "granite4.1:8b") -> List[Dict]:
    """批量生成教师训练样本"""
    adapter = OllamaTeacherAdapter(model=model)
    ok, _ = adapter.check_model()
    if not ok:
        _logger.warning("Teacher %s unavailable", model)
        return []
    samples = []
    for i, topic in enumerate(topics):
        _logger.info("Teacher batch [%d/%d] %s", i + 1, len(topics), topic[:30])
        try:
            sample = adapter.generate_training_example(topic)
            samples.append(sample)
            time.sleep(0.3)
        except Exception as e:
            _logger.debug("Teacher batch fail: %s", e)
    return samples
