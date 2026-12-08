# -*- coding: utf-8 -*-
import os
from pathlib import Path
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from common.L1_0_definitions.brand import get_env_var
import logging
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
from enum import Enum

from common.L3_0_base import BaseModule


class LlamaEngineStatus(Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class LlamaModelInfo:
    path: str
    params: str
    size_gb: float
    architecture: str
    quant: str
    context_size: int


class LlamaCppEngine(BaseModule):
    """
    (P37 审计：项目共约100个Engine类。LlamaCppEngine是llama.cpp推理引擎(L3)，GGUF加载+量化检测+GPU加速。注意：Enum类型LlamaEngineStatus也在同一文件中，不要混淆。)

    llama.cpp 推理引擎 — GGUF 加载 + 量化检测 + GPU 加速

    封装 llama-cpp-python，为天道系统提供本地 LLM 推理能力。

    安装: pip install llama-cpp-python

    模型搜索路径（按优先级）:
    1. 显式传入的 model_path
    2. 环境变量 TIANDAO_LLM_MODEL
    3. data/models/ 目录下的 .gguf 文件
    4. 自动从 HuggingFace 推荐轻量中文模型

    推荐模型（按硬件）:
    - <= 8GB RAM: Qwen2.5-0.5B-Instruct-Q4_K_M.gguf  (~400MB)
    - <= 16GB RAM: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf (~1.2GB)
    - >= 32GB RAM: Qwen2.5-7B-Instruct-Q4_K_M.gguf    (~5GB)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_ctx: int = 2048,
        n_gpu_layers: int = 0,
        n_threads: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        max_tokens: int = 512,
        verbose: bool = False,
        seed: int = 42,
    ):
        super().__init__(name='LlamaCppEngine')
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.n_threads = n_threads
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.verbose = verbose
        self.seed = seed

        self._llm: Any = None
        self._status = LlamaEngineStatus.UNLOADED
        self._model_info: Optional[LlamaModelInfo] = None
        self._token_count = 0
        self._generation_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._status == LlamaEngineStatus.READY

    @property
    def status(self) -> LlamaEngineStatus:
        return self._status

    @property
    def model_info(self) -> Optional[LlamaModelInfo]:
        return self._model_info

    def load(self, model_path: Optional[str] = None) -> bool:
        if self.is_loaded:
            return True

        path = model_path or self.model_path or self._auto_find_model()
        if not path:
            self._status = LlamaEngineStatus.ERROR
            self.logger.error("未找到 GGUF 模型文件。请设置环境变量 TIANDAO_LLM_MODEL 或传入 model_path。")
            return False

        self.model_path = path
        self._status = LlamaEngineStatus.LOADING

        try:
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=str(path),
                n_ctx=self.n_ctx,
                n_gpu_layers=self.n_gpu_layers,
                n_threads=self.n_threads,
                verbose=self.verbose,
                seed=self.seed,
            )

            self._model_info = LlamaModelInfo(
                path=str(path),
                params=self._detect_params(os.path.getsize(path)),
                size_gb=os.path.getsize(path) / (1024**3),
                architecture=self._detect_arch(path),
                quant=self._detect_quant(path),
                context_size=self.n_ctx,
            )

            self._status = LlamaEngineStatus.READY
            self.logger.info(
                "模型加载成功: %s (%s, %.1fGB, ctx=%d)",
                os.path.basename(str(path)),
                self._model_info.params,
                self._model_info.size_gb,
                self.n_ctx,
            )
            return True

        except ImportError:
            self._status = LlamaEngineStatus.ERROR
            self.logger.error("llama-cpp-python 未安装。请执行: pip install llama-cpp-python")
            return False
        except Exception as e:
            self._status = LlamaEngineStatus.ERROR
            self.logger.error("模型加载失败: %s", e)
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not self.is_loaded:
            success = self.load()
            if not success:
                return {
                    "text": "",
                    "error": "模型未加载",
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                }

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens

        try:
            response = self._llm.create_chat_completion(
                messages=messages,
                temperature=temp,
                top_p=self.top_p,
                top_k=self.top_k,
                max_tokens=max_tok,
                stop=stop or [],
            )

            choice = response["choices"][0]
            usage = response.get("usage", {})
            text = choice["message"]["content"].strip()

            self._token_count += usage.get("completion_tokens", 0) + usage.get("prompt_tokens", 0)
            self._generation_count += 1

            return {
                "text": text,
                "usage": usage,
                "finish_reason": choice.get("finish_reason", "unknown"),
            }

        except Exception as e:
            self.logger.error("生成失败: %s", e)
            return {
                "text": "",
                "error": str(e),
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }

    def generate_raw(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        result = self.generate(prompt, temperature=temperature, max_tokens=max_tokens)
        return result.get("text", "")

    def unload(self):
        self._llm = None
        self._status = LlamaEngineStatus.UNLOADED
        self._model_info = None

    def _auto_find_model(self) -> Optional[str]:
        env_path = get_env_var("LLM_MODEL")
        if env_path and os.path.exists(env_path):
            return env_path

        search_dirs = [
            str(PROJECT_ROOT / "data" / "models"),
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "models"),
        ]
        for d in search_dirs:
            if os.path.isdir(d):
                for fn in sorted(os.listdir(d)):
                    if fn.endswith(".gguf"):
                        return os.path.join(d, fn)

        return None

    @staticmethod
    def _detect_params(size_bytes: int) -> str:
        size_mb = size_bytes / (1024 * 1024)
        if size_mb < 600:
            return "0.5B"
        elif size_mb < 1500:
            return "1.5B"
        elif size_mb < 4000:
            return "3B"
        elif size_mb < 7000:
            return "7B"
        elif size_mb < 15000:
            return "13B"
        return ">13B"

    @staticmethod
    def _detect_arch(path_str: str) -> str:
        text = str(path_str).lower()
        for arch in ["qwen", "llama", "mistral", "gemma", "phi", "baichuan", "chatglm", "yi", "deepseek"]:
            if arch in text:
                return arch
        return "unknown"

    @staticmethod
    def _detect_quant(path_str: str) -> str:
        text = str(path_str).lower()
        for q in ["q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "q3_k_m", "q2_k"]:
            if q in text:
                return q.upper()
        return "unknown"

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "status": self._status.value,
            "model_path": self.model_path,
            "model_info": {
                "params": self._model_info.params if self._model_info else "N/A",
                "size_gb": round(self._model_info.size_gb, 2) if self._model_info else 0,
                "architecture": self._model_info.architecture if self._model_info else "N/A",
                "quant": self._model_info.quant if self._model_info else "N/A",
                "context_size": self.n_ctx,
            } if self._model_info else None,
            "total_tokens": self._token_count,
            "total_generations": self._generation_count,
            "gpu_layers": self.n_gpu_layers,
        }


__all__ = ["LlamaEngineStatus", "LlamaModelInfo", "LlamaCppEngine"]
