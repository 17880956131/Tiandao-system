from __future__ import annotations
from common.L3_0_base import BaseModule

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from common.L1_0_definitions.strict_init import handle_init_error

import numpy as np
import yaml


_logger = logging.getLogger("PreprocVocabCoordinator")

DEFAULT_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "configs",
)


class PreprocVocabCoordinator(BaseModule):
    def __init__(self, config_path: Optional[str] = None):
        # P327: 优先走配置路由（配置文件已迁移到 configs/pipelines/）；
        # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("preprocessing_vocab", required=False)
            if _routed and not config_path:
                config_path = _routed
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            _logger.debug("__init__ 执行失败: %s", e)
        config_path = config_path or os.path.join(
            DEFAULT_CONFIG_DIR, "preprocessing_vocab.yaml",
        )
        self._config_path = config_path
        self._config: Dict[str, Any] = {}
        self._preprocessor = None
        self._tokenizer = None
        self._gpu_engine = None
        self._text_buffer: List[str] = []
        self._build_count = 0
        self._last_build_at = 0.0
        self._ready = False

        self._load_config()
        self._init_components()

    def _load_config(self):
        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f) or {}
            _logger.info("[Coordinator] 配置已加载: %s", self._config_path)
        except Exception as e:  # noqa: BLE001
            handle_init_error("vocab_coordinator", e, logger=_logger)
            _logger.warning("[Coordinator] 配置加载失败 %s, 使用默认值", e)
            self._config = {}

    def _init_components(self):
        pp_cfg = self._config.get("preprocessing", {})
        vis_cfg = pp_cfg.get("visual", {})
        gpu_cfg = pp_cfg.get("gpu_inference", {})
        vocab_cfg = self._config.get("vocabulary", {})

        try:
            from common.L4_0_engines.pipelines.infra.preprocessor import (
                PipelinePreprocessor, GPUInferenceEngine, SemanticVerifier,
                _preprocessor, _gpu_engine,
            )
            _preprocessor.target_size = tuple(vis_cfg.get("target_size", [32, 32]))
            _preprocessor.sensory_dim = vis_cfg.get("sensory_dim", 256)
            _preprocessor.latent_dim = vis_cfg.get("latent_dim", 128)
            self._preprocessor = _preprocessor

            _gpu_engine._max_batch = gpu_cfg.get("batch_size", 8)
            self._gpu_engine = _gpu_engine
        except Exception as e:  # noqa: BLE001
            handle_init_error("vocab_coordinator", e, logger=_logger)
            _logger.warning("[Coordinator] 预处理组件初始化失败: %s", e)

        try:
            from common.L4_0_engines.language.tokenizer.tokenizer import (
                TiandaoTokenizer,
                get_tokenizer
            )
            tok = get_tokenizer()
            tok.max_vocab = vocab_cfg.get("max_vocab", 8192)
            tok.max_chars = vocab_cfg.get("max_chars", 4096)
            tok.embed_dim = vocab_cfg.get("embed_dim", 128)
            if not tok._built:
                tok._init_char_vocab()
            self._tokenizer = tok
        except Exception as e:  # noqa: BLE001
            handle_init_error("vocab_coordinator", e, logger=_logger)
            _logger.warning("[Coordinator] 词汇表初始化失败: %s", e)

        self._ready = self._preprocessor is not None and self._tokenizer is not None
        _logger.info(
            "[Coordinator] 初始化完成: preprocessor=%s tokenizer=%s gpu=%s",
            self._preprocessor is not None,
            self._tokenizer is not None,
            self._gpu_engine is not None,
        )

    def preprocess_and_tokenize(self, raw_frame: np.ndarray,
                                 accompanying_texts: Optional[List[str]] = None
                                 ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "preprocessed": False,
            "tokens": [],
            "vocab_updated": False,
        }

        if self._preprocessor is not None and raw_frame is not None:
            pre = self._preprocessor.preprocess(raw_frame)
            result["preprocessed"] = True
            result["sensory_vector"] = pre["sensory_vector"]
            result["frame_index"] = pre["frame_index"]
            result["edges"] = pre.get("edges")

        texts = list(accompanying_texts or [])
        if texts and self._tokenizer is not None:
            token_ids_list = []
            for text in texts:
                ids = self._tokenizer.encode(text, max_len=128)
                token_ids_list.append(ids)
            result["tokens"] = token_ids_list
            result["text_count"] = len(texts)

        self._feed_text_buffer(texts)
        result["vocab_updated"] = self._try_auto_extend()
        result["vocab_size"] = self.vocab_size
        return result

    def _feed_text_buffer(self, texts: List[str]):
        if not texts:
            return
        pipe_cfg = self._config.get("pipeline_integration", {})
        if not pipe_cfg.get("update_on_new_text", True):
            return
        self._text_buffer.extend(texts)
        max_buf = pipe_cfg.get("max_texts_buffer", 500)
        if len(self._text_buffer) > max_buf:
            self._text_buffer = self._text_buffer[-max_buf:]

    def _try_auto_extend(self) -> bool:
        pipe_cfg = self._config.get("pipeline_integration", {})
        min_trigger = pipe_cfg.get("min_new_texts_to_trigger", 10)
        if len(self._text_buffer) < min_trigger:
            return False
        if time.time() - self._last_build_at < 30:
            return False
        return self.build_vocabulary()

    def build_vocabulary(self) -> bool:
        if self._tokenizer is None or not self._text_buffer:
            return False
        vocab_cfg = self._config.get("vocabulary", {})
        try:
            self._tokenizer.build_from_texts(
                self._text_buffer,
                min_freq=vocab_cfg.get("min_freq_build", 1),
                max_subword_len=vocab_cfg.get("max_subword_len", 4),
            )
            self._build_count += 1
            self._last_build_at = time.time()

            pipe_cfg = self._config.get("pipeline_integration", {})
            if pipe_cfg.get("auto_save_on_build", True):
                self._tokenizer.save()

            _logger.info(
                "[Coordinator] 词汇表重建 #%d: %d tokens from %d texts",
                self._build_count, self._tokenizer.vocab_size,
                len(self._text_buffer),
            )
            return True
        except Exception as e:
            _logger.warning("[Coordinator] 词汇表构建失败: %s", e)
            return False

    def enforce_build_from_config(self) -> bool:
        pipe_cfg = self._config.get("pipeline_integration", {})
        if not pipe_cfg.get("auto_build_on_start", True):
            return False
        return self.build_vocabulary()

    def inject_into_pipeline_context(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(ctx)

        if self._preprocessor is not None:
            result["preprocessor_ready"] = True
            result["preprocessor_frame_count"] = self._preprocessor.frame_counter
            last = self._preprocessor.last_preprocessed
            if last:
                result["last_preprocessed_frame"] = last.get("frame_index", 0)

        if self._tokenizer is not None:
            result["tokenizer_ready"] = True
            result["vocab_size"] = self._tokenizer.vocab_size
            result["vocab_built"] = self._tokenizer._built
            result["vocab_build_count"] = self._build_count
            result["text_buffer_size"] = len(self._text_buffer)

        if self._gpu_engine is not None and self._gpu_engine.is_ready():
            result["gpu_device"] = self._gpu_engine.device

        return result

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size if self._tokenizer else 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def config(self) -> Dict[str, Any]:
        return dict(self._config)

    def get_stats(self) -> Dict[str, Any]:
        stats = {
            "coordinator_ready": self._ready,
            "build_count": self._build_count,
            "text_buffer_size": len(self._text_buffer),
            "last_build_ago_s": round(time.time() - self._last_build_at, 1)
            if self._last_build_at else None,
        }
        if self._tokenizer:
            stats.update(self._tokenizer.get_stats())
        if self._preprocessor:
            stats["preprocessor_frames"] = self._preprocessor.frame_counter
        return stats


_coordinator: Optional[PreprocVocabCoordinator] = None


def get_coordinator(config_path: Optional[str] = None) -> PreprocVocabCoordinator:
    global _coordinator
    if _coordinator is None:
        _coordinator = PreprocVocabCoordinator(config_path=config_path)
    return _coordinator
