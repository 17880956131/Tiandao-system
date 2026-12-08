from __future__ import annotations
import hashlib
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from common.L1_0_definitions.types.extraction_types import ExtractResult, ModelIdentity

_l = logging.getLogger(__name__)


class BaseExtractor(ABC):
    def __init__(self, model_path: str, identity: ModelIdentity):
        self.model_path = model_path
        self.identity = identity
        self._cache: Dict[str, Any] = {}

    @abstractmethod
    def extract_config(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def extract_weights(self) -> Dict[str, np.ndarray]:
        ...

    @abstractmethod
    def extract_vocab(self) -> Dict[str, int]:
        ...

    def extract_all(self) -> ExtractResult:
        start = time.time()
        errors = []
        warnings = []
        config = {}
        weights = {}
        vocab = {}
        tokenizer_cfg = {}
        gen_cfg = {}
        preproc_cfg = {}
        train_meta = {}
        model_card = {}
        aux_files = {}

        try:
            config = self.extract_config()
        except Exception as e:
            errors.append(f"config extraction failed: {e}")

        try:
            weights = self.extract_weights()
        except Exception as e:
            errors.append(f"weight extraction failed: {e}")
            warnings.append("weights unavailable, vocab-only mode")

        try:
            vocab = self.extract_vocab()
        except Exception as e:
            errors.append(f"vocab extraction failed: {e}")

        try:
            tokenizer_cfg = self.extract_tokenizer_config()
        except Exception as e:
            warnings.append(f"tokenizer_config unavailable: {e}")

        try:
            gen_cfg = self.extract_generation_config()
        except Exception as e:
            _l.debug("ext-1: %s", e)

        try:
            preproc_cfg = self.extract_preprocessor_config()
        except Exception as e:
            _l.debug("ext-2: %s", e)

        try:
            train_meta = self.extract_training_meta()
        except Exception as e:
            _l.debug("ext-3: %s", e)

        try:
            model_card = self.extract_model_card()
        except Exception as e:
            _l.debug("ext-4: %s", e)

        try:
            aux_files = self.extract_aux_files()
        except Exception as e:
            _l.debug("ext-5: %s", e)

        elapsed = time.time() - start
        return ExtractResult(
            model_id=hashlib.sha256(
                f"{self.model_path}{time.time()}".encode()).hexdigest()[:16],
            source=self.model_path,
            framework=self.identity.framework.value,
            weights=weights, params=config, vocab=vocab,
            metadata=self.identity.to_dict(),
            tokenizer_config=tokenizer_cfg,
            generation_config=gen_cfg,
            preprocessor_config=preproc_cfg,
            training_meta=train_meta,
            model_card=model_card,
            aux_files=aux_files,
            errors=errors, warnings=warnings,
            elapsed_seconds=round(elapsed, 2),
        )

    def extract_tokenizer_config(self) -> Dict[str, Any]:
        return {}

    def extract_generation_config(self) -> Dict[str, Any]:
        return {}

    def extract_preprocessor_config(self) -> Dict[str, Any]:
        return {}

    def extract_training_meta(self) -> Dict[str, Any]:
        return {}

    def extract_model_card(self) -> Dict[str, Any]:
        return {}

    def extract_aux_files(self) -> Dict[str, str]:
        return {}


__all__ = ["BaseExtractor"]
