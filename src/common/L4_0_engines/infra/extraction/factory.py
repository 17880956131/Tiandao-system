from __future__ import annotations
from common.L3_0_base import BaseModule
import threading
from typing import Dict, List, Optional

from common.L1_0_definitions.types.extraction_types import ModelFramework, ModelIdentity
from common.L3_0_base.base.feature.extraction_base import BaseExtractor
from common.L4_0_engines.infra.extraction.hf import HFExtractor
from common.L2_0_tools.training.extraction.model_formats.extractors import (
    PyTorchExtractor, LLaMAExtractor, TFExtractor, GGUFExtractor,
)


class ExtractorFactory(BaseModule):
    def __init__(self):
        self._extractors: Dict[ModelFramework, type] = {
            ModelFramework.HUGGINGFACE: HFExtractor,
            ModelFramework.PYTORCH: PyTorchExtractor,
            ModelFramework.TENSORFLOW: TFExtractor,
            ModelFramework.LLAMA: LLaMAExtractor,
            ModelFramework.GGUF: GGUFExtractor,
        }
        self._lock = threading.RLock()

    def register(self, framework: ModelFramework, extractor_cls: type) -> None:
        with self._lock:
            self._extractors[framework] = extractor_cls

    def create(self, identity: ModelIdentity,
                model_path: str) -> Optional[BaseExtractor]:
        cls = self._extractors.get(identity.framework)
        if cls is None:
            return None
        return cls(model_path, identity)

    def create_or_fallback(self, identity: ModelIdentity,
                            model_path: str) -> BaseExtractor:
        extractor = self.create(identity, model_path)
        if extractor is not None:
            return extractor

        return PyTorchExtractor(model_path, identity)

    def supported_frameworks(self) -> List[str]:
        with self._lock:
            return [fw.value for fw in self._extractors.keys()]


__all__ = ["ExtractorFactory"]
