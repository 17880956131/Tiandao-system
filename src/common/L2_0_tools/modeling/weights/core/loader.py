from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
import os
import glob
import logging
import numpy as np
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class WeightLoader(ToolBase):
    def __init__(self, weight_manager):
        self._manager = weight_manager
        self._current = os.path.join(weight_manager._dir, "current")

    def load_large_weights(self, name: str, use_mmap: bool = False) -> Optional[np.ndarray]:
        path = self._manager._make_path(name)
        if not os.path.exists(path):
            versions = self._manager.get_version_history(name)
            if versions:
                path = versions[-1][1]
            else:
                return None
        if use_mmap and os.path.getsize(path) > 10 * 1024 * 1024:
            try:
                return np.load(path, mmap_mode='r')
            except Exception:
                logger.exception("mmap load failed, fallback to full load")
        return np.load(path)

    def load_all_large_weights(self, patterns: List[str],
                               use_mmap: bool = False) -> Dict[str, np.ndarray]:
        result = {}
        matched = self._match_patterns(patterns)
        for name in matched:
            w = self.load_large_weights(name, use_mmap=use_mmap)
            if w is not None:
                result[name] = w
        return result

    def load_all_weights(self, patterns: List[str]) -> Dict[str, np.ndarray]:
        return self.load_all_large_weights(patterns, use_mmap=False)

    def get_weights_summary(self, weights_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        summary = {}
        total_size = 0
        for name, w in weights_dict.items():
            size = w.nbytes
            total_size += size
            summary[name] = {
                "shape": list(w.shape),
                "dtype": str(w.dtype),
                "size_bytes": size,
            }
        summary["total_weights"] = len(weights_dict)
        summary["total_size_bytes"] = total_size
        return summary

    def _match_patterns(self, patterns: List[str]) -> List[str]:
        names = set()
        for pat in patterns:
            for f in glob.glob(os.path.join(self._current, pat + ".npy")):
                base = os.path.splitext(os.path.basename(f))[0]
                names.add(base)
            for f in glob.glob(os.path.join(self._current, pat + "*")):
                base = os.path.splitext(os.path.basename(f))[0]
                if not base.startswith(".") and not base.endswith(".npy"):
                    names.add(base)
        return sorted(names)
