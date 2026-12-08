# -*- coding: utf-8 -*-
"""检测权重管理 — 发现/缓存/下载/热切换"""

import hashlib
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import logging
from common.L1_0_definitions.brand import get_logger
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base import BaseModule
logger = logging.getLogger("Detect.Weights")


class DetectWeightManager(BaseModule):
    def __init__(self, project_root: str = "."):
        self._root = Path(project_root)
        self._weights: Dict[str, dict] = {}
        self._active_id: Optional[str] = None

    def discover(self) -> Dict[str, str]:
        weight_dirs = [
            self._root / path_canon.canonicalize("data/weights/plugins/yolo_v8"),
            self._root / path_canon.canonicalize("data/weights/current"),
            self._root / path_canon.canonicalize("data/weights"),
        ]
        found: Dict[str, str] = {}
        for wdir in weight_dirs:
            if not wdir.exists():
                continue
            for fpath in wdir.iterdir():
                if fpath.suffix in (".pt", ".onnx", ".npz", ".npy"):
                    info = self._inspect_weight(fpath)
                    if info:
                        w_id = fpath.stem
                        found[w_id] = str(fpath)
                        self._weights[w_id] = {
                            "path": str(fpath),
                            "size_mb": info["size_mb"],
                            "format": info["format"],
                            "timestamp": fpath.stat().st_mtime,
                        }
        logger.info("发现 %d 个权重文件", len(found))
        return found

    def _inspect_weight(self, fpath: Path) -> Optional[dict]:
        try:
            size_mb = fpath.stat().st_size / (1024 * 1024)
            fmt = fpath.suffix.lstrip(".")
            return {"size_mb": round(size_mb, 2), "format": fmt}
        except Exception as e:
            logger.debug("_inspect_weight 执行失败: %s", e)
            import traceback; import logging
            get_logger("detect").debug('返回None: %s', traceback.format_exc()[-120:])
            return None

    def load(self, weight_id: str) -> Any:
        entry = self._weights.get(weight_id)
        if entry is None:
            return None
        fpath = Path(entry["path"])
        if not fpath.exists():
            return None
        try:
            if fpath.suffix == ".npz":
                data = np.load(str(fpath))
                self._active_id = weight_id
                return dict(data)
            if fpath.suffix == ".npy":
                data = np.load(str(fpath))
                self._active_id = weight_id
                return data
            if fpath.suffix in (".pt", ".onnx"):
                self._active_id = weight_id
                return str(fpath)
        except Exception as e:
            logger.warning("权重加载失败 %s: %s", weight_id, str(e)[:60])
        return None

    def get_active(self) -> Optional[str]:
        return self._active_id

    def list_weights(self) -> Dict[str, dict]:
        return dict(self._weights)

    def verify(self, weight_id: str) -> bool:
        entry = self._weights.get(weight_id)
        if entry is None:
            return False
        fpath = Path(entry["path"])
        if not fpath.exists():
            return False
        if fpath.suffix == ".npz":
            try:
                np.load(str(fpath))
                return True
            except Exception as e:
                logger.warning("verify 执行失败: %s", e)
                return False
        return True

