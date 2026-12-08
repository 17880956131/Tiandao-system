# -*- coding: utf-8 -*-
"""CheckpointQuantCodecMixin — checkpoint wnpz 压缩/量化编解码

从 CheckpointMixin 拆分（P592 / P168 Mixin 拆分，单文件 <=500 行），负责：
- _QUANT_KEYS：需 int8 量化的权重命名空间（model/bridge/ext/trainable_components）
- _quant_recursive / _dequant_recursive：递归量化/反量化 float32/16 张量为 (int8, scale)
- _save_checkpoint_wnpz / _load_checkpoint_wnpz：pickle+zlib 压缩落盘/读取
- _checkpoint_load_path：.wnpz 优先、缺省回落 .pt 的兼容加载路径

被 CheckpointMixin.save_checkpoint / load_checkpoint 通过 self.* 调用，
主类经多继承（MRO）组合本 Mixin 即获得该能力。
"""
from __future__ import annotations

import logging
import os
from typing import Dict

import torch

logger = logging.getLogger(__name__)


class CheckpointQuantCodecMixin:
    """checkpoint wnpz 量化编解码 Mixin"""

    _QUANT_KEYS = {"model", "bridge", "ext", "trainable_components"}

    @staticmethod
    def _quant_recursive(obj):
        """递归量化 float32/16 张量为 (int8, scale)，非量化张量转 numpy，其他结构保留"""
        import numpy as np
        if isinstance(obj, torch.Tensor):
            if obj.dtype in (torch.float32, torch.float16) and obj.numel() > 0:
                arr = obj.detach().cpu().numpy()
                amax = float(np.abs(arr).max()) or 1.0
                q = np.clip(np.round(arr / amax * 127), -127, 127).astype(np.int8)
                return ("__q__", q, np.float32(amax), tuple(obj.shape), str(obj.dtype))
            return obj.detach().cpu().numpy()
        if isinstance(obj, dict):
            return {k: CheckpointQuantCodecMixin._quant_recursive(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(CheckpointQuantCodecMixin._quant_recursive(v) for v in obj)
        return obj

    @staticmethod
    def _dequant_recursive(obj):
        """反量化恢复 float32 张量"""
        import numpy as np
        if isinstance(obj, tuple) and len(obj) == 5 and obj[0] == "__q__":
            _, q, scale, shape, dtype = obj
            arr = q.astype(np.float32) * (float(scale) / 127.0)
            return torch.tensor(arr.reshape(shape))
        if isinstance(obj, dict):
            return {k: CheckpointQuantCodecMixin._dequant_recursive(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(CheckpointQuantCodecMixin._dequant_recursive(v) for v in obj)
        return obj

    def _save_checkpoint_wnpz(self, checkpoint: Dict, path: str) -> str:
        """[P498 A3] wnpz 压缩/量化存储：model/bridge/ext/可训练组件权重量化 int8，
        optimizer/scheduler/H/meta 保留 float32（不量化训练动量保训练连续性）。
        pickle+zlib（避免 npz 键名校验）。"""
        import pickle
        import zlib
        quant = {}
        for k, v in checkpoint.items():
            if k in self._QUANT_KEYS and isinstance(v, dict):
                quant[k] = self._quant_recursive(v)
            else:
                quant[k] = v
        blob = zlib.compress(pickle.dumps(quant))
        path = (path[:-3] + ".wnpz") if path.endswith(".pt") else path + ".wnpz"
        with open(path, "wb") as f:
            f.write(blob)
        return path

    def _load_checkpoint_wnpz(self, path: str) -> Dict:
        """[P498 A3] wnpz 读取：反量化 model 权重回 float32 + 恢复 optimizer/H/meta"""
        import pickle
        import zlib
        with open(path, "rb") as f:
            data = pickle.loads(zlib.decompress(f.read()))
        cp = {}
        for k, v in data.items():
            if k in self._QUANT_KEYS:
                cp[k] = self._dequant_recursive(v)
            else:
                cp[k] = v
        return cp

    def _checkpoint_load_path(self, path: str) -> str:
        """[P498 A3] 兼容加载路径：.wnpz 压缩存储优先，缺省回落 .pt"""
        if os.path.exists(path):
            return path
        alt = (path[:-3] + ".wnpz") if path.endswith(".pt") else path + ".wnpz"
        return alt if os.path.exists(alt) else path
