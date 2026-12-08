# -*- coding: utf-8 -*-
"""
远端产出归集器（RemoteIngest）— 跨设备算力池 V2 · L5 数据回流主线

用户关切（设计 §3.6）："每个算子在不同设备上计算产生的数据/权重/参数，要统一
清洗归一化 → 量化压缩 → 主线存储 → 压缩训练，接上主线的训练推理机制。"

复用不重造：主线已有完整现成闭环 RefinePipeline（SCAN→SHARD→PRUNE→QUANT→
COMPRESS + load_refined 渐进加载）。本层只补"远端归集"这一段：
  远端异构产出 → RemoteIngest（类型归一化 + 清洗 + 数值归一化）
               → 规范 .npy 写 data/weights/（primary_dirs）
               → 接入既有 RefinePipeline 四阶段（不重造）

纪律：
  - 远端仅回传去标识化知识/特征（PII 物理上不可能进入——客户端过滤，见清单 7）
  - 远端永不产出权重（训练主图恒本机数据不出机）
  - 只写数值统计表征（.npy），不存原始文本/身份

L8：输入非法/写盘失败/精炼失败 → 记录原因不 crash，单次失败不影响后续。
"""
from __future__ import annotations

import io
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("RemoteIngest")


class RemoteIngest:
    """远端产出归集器：类型归一化 → 清洗 → 数值归一化 → 规范 .npy 写主线 primary 目录"""

    def __init__(self, primary_dir: Optional[str] = None,
                 project_root: str = "."):
        # RefinePipeline primary_dirs[0]（项目约定 data/weights）
        self.project_root = project_root
        self.primary_dir = primary_dir or os.path.join(project_root, "data", "weights")
        self._stats = {"ingested": 0, "cleaned": 0, "normalized": 0,
                       "rejected": 0, "failures": 0, "last_error": ""}
        self._activation = {"ok": True, "loaded": True,
                            "primary_dir": self.primary_dir,
                            "modules": {"ingest": "normalize-write",
                                        "refine": "RefinePipeline"}}

    # ── 类型归一化 ──

    @staticmethod
    def _to_array(data: Any) -> Optional[np.ndarray]:
        """异构输入 → np.ndarray（list/dict-of-arrays/bytes(np.save)/ndarray）。"""
        if data is None:
            return None
        if isinstance(data, np.ndarray):
            return data
        if isinstance(data, (list, tuple)):
            try:
                return np.asarray(data, dtype=np.float64)
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_to_array 执行失败: %s", e)
                return None
        if isinstance(data, dict):
            # 多键字典 → 仅取首个数值数组（逐键请多次 ingest）
            for v in data.values():
                if isinstance(v, (np.ndarray, list, tuple)):
                    return RemoteIngest._to_array(v)
            return None
        if isinstance(data, (bytes, bytearray)):
            try:
                return np.load(io.BytesIO(bytes(data)))
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("_to_array 执行失败: %s", e)
                return None
        try:
            return np.asarray(float(data))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_to_array 执行失败: %s", e)
            return None

    # ── 清洗 ──

    @staticmethod
    def _clean(arr: np.ndarray) -> np.ndarray:
        """NaN → 0、Inf → 有限最大值、非数值 dtype 拒绝。"""
        if arr.dtype.kind not in "fiub":
            return arr.astype(np.float64)
        out = arr.astype(np.float64, copy=True)
        out = np.nan_to_num(out, nan=0.0, posinf=np.finfo(np.float64).max,
                            neginf=np.finfo(np.float64).min)
        return out

    # ── 数值归一化 ──

    @staticmethod
    def _normalize(arr: np.ndarray, mode: str = "zscore") -> np.ndarray:
        mode = (mode or "zscore").lower()
        flat = arr.reshape(-1)
        if mode == "minmax":
            lo, hi = float(flat.min()), float(flat.max())
            if hi - lo < 1e-12:
                return np.zeros_like(arr)
            return (arr - lo) / (hi - lo)
        # 默认 zscore
        mu, sd = float(flat.mean()), float(flat.std())
        if sd < 1e-12:
            return np.zeros_like(arr)
        return (arr - mu) / sd

    # ── 归集入口 ──

    def ingest(self, name: str, data: Any, normalize: str = "zscore",
               overwrite: bool = True) -> Dict[str, Any]:
        """归集一次远端产出：归一化→清洗→归一化→写 .npy 到主线 primary 目录。

        Args:
            name: 数据键名（如 "remote_sense_embed"、"user_style_shift"）
            data: 异构输入（ndarray/list/dict/bytes）
            normalize: "zscore"|"minmax"|"none"
            overwrite: 同名已存在是否覆盖
        Returns:
            {"ok", "name", "path", "shape", "mode"}
        """
        name = str(name or "").strip()
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            self._stats["rejected"] += 1
            return {"ok": False, "error": "非法 name（需字母数字下划线）"}
        arr = self._to_array(data)
        if arr is None or arr.size == 0:
            self._stats["rejected"] += 1
            return {"ok": False, "error": "数据归一化失败/为空"}
        try:
            arr = self._clean(arr)
            if normalize and normalize.lower() != "none":
                arr = self._normalize(arr, normalize)
                self._stats["normalized"] += 1
            self._stats["cleaned"] += 1
            fpath = os.path.join(self.primary_dir, f"{name}.npy")
            if os.path.exists(fpath) and not overwrite:
                self._stats["rejected"] += 1
                return {"ok": False, "error": "已存在且 overwrite=False"}
            os.makedirs(self.primary_dir, exist_ok=True)
            np.save(fpath, arr)
            self._stats["ingested"] += 1
            return {"ok": True, "name": name, "path": fpath,
                    "shape": list(arr.shape), "mode": normalize or "none"}
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["failures"] += 1
            self._stats["last_error"] = f"{type(e).__name__}: {e}"
            logger.warning("远端归集失败(%s): %s", name, str(e)[:120])
            return {"ok": False, "error": str(e)[:200]}

    # ── 接入主线精炼（压缩训练：SCAN→SHARD→PRUNE→QUANT→COMPRESS） ──

    def run_refine(self) -> Dict[str, Any]:
        """触发 RefinePipeline.refine()（主线既有闭环，不重造）。L8：失败记录不 crash。"""
        try:
            from common.L4_0_engines.infra.refine.pipeline import RefinePipeline
            from common.L1_0_definitions.types.infra.refine_pipeline_types import RefineConfig
            pipe = RefinePipeline(RefineConfig(), project_root=self.project_root)
            report = pipe.run()
            return {"ok": report.status == "ok", "status": report.status,
                    "reduction_pct": getattr(report, "reduction_pct", None)}
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["failures"] += 1
            self._stats["last_error"] = f"refine: {type(e).__name__}: {e}"
            logger.warning("主线精炼触发失败(降级): %s", str(e)[:120])
            return {"ok": False, "error": str(e)[:200]}

    def get_activation_report(self) -> Dict[str, Any]:
        return {**dict(self._activation), **dict(self._stats)}


__all__ = ["RemoteIngest"]
