# -*- coding: utf-8 -*-
"""[P422] GGUF mmap 页级按需读取器（阶段 A 核心落地）

设计（docs/validation/P422_动态按需存储专项_SSD与机械硬盘权重流式加载设计.md）：
  - gguf 库 GGUFReader 底层即 numpy memmap：文件不整体读入内存，
    OS 按 4KB 页从 SSD/HDD 懒加载，冷页 LRU 换出（拿硬盘容量换内存）
  - 反量化只针对当前请求张量（按需），不做整体 float32 驻留——
    现有链路（extract_gguf/gguf_to_state_dict）全量反量化 float32 放大 5.4x
    （Qwen 379MB → ~2GB），本读取器可避免该膨胀
  - 键名对齐：gguf 名（blk.N.attn_q.weight）→ 语言层命名
    （layers.core_encoder.N.fha._inner.W_Q.weight），复用 build_universal_mapping；
    与 P421 LoopWeightInjector 对接：mapped 推理每轮循环只 touch 对应层页

设计约束（P371/P373/P363/P145）：
  - 纯只读工具（不训练不注入常驻），标准配置无关的轻量组件
  - 用完即散：每次返回的 float32 torch 张量由调用方释放，不缓存
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

# GGUF 量化反量化（与 extractors.py 同源）
try:
    from gguf import dequantize as _gguf_dequantize
    from gguf import GGMLQuantizationType as _QType
    from gguf import GGUFReader
    _GGUF_OK = True
except Exception:  # noqa: BLE001 — 库缺失降级
    _GGUF_OK = False
    _gguf_dequantize = None
    _QType = None
    GGUFReader = None


def _dequant(t) -> np.ndarray:
    """单张量反量化：量化→float32 numpy（不触碰其他张量页）

    显式 copy 保证返回可写数组：F32 张量直接返回 memmap view（只读），
    torch.from_numpy 对不可写数组会警告并行为未定义。
    """
    qtype = t.tensor_type
    if (_gguf_dequantize is not None and _QType is not None
            and qtype != _QType.F32):
        arr = _gguf_dequantize(t.data, qtype)
    else:
        arr = t.data
    return np.array(arr, dtype=np.float32, copy=True)


class MmapGGUFReader:
    """GGUF mmap 页级按需读取器（P422 阶段 A）

    用法：
        reader = MmapGGUFReader(path)
        layer_w = reader.layer_weights(3)   # 只反量化第 3 层（W_Q/W_K/.../norm）
        emb = reader.tensor("layers.embedding.weight")  # 顶层按需
        reader.close()   # 释放 memmap 句柄
    """

    def __init__(
        self,
        path: str,
        arch_identify: bool = False,
        layer_cache_size: int = 0,
        cache_top: bool = False,
        prefetch_depth: int = 0,
    ):
        """[P422] GGUF mmap 页级按需读取器

        arch_identify=False（默认）：走本地键名推断（覆盖 Qwen blk.N.* 全键集），
        零数据页 touch、亚秒打开——真实"页级懒加载"。
        arch_identify=True：走 arch_fingerprint 全量探测（10s+、touch 数据页），
        仅跨架构/未知键名时按需开启。

        layer_cache_size：层权重 LRU 缓存容量（P422 阶段 B）。0=不缓存（每次实时
        反量化，内存=当前层）；N>0=缓存最近 N 层反量化结果（多轮推理复用省重复
        反量化，代价=内存增量 N×单层 float32）。容量按"服务场景复用频率"配置，
        全量 24 层 ≈ 1.37GB，高频层常驻、深层按需。
        cache_top：顶层张量（embedding/lm_head/output_norm）是否常驻缓存。
        默认关（0.5B embedding float32 ≈ 544MB，按需更省内存）；高频服务场景开启。
        prefetch_depth：页级预取深度（P422 阶段B 剩余项）。>0 时访问第 N 层
        的同时提前反量化 N+1..N+prefetch_depth 层并入 LRU 缓存（隐藏下一层
        反量化延迟；容量小时预取让"访问时权重已就绪"，命中率↑）。默认 0=关。
        """
        if not _GGUF_OK:
            raise RuntimeError("gguf 库不可用，无法 mmap 读取")
        self.path = str(path)
        self.arch_identify = bool(arch_identify)
        self.layer_cache_size = int(layer_cache_size)
        self.cache_top = bool(cache_top)
        self.prefetch_depth = int(prefetch_depth)
        self._reader = GGUFReader(self.path)
        # gguf 名 → ReaderTensor（memmap 数据）
        self._tensors: Dict[str, object] = {t.name: t for t in self._reader.tensors}
        # gguf 名 → 语言层命名映射（默认本地推断；arch_identify=True 时全量探测）
        self._name_map: Dict[str, str] = self._build_name_map()
        # 顶层张量名（embedding/lm_head/output_norm）
        self._top_keys: List[str] = [
            "layers.embedding.weight", "layers.lm_head.weight",
            "layers.output_norm.weight",
        ]
        self._dequantized: int = 0  # 已反量化张量计数（内存驻留轨迹）
        # [P422 阶段B] 层权重 LRU 缓存 + 顶层常驻缓存
        self._layer_cache: "OrderedDict[int, Dict[str, torch.Tensor]]" = OrderedDict()
        self._top_cache: Dict[str, torch.Tensor] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        # [P422 阶段B 剩余] 冷热页统计：每层访问计数（热层建议输入）
        self._layer_access_counts: Dict[int, int] = {}
        self._prefetch_count: int = 0  # 已预取层数（预取生效轨迹）

    # ---- 映射 ----
    def _build_name_map(self) -> Dict[str, str]:
        if self.arch_identify:
            try:
                from common.L2_0_tools.seeds.arch_fingerprint import identify_architecture
                fp = identify_architecture(gguf_path=self.path)
                if fp and not fp.get("user_confirmation_required"):
                    from common.L2_0_tools.seeds.pretrained_inject_gguf import (
                        build_universal_mapping,
                    )
                    mapping = build_universal_mapping(fp)
                    if mapping:
                        return mapping
            except Exception as _e:  # noqa: BLE001 — L8 回退本地推断
                logger.debug("universal mapping 失败(%s)，本地回退", _e)
        return self._local_name_map()

    def _local_name_map(self) -> Dict[str, str]:
        """本地回退：从 gguf 张量名直接推断（blk.N.* → 语言层命名）"""
        mapping: Dict[str, str] = {
            "token_embd.weight": "layers.embedding.weight",
            "output.weight": "layers.lm_head.weight",
            "output_norm.weight": "layers.output_norm.weight",
        }
        for name in self._tensors:
            if name.startswith("blk.") and "." in name:
                parts = name.split(".")
                try:
                    i = int(parts[1])
                except (ValueError, IndexError):
                    continue
                suffix = parts[2] if len(parts) > 2 else ""
                tgt = {
                    "attn_norm": f"layers.core_encoder.{i}.norm1",
                    "ffn_norm": f"layers.core_encoder.{i}.norm2",
                    "attn_q": f"layers.core_encoder.{i}.fha._inner.W_Q",
                    "attn_k": f"layers.core_encoder.{i}.fha._inner.W_K",
                    "attn_v": f"layers.core_encoder.{i}.fha._inner.W_V",
                    "attn_output": f"layers.core_encoder.{i}.fha._inner.out_proj",
                    "attn_q_norm": f"layers.core_encoder.{i}.fha._inner.q_norm",
                    "attn_k_norm": f"layers.core_encoder.{i}.fha._inner.k_norm",
                    "ffn_gate": f"layers.core_encoder.{i}.gate_proj",
                    # 学生真实层参数名是 up_proj/down_proj（阶段C 2026-09-30 修正：
                    # 原映射 ff1/ff2 与学生键不一致，导致 ffn 层两条注入路径都静默跳过）
                    "ffn_up": f"layers.core_encoder.{i}.up_proj",
                    "ffn_down": f"layers.core_encoder.{i}.down_proj",
                }.get(suffix)
                if tgt:
                    mapping[name] = f"{tgt}.weight" if len(parts) == 3 else f"{tgt}.{parts[3]}"
        return mapping

    # ---- 按需读取 ----
    def tensor(self, tiandao_name: str) -> Optional[torch.Tensor]:
        """按 tiandao 名反量化单个张量（float32 torch，用完由调用方释放）"""
        gguf_name = next((k for k, v in self._name_map.items() if v == tiandao_name), None)
        if gguf_name is None or gguf_name not in self._tensors:
            return None
        arr = _dequant(self._tensors[gguf_name])
        self._dequantized += 1
        return torch.from_numpy(arr)

    def layer_weights(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """按需反量化第 layer_idx 层全部权重（键=参数后缀，如 W_Q.weight）

        只 touch 该层对应的 gguf 张量页；其余层不调入。
        [P422 阶段B] layer_cache_size>0 时走 LRU 缓存：命中直接返回缓存引用
        （调用方只读使用，不修改），未命中反量化并入缓存，超容量弹出最旧层。
        [P422 阶段B剩余] prefetch_depth>0 时访问第 N 层顺带预取 N+1..N+prefetch
        层（提前反量化入缓存，隐藏下一层延迟）；每层访问计数更新（冷热统计）。
        """
        self._layer_access_counts[layer_idx] = self._layer_access_counts.get(layer_idx, 0) + 1
        if self.layer_cache_size > 0 and layer_idx in self._layer_cache:
            self._cache_hits += 1
            return dict(self._layer_cache[layer_idx])  # dict 副本，tensor 引用共享
        out = self._load_layer(layer_idx)
        if self.layer_cache_size > 0:
            self._layer_cache[layer_idx] = out
            self._layer_cache.move_to_end(layer_idx)
            while len(self._layer_cache) > self.layer_cache_size:
                self._layer_cache.popitem(last=False)
            self._cache_misses += 1
            # [预取] 提前反量化后续层并入缓存（容量允许范围内）
            if self.prefetch_depth > 0:
                for pf in range(1, self.prefetch_depth + 1):
                    nxt = layer_idx + pf
                    if nxt >= self.num_layers or nxt in self._layer_cache:
                        continue
                    self._layer_cache[nxt] = self._load_layer(nxt)
                    self._layer_cache.move_to_end(nxt)
                    self._prefetch_count += 1
                    while len(self._layer_cache) > self.layer_cache_size:
                        self._layer_cache.popitem(last=False)
        return out

    def _load_layer(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """反量化第 layer_idx 层全部权重（不入缓存；命中外的共用加载）"""
        prefix = f"layers.core_encoder.{layer_idx}."
        out: Dict[str, torch.Tensor] = {}
        for gguf_name, tiandao_name in self._name_map.items():
            if not tiandao_name or not tiandao_name.startswith(prefix):
                continue
            t = self._tensors.get(gguf_name)
            if t is None:
                continue
            arr = _dequant(t)
            self._dequantized += 1
            suffix = tiandao_name[len(prefix):]
            # 对齐学生层参数相对名：gguf 侧含 fha._inner. 段，学生层参数扁平无该段
            # （layers.core_encoder.N.fha._inner.W_Q.weight → W_Q.weight）
            if suffix.startswith("fha._inner."):
                suffix = suffix[len("fha._inner."):]
            out[suffix] = torch.from_numpy(arr)
        return out

    def hot_layers(self, top_n: int = 8) -> List[Dict]:
        """[P422 阶段B剩余] 冷热页统计：按访问频次返回热层建议

        热层（访问次数高）→ 建议常驻（容量大缓存）；冷层 → 按需加载。
        顺序访问场景每层等频（无冷热差异）；差异化冷热出现在"重复访问
        特定层"（如循环聚焦层）场景。
        """
        ranked = sorted(self._layer_access_counts.items(),
                        key=lambda kv: kv[1], reverse=True)
        total = sum(self._layer_access_counts.values()) or 1
        return [
            {"layer": lidx, "accesses": cnt, "share": round(cnt / total, 3)}
            for lidx, cnt in ranked[:top_n]
        ]

    def top_tensors(self) -> Dict[str, torch.Tensor]:
        """顶层张量（embedding/lm_head/output_norm）

        cache_top=True（阶段B）时首次反量化后常驻缓存，后续直接复用；
        默认关——按需反量化，用完由调用方释放。
        """
        if self.cache_top and self._top_cache:
            return dict(self._top_cache)
        out: Dict[str, torch.Tensor] = {}
        for key in self._top_keys:
            t = self.tensor(key)
            if t is not None:
                out[key] = t
        if self.cache_top:
            self._top_cache = out
        return out

    # ---- 元信息 ----
    @property
    def tensor_names(self) -> List[str]:
        return list(self._tensors.keys())

    @property
    def num_tensors(self) -> int:
        return len(self._tensors)

    @property
    def num_layers(self) -> int:
        n = 0
        for k in self._tensors:
            if k.startswith("blk.") and k.endswith(".attn_norm.weight"):
                try:
                    n = max(n, int(k.split(".")[1]) + 1)
                except (ValueError, IndexError) as e:
                    logger.warning("num_layers 操作失败: %s", e)
        return n

    def get_info(self) -> Dict:
        return {
            "path": self.path,
            "num_tensors": self.num_tensors,
            "num_layers": self.num_layers,
            "dequantized_on_demand": self._dequantized,
            "layer_cache_size": self.layer_cache_size,
            "layer_cache_hits": self._cache_hits,
            "layer_cache_misses": self._cache_misses,
            "prefetch_depth": self.prefetch_depth,
            "prefetch_count": self._prefetch_count,
            "cache_top": self.cache_top,
            "mode": "mmap_page_lazy",
        }

    def close(self) -> None:
        try:
            del self._reader
            del self._tensors
            self._layer_cache.clear()
            self._top_cache.clear()
        except Exception as e:
            logger.warning("close 操作失败: %s", e)
