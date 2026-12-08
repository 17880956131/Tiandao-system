# -*- coding: utf-8 -*-
"""自身产生权重对齐执行器（设计 §3.6 + §4.6 wnpz_key_map，Phase C 落地）。

把 `configs/common/weights/wnpz_key_map.yaml` 的 verdict 判定 + `refined/*.wnpz` 还原数组接成
"能加载的状态"：
  - aligned     → 数组直接可用（喂给目标组件 load_state_dict）
  - shape_adapt → 按 target_vocab 裁剪词表行（当前架构 vocab=2048，P96 char）
  - cold_start  → 结构性失配，跳过（该组件种子冷启动 L8），仅记入报告

本模块 numpy-only（不 import torch），返回 {key: np.ndarray} 由调用方决定
如何写回目标组件（组件侧 load_state_dict 由装配端负责）。

说明：target_component 为推断名（此前 cross_refs 零命中），真实装配端需逐个
核对该键对应的实际组件实例后再注入——本模块保证「数组形状已对齐当前架构」。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

from .refined import _project_root, refined_manifest, load_refined_arrays

# 当前架构权威常量（ArchitectureDims 当前运行规模，见 configs/common/weights/wnpz_key_map.yaml）
DEFAULT_TARGET_VOCAB = 2048     # P96 char 词表（当前架构 vocab_size）
VERDICTS = ("aligned", "shape_adapt", "cold_start")


import logging
_logger = logging.getLogger(__name__)
def load_wnpz_plan(project_root: str = "") -> Dict[str, Any]:
    """读取 wnpz_key_map.yaml（自身产生权重 → 判定登记）。L8 空 dict。"""
    root = project_root or _project_root()
    # P327: 优先走配置路由（配置文件已迁移到 configs/weights/）；
    # 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
    _cfg_path = os.path.join(root, "configs", "wnpz_key_map.yaml")
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("wnpz_key_map", required=False)
        if _routed:
            _cfg_path = _routed
    except Exception as e:
        _logger.warning("load_wnpz_plan 操作失败: %s", e)
    try:
        import yaml
        with open(_cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return dict(data.get("mappings") or {})
    except Exception:  # noqa: BLE001
        return {}


def adapt_array(arr: Any, verdict: str, target_vocab: int = DEFAULT_TARGET_VOCAB) -> Any:
    """按 verdict 适配数组。

    - shape_adapt：2D [vocab, dim] 且 vocab>target_vocab → 裁剪词表行
      （保留前 target_vocab 行，实现 2104/2067→2048 的对齐）。
    - aligned / cold_start：原样返回（cold_start 由调用方跳过）。
    L8：输入异常 → 原样返回（不 crash）。
    """
    if arr is None:
        return None
    try:
        if verdict == "shape_adapt" and arr.ndim == 2 and arr.shape[0] > target_vocab:
            return arr[:target_vocab]
    except Exception:  # noqa: BLE001
        return arr
    return arr


def build_aligned_state(project_root: str = "",
                        names: Optional[Iterable[str]] = None,
                        target_vocab: int = DEFAULT_TARGET_VOCAB) -> Dict[str, Any]:
    """按 wnpz_key_map 还原并适配自身产生权重，产出可加载状态。

    Returns:
        {
          "aligned": {key: 可直接喂 load_state_dict 的数组},     # aligned + shape_adapt
          "cold_start": [key...],                                # 结构性失配，需组件冷启动
          "skipped": [key...],                                   # 无登记/文件缺失/还原失败
          "total": int, "loadable": int, "cold": int,
        }
    """
    root = project_root or _project_root()
    plan = load_wnpz_plan(root)
    man = refined_manifest(root)
    want = set(names) if names else set(man.keys())

    arrays = load_refined_arrays(root, want)
    aligned: Dict[str, Any] = {}
    cold: List[str] = []
    skipped: List[str] = []

    for key in sorted(man.keys()):
        if key not in want:
            continue
        entry = plan.get(key)
        if not isinstance(entry, dict):
            skipped.append(key)      # 未登记（无 verdict）→ 不盲接
            continue
        verdict = str(entry.get("verdict", ""))
        if verdict == "cold_start":
            cold.append(key)         # 结构性失配 → 组件种子冷启动（L8）
            continue
        if verdict not in ("aligned", "shape_adapt"):
            skipped.append(key)      # 未知 verdict → 保守跳过
            continue
        arr = arrays.get(key)
        if arr is None:
            skipped.append(key)
            continue
        adapted = adapt_array(arr, verdict, target_vocab)
        if adapted is None:
            skipped.append(key)
            continue
        aligned[key] = adapted

    return {
        "aligned": aligned,
        "cold_start": cold,
        "skipped": skipped,
        "total": len(want),
        "loadable": len(aligned),
        "cold": len(cold),
        "note": ("aligned/shape_adapt 键可喂目标组件 load_state_dict；"
                 "cold_start 键该组件种子冷启动(L8)"),
    }


def verdict_summary(project_root: str = "") -> Dict[str, int]:
    """wnpz_key_map 判定统计（审计用）。"""
    plan = load_wnpz_plan(project_root)
    from collections import Counter
    cnt: Dict[str, int] = Counter()
    for v in plan.values():
        if isinstance(v, dict):
            cnt[str(v.get("verdict", "unregistered"))] += 1
    return dict(cnt)


def inject_embedding_into(decoder: Any,
                          project_root: str = "",
                          names: Iterable[str] = ("embedding", "pretrained_embedding"),
                          target_vocab: int = DEFAULT_TARGET_VOCAB) -> Dict[str, Any]:
    """把自身产生权重的词嵌入（shape_adapt 裁剪后）注入解码器 embedding.weight。

    目标：`concept_decoder.embedding.weight`（当前架构 nn.Embedding(2048,128)，见
    CognitiveMatrixCore._build_concept_decoder / vocab_config initial_capacity=2048）。
    仅当数组 shape 与 decoder.embedding.weight 完全一致才注入（严格，不半载）。
    L8：decoder 无 embedding / shape 不匹配 / 任一异常 → 跳过，不 crash，返回报告。

    Args:
        decoder: 带 .embedding (nn.Embedding) 的解码器实例（如 concept_decoder）
        project_root: 项目根
        names: 候选自身权重键（embedding 优先，pretrained_embedding 后备）
        target_vocab: shape_adapt 裁剪目标词表（当前架构 vocab）

    Returns:
        {"injected": bool, "key": str|None, "reason": str}
    """
    try:
        import torch
        emb = getattr(decoder, "embedding", None)
        if emb is None or not hasattr(emb, "weight"):
            return {"injected": False, "key": None,
                    "reason": "decoder 无 embedding"}
        target_shape = tuple(emb.weight.shape)     # (2048, 128)
        st = build_aligned_state(project_root,
                                 names=[n for n in names],
                                 target_vocab=target_vocab)
        chosen = None
        for name in names:
            if name in st["aligned"]:
                chosen = name
                break
        if chosen is None:
            return {"injected": False, "key": None,
                    "reason": "无可用自身权重键(%s)" % ",".join(map(str, names))}
        arr = st["aligned"][chosen]
        t = torch.from_numpy(arr.copy()).float()
        if tuple(t.shape) != target_shape:
            return {"injected": False, "key": chosen,
                    "reason": "shape %s != %s（跳过不半载）" % (tuple(t.shape), target_shape)}
        with torch.no_grad():
            emb.weight.copy_(t)
        return {"injected": True, "key": chosen,
                "reason": "词嵌入已注入 %s" % (target_shape,)}
    except Exception as e:  # noqa: BLE001 — L8
        return {"injected": False, "key": None, "reason": str(e)[:120]}
