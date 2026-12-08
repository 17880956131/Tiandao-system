# -*- coding: utf-8 -*-
"""旧机制验证产物（语言区）char 词嵌入提取器。

背景：机制验证期产出过语言区权重文件（如 data/checkpoints/P152_lm_head/model_with_lm_head.pt），
结构：embedding_state_dict.weight + lm_head_state_dict + idx_to_char/char_to_idx（带字符标注）。
P96 起词表收敛 char 2048 恒定（动态扩容致 checkpoint 词表漂移 → 停用），这些旧产物
整文件无法对齐当前架构；但其「已训练字符嵌入」是带字符标注的知识，可提取为蒸馏原料
（{char: vector}），供固定词表内行对齐注入——不盲裁、不浪费。

本模块纯 numpy/torch.load（只读），不做注入（注入由调用方按当前词表 idx→char 权威映射决定行）。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np


def _load_torch(path: str) -> Dict[str, Any]:
    """载 checkpoint（weights_only=True 安全模式；失败 L8 空 dict）。"""
    try:
        import torch
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001
        # 旧文件可能含 numpy 全局 → weights_only 失败，回退普通加载
        try:
            import torch
            return torch.load(path, map_location="cpu")
        except Exception:  # noqa: BLE001
            return {}


def extract_char_embeddings(ckpt_path: str) -> Dict[str, Any]:
    """从机制验证产物提取 {char: 已训练嵌入向量}。

    支持结构（P152 系列）：
      - embedding_state_dict.weight：词嵌入 [vocab, dim]
      - idx_to_char / char_to_idx：字符标注（行号↔字符）
    提取规则：按 idx_to_char 把行号映射为字符，跳过 0..3 保留位（BOS/UNK/EOS/PAD）。

    Returns:
        {"chars": [str...], "vectors": np.ndarray [n, dim],
         "dim": int, "n": int, "source": str, "ok": bool, "reason": str}
    """
    if not os.path.exists(ckpt_path):
        return {"ok": False, "reason": "文件不存在: %s" % ckpt_path,
                "chars": [], "vectors": np.zeros((0, 0))}
    ck = _load_torch(ckpt_path)
    if not isinstance(ck, dict):
        return {"ok": False, "reason": "非 dict checkpoint", "chars": [],
                "vectors": np.zeros((0, 0))}

    emb = ck.get("embedding_state_dict") or {}
    if isinstance(emb, dict):
        w = emb.get("weight")
    else:
        w = emb
    if w is None or not hasattr(w, "shape"):
        return {"ok": False, "reason": "无 embedding_state_dict.weight",
                "chars": [], "vectors": np.zeros((0, 0))}

    arr = np.asarray(w.detach().cpu().numpy() if hasattr(w, "detach") else w)
    idx2char = ck.get("idx_to_char") or {}

    chars: list = []
    rows = []
    for idx, ch in idx2char.items():
        i = int(idx)
        if 0 <= i < arr.shape[0] and isinstance(ch, str) and len(ch) == 1:
            # 跳过 0..3 保留位（BOS/UNK/EOS/PAD）——只取真实字符
            if i < 4:
                continue
            chars.append(ch)
            rows.append(i)
    # 去重保序（同一字符只保留首次）
    seen: Dict[str, int] = {}
    keep_rows = []
    keep_chars = []
    for ch, r in zip(chars, rows):
        if ch not in seen:
            seen[ch] = r
            keep_chars.append(ch)
            keep_rows.append(r)
    if not keep_rows:
        return {"ok": False, "reason": "idx_to_char 无有效字符行",
                "chars": [], "vectors": np.zeros((0, 0))}

    vecs = arr[keep_rows].astype(np.float32)
    return {
        "ok": True,
        "chars": keep_chars,
        "vectors": vecs,
        "dim": int(vecs.shape[1]) if vecs.ndim == 2 else int(arr.shape[1]),
        "n": len(keep_chars),
        "source": ckpt_path,
        "reason": "已提取 %d 个字符向量（dim=%d）" % (len(keep_chars), vecs.shape[1]),
    }


def char_to_vector_map(result: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """把提取结果转 {char: vector}（蒸馏原料映射，供按词表对齐注入）。"""
    chars = result.get("chars") or []
    vecs = result.get("vectors")
    if not chars or vecs is None or vecs.ndim != 2:
        return {}
    return {ch: vecs[i] for i, ch in enumerate(chars)}
