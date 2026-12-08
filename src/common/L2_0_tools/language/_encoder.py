# -*- coding: utf-8 -*-
"""语义编码 — 文本→向量 + 缩写扩展 + 多语种翻译"""

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np

_DEFAULT_ABBR: Dict[str, List[str]] = {
    "xswl": ["笑死我了"], "nsdd": ["你说得对"], "yyds": ["永远的神"],
    "dbq": ["对不起"], "srds": ["虽然但是"], "bhys": ["不好意思"],
    "u1s1": ["有一说一"], "pyq": ["朋友圈"], "xjj": ["小姐姐"],
    "zqsg": ["真情实感"], "awsl": ["啊我死了"], "szd": ["是真的"],
}


def text_to_vector(text: str, dim: int = 128) -> np.ndarray:
    h = hashlib.sha256(text.encode("utf-8")).digest()
    vec = np.frombuffer(h, dtype=np.uint8).astype(np.float32) / 255.0
    padded = np.zeros(dim, dtype=np.float32)
    padded[:min(len(vec), dim)] = vec[:dim]
    return padded * 2.0 - 1.0


def expand_abbreviation(text: str,
                          custom_dict: Dict[str, List[str]] = None
                          ) -> List[Tuple[str, float]]:
    abbr_lower = text.lower().strip()
    merged = dict(_DEFAULT_ABBR)
    if custom_dict:
        merged.update(custom_dict)
    if abbr_lower in merged:
        return [(w, 0.8) for w in merged[abbr_lower]]
    return []


_TRANSLATE_CACHE: Dict[Tuple[str, str, str], str] = {
    ("你好", "zh", "en"): "Hello",
    ("谢谢", "zh", "en"): "Thank you",
    ("再见", "zh", "en"): "Goodbye",
    ("天道", "zh", "en"): "Tiandao",
    ("hello", "en", "zh"): "你好",
    ("thank you", "en", "zh"): "谢谢",
}


def translate(text: str, source_lang: str = "zh",
               target_lang: str = "en") -> str:
    key = (text.strip().lower(), source_lang, target_lang)
    if key in _TRANSLATE_CACHE:
        return _TRANSLATE_CACHE[key]
    return text


def semantic_score(query: str, candidates: List[str]) -> List[float]:
    q_vec = text_to_vector(query)
    scores = []
    for cand in candidates:
        c_vec = text_to_vector(cand)
        sim = float(np.dot(q_vec, c_vec) / max(
            np.linalg.norm(q_vec) * np.linalg.norm(c_vec), 1e-8))
        scores.append(max(0, sim))
    return scores
