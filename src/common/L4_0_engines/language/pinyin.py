# -*- coding: utf-8 -*-
"""拼音编码 — 全拼/缩写解析 + 声调预测 + 场景条件化消歧

[P439 O3/O4 落地] 音意双通输入法设计讨论映射：
- D3 缩写快输+拼音补全 → abbreviate_to_full(abbr, scene) / abbr_to_candidates()
- D4 声调预测+多音字消歧 → annotate_tone() / resolve_polyphone()
场景词典走配置路由（configs/model/pinyin_scene.yaml，配置名 model_pinyin_scene），
同缩写不同场景命中不同语义（如 bhys: 聊天=不好意思 / 办公=备份预算）。
"""

import re
from typing import Any, Dict, List, Optional, Tuple
import logging
_logger = logging.getLogger(__name__)

_PINYIN_CACHE: Dict[str, List[str]] = {
    '我': ['wo3'], '你': ['ni3'], '好': ['hao3'], '是': ['shi4'],
    '的': ['de5'], '天': ['tian1'], '道': ['dao4'], '系': ['xi4'],
    '统': ['tong3'], '安': ['an1'], '全': ['quan2'], '发': ['fa1'],
    '送': ['song4'], '加': ['jia1'], '密': ['mi4'], '语': ['yu3'],
    '言': ['yan2'], '模': ['mo2'], '型': ['xing2'], '输': ['shu1'],
    '入': ['ru4'], '出': ['chu1'], '学': ['xue2'], '习': ['xi2'],
    '视': ['shi4'], '觉': ['jue2'], '听': ['ting1'], '声': ['sheng1'],
    '音': ['yin1'], '世': ['shi4'], '界': ['jie4'], '认': ['ren4'],
    '知': ['zhi1'], '矩': ['ju3'], '阵': ['zhen4'], '大': ['da4'],
    '中': ['zhong1'], '小': ['xiao3'], '上': ['shang4'], '下': ['xia4'],
}

_TONE_MAP = {'1': 'ˉ', '2': 'ˊ', '3': 'ˇ', '4': 'ˋ', '5': '˙'}

# 场景词典缓存（配置名：model_pinyin_scene）
_scene_cache: Optional[Dict[str, Any]] = None


def char_to_pinyin(char: str) -> List[str]:
    try:
        from common.L4_0_engines.vision.core_modules.chinese_multimodal_encoder import (
            ChineseMultimodalEncoder)
        encoder = ChineseMultimodalEncoder()
        cache = getattr(encoder, '_char_to_pinyin', lambda: {})()
        if cache:
            return cache.get(char, [])
    except Exception as e:
        _logger.warning("char_to_pinyin 执行失败: %s", e)
    return _PINYIN_CACHE.get(char, [])


def pinyin_to_chars(pinyin: str) -> List[str]:
    result = []
    for char, py_list in _PINYIN_CACHE.items():
        if pinyin in py_list:
            result.append(char)
    return result


def split_pinyin(pinyin: str) -> Tuple[str, str, str]:
    match = re.match(r'([a-z]+)(\d)?', pinyin.lower())
    if match:
        return match.group(1), match.group(2) or '5', match.group(0)
    return pinyin, '5', pinyin


def predict_tone(text: str) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for char in text:
        py_list = char_to_pinyin(char)
        if py_list:
            result[char] = 0.9
        else:
            result[char] = 0.5
    return result


# ============================================================
# [P439 O3/O4] 场景条件化缩写解析与声调标注
# ============================================================

def load_scene_dict() -> Dict[str, Any]:
    """从配置路由加载场景缩写词典（配置名 model_pinyin_scene）"""
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        cfg = load_yaml_config("model_pinyin_scene", required=False)
        if not cfg:
            return {}
        return cfg.get("pinyin_scene") or {}
    except Exception as e:
        _logger.warning("load_scene_dict 执行失败: %s", e)
        return {}


def get_scene_dict() -> Dict[str, Any]:
    """获取场景词典（带缓存；配置缺失时返回空字典，不抛错）"""
    global _scene_cache
    if _scene_cache is None:
        _scene_cache = load_scene_dict()
    return _scene_cache


def abbreviate_to_full(abbr: str, dictionary: Dict[str, List[str]] = None,
                       scene: Optional[str] = None
                       ) -> List[Tuple[str, float]]:
    """缩写→完整词/句解析（[P439 O3] 场景条件化）

    优先级：指定场景词典命中 > 通用词典 > 全场景兜底（scene=None 时）
    """
    abbr_lower = abbr.lower().strip()
    if not abbr_lower.isascii() or not abbr_lower.isalpha():
        return []
    scenes = get_scene_dict().get("scenes") or {}
    if scene and scene in scenes:
        for entry in scenes[scene]:
            if entry.get("abbr") == abbr_lower:
                return [(entry["text"], entry.get("score", 0.7))]
    candidates = dictionary or {}
    if abbr_lower in candidates:
        return [(w, 0.7) for w in candidates[abbr_lower]]
    if scene is None:
        hits = []
        for entries in scenes.values():
            for entry in entries:
                if entry.get("abbr") == abbr_lower:
                    hits.append((entry["text"], entry.get("score", 0.7)))
        return hits
    return []


def abbr_to_candidates(abbr: str, scene: Optional[str] = None
                       ) -> List[Dict[str, Any]]:
    """缩写→结构化候选（[P439 O3] 缩写-拼音-汉字三层映射）

    每条含：abbr/pinyin/tone/text/scene/score，供上层展示拼音补全+声调标注
    """
    abbr_lower = abbr.lower().strip()
    if not abbr_lower.isascii() or not abbr_lower.isalpha():
        return []
    scenes = get_scene_dict().get("scenes") or {}
    if scene and scene in scenes:
        return [dict(e, scene=scene) for e in scenes[scene]
                if e.get("abbr") == abbr_lower]
    hits = []
    for sname, entries in scenes.items():
        for entry in entries:
            if entry.get("abbr") == abbr_lower:
                hits.append(dict(entry, scene=sname))
    return hits


def resolve_polyphone(char: str, scene: Optional[str] = None
                      ) -> List[Dict[str, str]]:
    """多音字按场景消歧（[P439 O4] 声调信令：同形不同音→不同语义）"""
    poly = get_scene_dict().get("polyphone") or []
    for item in poly:
        if item.get("char") == char:
            readings = item.get("readings") or []
            if scene:
                return [r for r in readings if r.get("scene") == scene]
            return readings
    return []


def annotate_tone(text: str, scene: Optional[str] = None
                  ) -> List[Dict[str, str]]:
    """汉字序列→带调拼音标注（[P439 O4] 声调预测/补全）

    词级场景命中优先（返回配置 tone），否则逐字回退字典标注；
    返回 [{'char':字, 'tone':带调拼音, 'source':'scene|dict'}]
    """
    if not text:
        return []
    scenes = get_scene_dict().get("scenes") or {}
    if scene and scene in scenes:
        for entry in scenes[scene]:
            if entry.get("text") == text:
                return [{'char': text, 'tone': entry.get('tone', ''),
                         'source': 'scene'}]
    result = []
    for char in text:
        # [P439 O4 增强] 字级场景定音：多音字按场景优先（整词命中逻辑保持在上方）
        readings = resolve_polyphone(char, scene=scene) if scene else []
        if readings:
            result.append({'char': char, 'tone': readings[0].get('tone', ''),
                           'source': 'scene'})
            continue
        py_list = char_to_pinyin(char)
        if py_list:
            base, tone_num, _ = split_pinyin(py_list[0])
            mark = _TONE_MAP.get(tone_num, '')
            result.append({'char': char, 'tone': base + mark,
                           'source': 'dict'})
        else:
            result.append({'char': char, 'tone': '', 'source': 'dict'})
    return result


class PinyinSceneEncoder:
    """[P439 O3/O4 脑区协调] 场景拼音语义编码器（认知矩阵消费端）

    注册进 cognitive_matrix_assembly.yaml（language_coding_system / BR6 语言区，
    role=encoder, modality=language）后，CognitiveMatrixCore.encode('pinyin', text)
    即可消费"场景消歧 + 多音字定音 + 带调标注"的语义特征。

    语义特征：
      - 对文本逐字做带调标注（场景消歧优先：多音字按场景定音）
      - 每字标注确定性哈希到 embed_dim 维向量并求和归一化
      - 确定性（同输入同输出）、免训练、可复现
    """

    def __init__(self, embed_dim: int = 128):
        self.embed_dim = max(1, int(embed_dim))

    def encode(self, text: str, scene: str = "chat") -> "numpy.ndarray":
        return self.forward(text, scene=scene)

    def forward(self, text: str, scene: str = "chat") -> "numpy.ndarray":
        import hashlib
        import numpy as np
        if not text:
            return np.zeros(self.embed_dim, dtype=np.float32)
        tones = annotate_tone(text, scene=scene)
        feat = np.zeros(self.embed_dim, dtype=np.float32)
        for item in tones:
            key = item.get("tone") or item.get("char") or ""
            if not key:
                continue
            digest = hashlib.sha256(key.encode("utf-8")).digest()
            # sha256 摘要 32 字节 → tile 补到 embed_dim（确定性伪随机向量）
            vec = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0 - 0.5
            feat += np.tile(vec, 4)[: self.embed_dim]
        norm = float(np.linalg.norm(feat))
        if norm > 1e-8:
            feat /= norm
        return feat.astype(np.float32)
