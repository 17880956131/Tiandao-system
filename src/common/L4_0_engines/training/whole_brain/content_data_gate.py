# -*- coding: utf-8 -*-
"""[P616] 内容级数据门：判定感知样本是否含真实信息量（非零向量/有检测框）。

设计：
- 现有 count 级门（缓冲≥32）不足——可能放进近零向量/无信息样本。
- 本模块按模态分别定义内容级判定；当前只激活视觉，听觉/语言预留配置段。
- 判定函数独立可测；返回结构化结果（qualified + dropped 原因码 + 样本 dict）。
- 配置化（config_router），默认保守：宁可漏判不误判。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List
import logging
_logger = logging.getLogger(__name__)


def _cfg() -> Dict[str, Any]:
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        return load_yaml_config("content_data_gate") or {}
    except Exception as e:
        _logger.warning("_cfg 执行失败: %s", e)
        return {}


def evaluate_vision(detections: List[Dict[str, Any]],
                    feature_norm: float = 0.0,
                    entropy: float = 0.0) -> Dict[str, Any]:
    """判定视觉样本是否含真实信息量。

    Args:
        detections: worker 检测结果列表 [{label, conf, box}]
        feature_norm: 特征摘要张量范数（CPU 可算）
        entropy: 信息熵（预留，本周期用检测框判定）

    Returns:
        {qualified: bool, reason: str, n_boxes: int, sample: dict}
    """
    v = (_cfg().get("vision") or {})
    min_boxes = int(v.get("min_boxes", 1))
    min_conf = float(v.get("min_conf", 0.5))
    norm_eps = float(v.get("norm_epsilon", 1e-6))

    n_boxes = 0
    conf_sum = 0.0
    for d in detections or []:
        c = float(d.get("conf", 0.0))
        if c >= min_conf:
            n_boxes += 1
            conf_sum += c

    # 条件1：检测框数达标（主判据）
    if n_boxes >= min_boxes:
        # 构建训练样本：检测摘要向量（CPU 小张量，不含帧）
        return {"qualified": True, "reason": "ok_boxes", "n_boxes": n_boxes,
                "conf_sum": round(conf_sum, 3),
                "sample": {"vision_detection_count": n_boxes,
                           "vision_conf_mean": round(conf_sum / max(n_boxes, 1), 3)}}

    # 条件2：特征范数超阈值（次判据，预留）
    if feature_norm > norm_eps:
        return {"qualified": True, "reason": "ok_feature_norm", "n_boxes": n_boxes,
                "conf_sum": round(conf_sum, 3),
                "sample": {"vision_feature_norm": round(feature_norm, 4)}}

    # 不合格
    reason = "no_boxes" if n_boxes == 0 else "low_conf"
    return {"qualified": False, "reason": reason, "n_boxes": n_boxes,
            "conf_sum": round(conf_sum, 3), "sample": {}}


def evaluate_audio(features: Any = None, rms: float = 0.0,
                   **kwargs: Any) -> Dict[str, Any]:
    """[P656 落地 P616 预留] 非语音声学特征内容级判定。

    判定口径：拒绝数字静音/近零帧（RMS 能量过低），接受含真实声能的帧。
    不做语音识别——只判定这段声学信号是否"有内容"。

    Args:
        features: 特征 dict {rms, zcr, centroid, flatness}（worker 计算）。
                  也兼容仅传 rms 关键字。
        rms: 单独传 RMS（features 缺省时用）。

    Returns:
        {qualified, reason, rms, sample}；reserved=true 时退回 audio_reserved。
    """
    a = (_cfg().get("audio") or {})
    # 配置开关：reserved=true 保持 P616 预留语义（不激活）
    if bool(a.get("reserved", False)):
        return {"qualified": False, "reason": "audio_reserved", "sample": {}}

    f = features if isinstance(features, dict) else {}
    r = float(f.get("rms", rms) if f else rms)
    min_rms = float(a.get("min_rms", 1e-3))
    # 阈值依据：数字静音 WAV rms=0.0；受控 440Hz/0.3 幅度音调 rms≈0.212。
    # min_rms=1e-3 比音调低两个数量级、远高于静音地板(0.0)，
    # 拒绝纯静音/近零帧，接受任何真实声能（保守，宁可漏判不误判）。
    if r >= min_rms:
        return {"qualified": True, "reason": "ok_acoustic", "rms": round(r, 5),
                "sample": {"auditory_rms": round(r, 5),
                           "auditory_zcr": round(float(f.get("zcr", 0.0)), 5),
                           "auditory_centroid": round(float(f.get("centroid", 0.0)), 1)}}
    return {"qualified": False, "reason": "silent_frame", "rms": round(r, 5),
            "sample": {}}


def evaluate_language(text: str = "", char_count: int = 0) -> Dict[str, Any]:
    """[P625] 语言内容级判定：转写文本非空且字符数≥阈值。"""
    lg = (_cfg().get("language") or {})
    min_chars = int(lg.get("min_chars", 5))
    n = char_count or len(text or "")
    if n >= min_chars:
        return {"qualified": True, "reason": "ok_text", "chars": n,
                "sample": {"lang_text_len": n}}
    return {"qualified": False, "reason": "empty_text", "chars": n, "sample": {}}
