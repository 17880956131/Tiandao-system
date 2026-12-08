# -*- coding: utf-8 -*-
"""
词表容量统一配置读取 — Phase 10-补丁5 + 补丁12

Phase 10-补丁5（消灭硬编码词表）：统一来源 configs/model/language_vocab.yaml vocab.initial_capacity。
Phase 10-补丁12（词表对齐 Qwen BPE）：vocab.mode 支持 qwen_bpe——容量=Qwen tokenizer.json
词表实际大小（151665），词表结构从"字符级"升级为"字节级 BPE 子词"（用户拍板：参照第三方
词表扩充到同样大小 + 从预训练模型提取知识）。

模式：
  - mode=char（缺省）：initial_capacity（旧行为，缺省 500 兼容）
  - mode=qwen_bpe：QwenBPE.resolve(qwen_tokenizer_json, qwen_cache_dir).vocab_size；
    任一步骤失败（L8 降级）→ 回退 initial_capacity，不 crash。
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import yaml

logger = logging.getLogger("vocab_config")

# [P327] 词表容量配置默认路径（已迁入 model/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "model", "language_vocab.yaml",
)
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("language_vocab", required=False) or _DEFAULT_CONFIG_PATH
except Exception:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

_CACHE: Optional[int] = None


def _project_root() -> str:
    """项目根（qwen tokenizer.json 为相对路径）；vocab_config 在 src/common/L1_0_definitions/config/，需 5 层"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))


def _read_config() -> dict:
    data = {}
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("词表配置读取失败（用缺省 500）: %s", e)
    return data


def _qwen_bpe_capacity(config: dict) -> int:
    """qwen_bpe 模式：QwenBPE 词表实际大小；L8 失败回退 0（调用方回退 initial_capacity）"""
    try:
        from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
        root = _project_root()
        tok_json = os.path.join(root, str(config.get("qwen_tokenizer_json", "")))
        cache_dir = os.path.join(root, str(config.get("qwen_cache_dir", "")))
        if not os.path.exists(tok_json):
            logger.warning("qwen_bpe 模式 tokenizer.json 不存在: %s（回退 char 容量）", tok_json)
            return 0
        bpe = QwenBPE.resolve(tokenizer_json=tok_json, cache_dir=cache_dir)
        if bpe is None:
            logger.warning("qwen_bpe 模式 QwenBPE 构建失败（回退 char 容量）")
            return 0
        return bpe.vocab_size
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("qwen_bpe 模式容量读取失败（回退 char 容量）: %s", e)
        return 0


def get_vocab_capacity() -> int:
    """概念流解码器词表容量（统一配置读取，缺省 500 兼容旧链路）"""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    data = _read_config()
    vocab_cfg = data.get("vocab", {}) or {}
    mode = str(vocab_cfg.get("mode", "char")).lower()
    cap = int(vocab_cfg.get("initial_capacity", 500) or 500)
    if mode == "qwen_bpe":
        qcap = _qwen_bpe_capacity(vocab_cfg)
        if qcap > 0:
            cap = qcap
    # [P1033 词表对齐护栏] 容量不得小于实际 tokenizer 词表。
    # 实证缺陷：configured initial_capacity=2048，而 WholeBrainTokenizer 字符模式实际
    # 加载 2085 tokens → 模型 embedding 只有 2048 行，tokenizer 产出的 id>=2048
    # （37 个 token）会越界/被截断。P1-fix 曾记录同类"tokenizer 6487 vs embedding 4096"
    # 问题，但只有下限兜底没覆盖"配置容量 > 实际词表"的反向情况。
    # 这里以 tokenizer 实际词表为准做下限对齐（L8：读取失败保持配置值）。
    try:
        from common.L4_0_engines.language.tokenizer.tokenizer import get_tokenizer
        _tok_n = int(get_tokenizer().vocab_size or 0)
        if _tok_n > cap:
            logger.warning(
                "词表容量对齐: 配置 %d < tokenizer 实际 %d → 提升到 %d（防 id 越界）",
                cap, _tok_n, _tok_n)
            cap = _tok_n
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("词表对齐护栏读 tokenizer 失败（保持配置值）: %s", e)
    cap = max(500, cap)
    _CACHE = cap
    return cap


__all__ = ["get_vocab_capacity"]
