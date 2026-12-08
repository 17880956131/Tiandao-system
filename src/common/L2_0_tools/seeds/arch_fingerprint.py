# -*- coding: utf-8 -*-
"""架构指纹识别器 — 对 GGUF/HF 权重文件进行架构族识别 + 结构参数摘要。

目标：
  - 不依赖模型名，仅基于权重命名模式 + GGUF 元数据，识别 Qwen / Llama /
    Mistral / Gemma / Phi / GPT-2 等常见 Decoder-only 族。
  - 返回标准 fingerprint 结构，供下游 build_universal_mapping()、
    跨架构投影层、SelfAssemblingModel.assemble_from_fingerprint() 使用。
  - 未知架构不抛异常：降级为 unknown + 告警 + 默认配置 +
    user_confirmation_required=True（等待用户确认是否跳过注入）。

与自组装能力补齐专项方案 §3 对齐：
  输入：GGUF 文件路径 OR (weights_np, config)
  输出：ArchitectureFingerprint dict
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_logger = logging.getLogger("ArchFingerprint")


# ---------------------------------------------------------------------------
# 标准架构族 & 注意力机制枚举
# ---------------------------------------------------------------------------
ARCH_FAMILIES = {
    "qwen", "llama", "mistral", "gemma", "phi", "gpt2", "clip", "mmproj", "unknown",
}

ATTN_MECHANISMS = {"mha", "gqa", "mqa", "unknown"}

DEFAULT_UNKNOWN_CONFIG: Dict[str, Any] = {
    "hidden_dim": 1024,
    "num_layers": 6,          # 硬约束 L36: 不超过 6
    "num_heads": 16,
    "num_kv_heads": 4,
    "vocab_size": 151646,
    "context_length": 4096,
}


# ---------------------------------------------------------------------------
# 辅助：从 config 按优先级解析整数
# ---------------------------------------------------------------------------
def _resolve_int(config: Dict[str, Any],
                 keys: List[str],
                 default: int) -> int:
    for k in keys:
        v = config.get(k)
        if v is None:
            continue
        try:
            return int(v)
        except Exception:
            continue
    return default


# ---------------------------------------------------------------------------
# 辅助：从权重样本推断架构族（不依赖 config）
# ---------------------------------------------------------------------------
def _infer_from_weight_names(weight_names: List[str]) -> Tuple[str, List[str]]:
    """权重命名模式 → (arch_guess, special_features)。

    典型模式：
      Qwen/Llama/Mistral/Gemma/Phi: model.layers.N.self_attn.q_proj.weight
      GGUF 内部名 (blk.N.*):      blk.N.attn_q.weight
      GPT-2:                       transformer.h.N.attn.c_attn.weight
    """
    has_model_layers = any(
        "model.layers" in n and ("self_attn" in n or "attn" in n)
        for n in weight_names
    )
    has_blk = any(n.startswith("blk.") and ".attn_" in n for n in weight_names)
    has_gpt2_c_attn = any(
        "transformer.h." in n and "attn.c_attn" in n for n in weight_names
    )

    features: List[str] = []
    if any("sliding_window" in n.lower() for n in weight_names):
        features.append("sliding_window")
    if any("geglu" in n.lower() for n in weight_names):
        features.append("geglu")
    if any("rope" in n.lower() for n in weight_names):
        features.append("rope")

    if has_gpt2_c_attn:
        return "gpt2", features
    if has_model_layers or has_blk:
        # 此时无法进一步细分（都用相同 naming），返回通用 "llama_like"。
        # 调用端会再用 GGUF 元数据键做二次分类。
        return "llama_like", features
    return "unknown", features


def _infer_attn_mechanism(num_heads: int, num_kv_heads: int) -> str:
    if num_kv_heads <= 0:
        return "unknown"
    if num_kv_heads == num_heads:
        return "mha"
    if num_kv_heads == 1:
        return "mqa"
    return "gqa"


# ---------------------------------------------------------------------------
# GGUF 权威元数据 general.architecture 识别
# ---------------------------------------------------------------------------
# [P393] 配置驱动：从 arch_tree 配置加载，fallback 到内置列表
_GGUF_ARCH_TO_FAMILY: List[Tuple[str, str]] = [
    ("qwen", "qwen"),     # qwen2 / qwen2.5 / qwen3 / qwen3.5 ...
    ("gpt2", "gpt2"),     # gpt2
    ("mistral", "mistral"),
    ("gemma", "gemma"),   # gemma / gemma2 / gemma3 ...
    ("phi", "phi"),       # phi / phi2 / phi3 ...
    ("llama", "llama"),
    ("clip", "clip"),     # CLIP 视觉编码器（mmproj 文件）
    ("mmproj", "mmproj"), # 多模态投影文件
]


def _load_gguf_prefixes_from_config() -> None:
    """[P393] 从架构树配置加载 GGUF 前缀识别规则

    如果配置加载成功，覆盖内置的 _GGUF_ARCH_TO_FAMILY
    """
    global _GGUF_ARCH_TO_FAMILY
    try:
        from common.L2_0_tools.seeds.arch_tree_config import ArchTreeConfig
        ArchTreeConfig.load()
        archs = ArchTreeConfig.get_all_architectures()

        config_prefixes: List[Tuple[str, str]] = []
        for arch_name, arch_cfg in archs.items():
            fingerprint = arch_cfg.get("fingerprint", {})
            for prefix in fingerprint.get("gguf_arch_prefix", []):
                config_prefixes.append((prefix, arch_name))

        if config_prefixes:
            # 按前缀长度倒序，确保长前缀优先匹配
            config_prefixes.sort(key=lambda x: len(x[0]), reverse=True)
            _GGUF_ARCH_TO_FAMILY = config_prefixes
            _logger.info(
                "[P393] 架构前缀识别规则已从配置加载: %d 条规则",
                len(config_prefixes),
            )
    except Exception as e:
        _logger.warning(
            "[P393] 从配置加载架构前缀失败，用内置默认: %s",
            str(e)[:100],
        )


# 启动时自动加载配置（只加载一次）
_load_gguf_prefixes_from_config()


def _gguf_arch(config: Dict[str, Any]) -> Optional[str]:
    """从 config 读取 GGUF 权威架构字段 general.architecture（含常见别名）。"""
    for k in ("general.architecture", "general.arch", "arch"):
        v = config.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
    return None


def _map_gguf_arch_to_family(gguf_arch: Optional[str]) -> Optional[str]:
    """将 GGUF general.architecture 映射到已知架构族；无法识别返回 None。

    例如 "qwen2"/"qwen3" -> "qwen"，"gemma3" -> "gemma"，
    "phi3" -> "phi"，"gpt2" -> "gpt2"，"llama" -> "llama"，
    "deepseek2" 等未知族返回 None（交由启发式兜底，避免误标）。
    """
    if not gguf_arch:
        return None
    s = str(gguf_arch).strip().lower()
    for key, fam in _GGUF_ARCH_TO_FAMILY:
        if s.startswith(key):
            return fam
    return None


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
class ArchitectureFingerprint:
    """架构指纹识别器（类封装，便于后续扩展识别策略）。"""

    # ----- 用户侧主 API ---------------------------------------------------
    @classmethod
    def identify(cls,
                 gguf_path: Optional[str] = None,
                 weights_np: Optional[Dict[str, Any]] = None,
                 config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """识别权重文件的架构指纹。

        Args:
            gguf_path:   .gguf 文件路径（优先级 1：会读取 GGUFReader 取 config+weights 前 10 个名）
            weights_np:  已提取的权重 dict（优先级 2，与 config 搭配使用）
            config:      元数据配置（与 weights_np 搭配使用）

        Returns:
            fingerprint dict，字段与自组装方案 §3.2 对齐：
              arch_family, hidden_dim, num_layers, num_heads, num_kv_heads,
              vocab_size, context_length, attention_mechanism, special_features,
              confidence, user_confirmation_required, source
        """
        w_names: List[str] = []
        cfg: Dict[str, Any] = dict(config or {})

        if gguf_path and Path(gguf_path).exists():
            sub_cfg, sub_names = cls._probe_gguf(gguf_path)
            cfg.update({k: v for k, v in sub_cfg.items() if k not in cfg})
            w_names = sub_names or w_names

        if weights_np and not w_names:
            w_names = list(weights_np.keys())[:50]

        return cls._build(weights_sample=w_names, config=cfg,
                          source=gguf_path or "weights+config")

    # ----- GGUF 探测（不加载全部权重，仅取元数据 + 前 10 个 tensor 名） ----
    @classmethod
    def _probe_gguf(cls, path: str) -> Tuple[Dict[str, Any], List[str]]:
        cfg: Dict[str, Any] = {}
        names: List[str] = []
        try:
            from gguf import GGUFReader
        except ImportError:
            return cfg, names
        try:
            reader = GGUFReader(str(path))
            for k, f in reader.fields.items():
                try:
                    val = f.contents()
                except Exception:
                    continue
                # GGUF 字符串字段（如 general.architecture）可能返回 bytes，
                # 需先解码为 str，否则会被下述类型过滤丢弃，导致架构识别失败。
                if isinstance(val, bytes):
                    try:
                        val = val.decode("utf-8", "replace")
                    except Exception:
                        val = repr(val)
                if isinstance(val, (str, int, float, bool)):
                    cfg[k] = val
            for i, t in enumerate(reader.tensors):
                if i >= 10:
                    break
                names.append(t.name)
        except Exception as e:
            _logger.warning("GGUF 指纹探测失败 %s: %s", path, e)
        return cfg, names

    # ----- 综合分类 -------------------------------------------------------
    @classmethod
    def _classify_arch(cls, weights_sample: List[str],
                       config: Dict[str, Any]) -> Tuple[str, float, List[str]]:
        name_guess, features = _infer_from_weight_names(weights_sample)

        # --- GPT-2：权重命名已能唯一确定 ---
        if name_guess == "gpt2":
            return "gpt2", 0.96, features

        # --- 优先 1：GGUF 权威元数据 general.architecture 直接定族 ---
        # 这是 GGUF 标准字段（_verify_seed_models.py 已验证），Mistral 等族
        # 常以 "llama" 作为 architecture，再用 sliding_window 特征修正。
        gguf_fam = _map_gguf_arch_to_family(_gguf_arch(config))
        if gguf_fam:
            gguf_sw = _resolve_int(config, [
                "llama.attention.sliding_window", "attention.sliding_window",
                "sliding_window", "mistral.sliding_window",
            ], 0)
            if gguf_fam == "llama" and gguf_sw > 0:
                # GGUF 标为 llama 但带 sliding_window => 实为 Mistral 族
                f = list(features)
                if "sliding_window" not in f:
                    f.append("sliding_window")
                return "mistral", 0.95, f
            return gguf_fam, 0.97, features

        # --- 优先 2：通用 llama_like：再用 config 元数据键做细分 ---
        # Qwen 族 GGUF 元数据前缀
        qwen_keys = [k for k in config if k.startswith("qwen")]
        llama_keys = [k for k in config if k.startswith("llama.")]

        # Gemma 特征：gemma 元数据 + geglu
        gemma_candidate = any(
            (isinstance(v, bool) and bool(v)) or
            (isinstance(v, (int, float)) and int(v) == 1)
            for k, v in config.items()
            if "gemma" in k.lower() and ("final_norm" in k.lower() or "use" in k.lower())
        )
        # Mistral 特征：llama.attention.sliding_window 存在且>0
        sw = _resolve_int(config, [
            "llama.attention.sliding_window", "attention.sliding_window",
            "sliding_window", "mistral.sliding_window",
        ], 0)
        mistral_candidate = sw > 0
        # Phi：用文件名/元数据键
        phi_keys = [k for k in config if "phi" in k.lower()]

        if qwen_keys and name_guess == "llama_like":
            return "qwen", 0.97, features
        if mistral_candidate:
            features = list(features)
            if "sliding_window" not in features:
                features.append("sliding_window")
            return "mistral", 0.93, features
        if gemma_candidate:
            if "geglu" not in features:
                features = list(features) + ["geglu"]
            return "gemma", 0.90, features
        if phi_keys:
            return "phi", 0.88, features
        if llama_keys and name_guess == "llama_like":
            # 最后兜底：没有 qwen/mistral/gemma/phi 证据，判为 llama
            return "llama", 0.82, features

        if name_guess == "llama_like":
            # 最次兜底：未知但大概率是 llama 族开源模型
            if "qwen" in str(config).lower():
                return "qwen", 0.70, features
            return "unknown", 0.50, features
        return "unknown", 0.30, features

    # ----- 最终结构构建 ---------------------------------------------------
    @classmethod
    def _build(cls,
               weights_sample: List[str],
               config: Dict[str, Any],
               source: str) -> Dict[str, Any]:
        arch, conf, features = cls._classify_arch(weights_sample, config)

        # 结构参数：先按 GGUF config 解析 → 再 default（unknown 时用默认值）
        # 用检测到的 GGUF architecture 前缀动态补族字段（如 gemma3.block_count），
        # 使 gemma / mistral / gpt2 等非 Qwen 族也能解析真实结构参数。
        pref = _gguf_arch(config)

        def _pref_keys(field: str) -> List[str]:
            return [f"{pref}.{field}"] if pref else []

        num_layers_raw = _resolve_int(config, _pref_keys("block_count") + [
            "qwen35.block_count", "qwen3.block_count", "qwen2.block_count",
            "qwen.block_count", "llama.block_count", "phi.block_count",
            "gemma.block_count", "mistral.block_count", "gpt2.block_count",
            "num_hidden_layers", "n_layers", "block_count",
        ], DEFAULT_UNKNOWN_CONFIG["num_layers"])
        # 硬约束 L36：max(1, min(spec, 32)) — 原6层限制已于2026-08-31解除
        num_layers = max(1, min(int(num_layers_raw), 32))

        hidden_dim = _resolve_int(config, _pref_keys("embedding_length") + [
            "qwen35.embedding_length", "qwen3.embedding_length",
            "qwen2.embedding_length", "qwen.embedding_length",
            "llama.embedding_length", "phi.embedding_length",
            "gemma.embedding_length", "mistral.embedding_length",
            "gpt2.embedding_length",
            "hidden_size", "hidden_dim", "embedding_length", "d_model",
        ], DEFAULT_UNKNOWN_CONFIG["hidden_dim"])

        num_heads = _resolve_int(config, _pref_keys("attention.head_count") + [
            "qwen35.attention.head_count", "qwen3.attention.head_count",
            "qwen2.attention.head_count", "qwen.attention.head_count",
            "llama.attention.head_count", "phi.attention.head_count",
            "gemma.attention.head_count", "mistral.attention.head_count",
            "gpt2.attention.head_count",
            "num_attention_heads", "n_heads", "attention.head_count",
        ], DEFAULT_UNKNOWN_CONFIG["num_heads"])

        num_kv_heads = _resolve_int(config, _pref_keys("attention.head_count_kv") + [
            "qwen35.attention.head_count_kv", "qwen3.attention.head_count_kv",
            "qwen2.attention.head_count_kv", "qwen.attention.head_count_kv",
            "llama.attention.head_count_kv", "phi.attention.head_count_kv",
            "gemma.attention.head_count_kv", "mistral.attention.head_count_kv",
            "gpt2.attention.head_count_kv",
            "num_key_value_heads", "attention.head_count_kv",
        ], DEFAULT_UNKNOWN_CONFIG["num_kv_heads"])
        # 合法性：num_kv_heads 不应超过 num_heads
        if num_kv_heads > num_heads:
            num_kv_heads = num_heads

        vocab_size = _resolve_int(config, _pref_keys("vocab_size") + [
            "qwen35.vocab_size", "qwen3.vocab_size", "qwen2.vocab_size",
            "qwen.vocab_size", "llama.vocab_size", "phi.vocab_size",
            "gemma.vocab_size", "mistral.vocab_size", "gpt2.vocab_size",
            "vocab_size", "tokenizer.ggml.tokens_len",
        ], DEFAULT_UNKNOWN_CONFIG["vocab_size"])

        context_length = _resolve_int(config, _pref_keys("context_length") + [
            "qwen35.context_length", "qwen3.context_length",
            "qwen2.context_length", "qwen.context_length",
            "llama.context_length", "phi.context_length",
            "gemma.context_length", "mistral.context_length",
            "gpt2.context_length",
            "max_position_embeddings", "context_length", "n_ctx",
        ], DEFAULT_UNKNOWN_CONFIG["context_length"])

        attn = _infer_attn_mechanism(num_heads, num_kv_heads)

        # 未知架构 + 低置信度 -> 需要用户确认是否继续（兜底策略 §3.3）
        need_confirm = (arch == "unknown") or (conf < 0.50)

        if arch == "unknown":
            _logger.warning(
                "[ArchFingerprint] 未知架构 source=%s confidence=%.2f。"
                "将降级为默认配置(hidden_dim=%s,num_layers=%s)并等待用户确认。"
                "权重注入将被跳过（仅自组装空白模型）。",
                source, conf, hidden_dim, num_layers,
            )

        return {
            "arch_family": arch,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_layers_raw": int(num_layers_raw),  # 保留原始值（裁剪前），供投影层判断
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "vocab_size": vocab_size,
            "context_length": context_length,
            "attention_mechanism": attn,
            "special_features": list(features),
            "confidence": float(conf),
            "user_confirmation_required": need_confirm,
            "source": source,
        }


# ---------------------------------------------------------------------------
# 便捷函数（保持模块 API 友好）
# ---------------------------------------------------------------------------
def identify_architecture(
    gguf_path: Optional[str] = None,
    weights_np: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return ArchitectureFingerprint.identify(
        gguf_path=gguf_path, weights_np=weights_np, config=config,
    )


__all__ = [
    "ArchitectureFingerprint",
    "identify_architecture",
    "ARCH_FAMILIES",
    "ATTN_MECHANISMS",
]
