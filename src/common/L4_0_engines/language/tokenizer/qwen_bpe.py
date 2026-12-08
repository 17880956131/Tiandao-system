# -*- coding: utf-8 -*-
"""
Qwen BPE 词表 — 本地构建（零外部依赖，无网络推理依赖）

Phase 10-补丁12 P0-1：词表结构从"字符级"升级为"字节级 BPE 子词"，对齐 Qwen 词表。
用户方向（2026-08-03 拍板）：参照第三方词表扩充到同样大小 + 从预训练模型提取知识。

数据来源：
  1. tokenizer.json（HF/ModelScope 官方格式，Qwen2.5-0.5B：vocab 151643 + merges 151387
     + added_tokens 293 = 总 151936）——一次性下载后本地缓存（data/vocab/qwen_bpe/），
     之后完全离线。Qwen2.5/3 为 Apache-2.0，词表可合法参照（用户拍板）。
  2. GGUF 内嵌 tokenizer（备选，llama.cpp 新版 tiktoken 存储格式需 gguf 库新版支持，
     当前 0.19.0 解析失败 —— 如实记录，tokenizer.json 为首选源）。

实现：标准 GPT-2/Qwen 风格 byte-level BPE（tiktoken 字节编码 + merges 贪心合并）：
  - encode: 文本 → utf-8 字节 → tiktoken 字节→字符映射 → merges 贪心合并 → token ids
  - decode: token id → token 字符串（utf-8 编码）→ 拼接 → utf-8 解码
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("qwen_bpe")


def _bytes_to_unicode() -> Dict[int, str]:
    """tiktoken 标准字节→字符映射（GPT-2/Qwen 同款，确定性）"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_TO_CHAR = _bytes_to_unicode()
_UNICODE_TO_BYTE = {v: k for k, v in _BYTE_TO_CHAR.items()}


class QwenBPE:
    """Qwen 字节级 BPE tokenizer（本地构建，encode/decode 双通道）"""

    def __init__(self, vocab: Dict[str, int], merges: List[str],
                 bos_id: int = 0, eos_id: int = 0):
        self._char_to_id: Dict[str, int] = dict(vocab)
        self._id_to_token: Dict[int, str] = {i: t for t, i in vocab.items()}
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        # [2026-08-31] 最大token id（用于encode时安全截断，防止embedding越界）
        self._max_id: int = max(self._char_to_id.values()) if self._char_to_id else 0
        # merges rank："a b"（tiktoken 字符对，空格分隔）→ rank（越小越优先）
        # [补丁40] 保留原始 merges 列表（save_cache 需要；修复缓存永远写不进的回环）
        self._merges: List[str] = [str(m) for m in merges]
        self._merges_ranks: Dict[str, int] = {}
        for rank, m in enumerate(merges):
            parts = str(m).split(" ", 1)
            if len(parts) == 2:
                self._merges_ranks[parts[0] + parts[1]] = rank
        # 单字节兜底 id（byte-level 应覆盖全部 256 字节）
        self._byte_to_id: Dict[int, int] = {
            b: self._char_to_id.get(_BYTE_TO_CHAR.get(b, chr(b)), 0)
            for b in range(256)
        }

    @property
    def vocab_size(self) -> int:
        return len(self._char_to_id)

    @property
    def merges(self) -> List[str]:
        """原始 merges 对（"a b" 格式，save_cache 落盘用）"""
        return list(self._merges)

    # ── 编码 ──
    def encode(self, text: str, max_len: int = 0) -> List[int]:
        """文本 → token ids（字节级 BPE）"""
        if not text:
            return []
        raw = text.encode("utf-8", errors="ignore")
        chars = [_BYTE_TO_CHAR.get(b, chr(b)) for b in raw]
        merged = self._bpe_merge(chars)
        ids: List[int] = []
        for c in merged:
            i = self._char_to_id.get(c)
            if i is not None:
                # [2026-08-31] 安全截断：防止token id超过词表范围（embedding越界）
                ids.append(min(i, self._max_id))
            else:
                # fallback：拆单字节（不应走到，byte-level 覆盖全字节）
                for ch in c:
                    fallback_id = self._char_to_id.get(ch, 0)
                    ids.append(min(fallback_id, self._max_id))
        if max_len and len(ids) > max_len:
            ids = ids[:max_len]
        return ids

    def _bpe_merge(self, chars: List[str]) -> List[str]:
        """贪心合并：重复找 rank 最小的相邻字符对合并"""
        while len(chars) > 1:
            best_rank = None
            best_idx = None
            for i in range(len(chars) - 1):
                pair = chars[i] + chars[i + 1]
                r = self._merges_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx is None:
                break
            chars = chars[:best_idx] + [chars[best_idx] + chars[best_idx + 1]] + chars[best_idx + 2:]
        return chars

    # ── 解码 ──
    def decode(self, token_ids: List[int]) -> str:
        """token ids → 文本（tiktoken 字符表示按 unicode→byte 反查还原字节 → utf-8）"""
        raw = bytearray()
        for i in token_ids:
            t = self._id_to_token.get(int(i))
            if t is None:
                continue
            for ch in t:
                b = _UNICODE_TO_BYTE.get(ch)
                if b is not None:
                    raw.append(b)
                else:
                    # 特殊 token（<|endoftext|> 等）：其字符均落在字节表内（ASCII），
                    # 理论上不会走到；兜底 utf-8 编码
                    raw += ch.encode("utf-8", errors="ignore")
        return bytes(raw).decode("utf-8", errors="replace")

    # ── 来源 ──
    @classmethod
    def from_tokenizer_json(cls, path: str) -> "QwenBPE":
        """从 HF/ModelScope tokenizer.json 构建（tiktoken 格式）"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = data.get("model", {})
        vocab: Dict[str, int] = dict(model.get("vocab", {}))
        # added_tokens（含特殊 token，如 <|endoftext|>）
        for at in data.get("added_tokens", []) or []:
            if isinstance(at, dict) and at.get("content") is not None:
                vocab.setdefault(at["content"], int(at["id"]))
        # HF 新格式 added_tokens_decoder
        for sid, sv in (data.get("added_tokens_decoder") or {}).items():
            content = sv.get("content") if isinstance(sv, dict) else sv
            if content is not None:
                vocab.setdefault(content, int(sid))
        merges: List[str] = model.get("merges", []) or []
        return cls(vocab, merges)

    @classmethod
    def from_gguf(cls, gguf_path: str) -> "QwenBPE":
        """从 GGUF 提取完整词表（tokenizer.ggml.tokens / tokenizer.ggml.merges 字段）。

        [P505] 修复：原实现用 GGUFReader 底层 parts 索引（旧 API，版本相关）解析失败而硬编码 raise；
        改用 ReaderField.contents()（get_field 解码接口）可正确还原 Qwen/DeepSeek 完整词表
        （实测 DeepSeek-R1: tokens=151936, merges=151387，均为 tiktoken 字符表示，与本地直接兼容）。
        自足提取，不再依赖下载 tokenizer.json。
        """
        from gguf import GGUFReader
        r = GGUFReader(str(gguf_path))

        def _field(name: str):
            f = r.get_field(name)
            if f is None:
                return []
            c = f.contents() if callable(f.contents) else f.contents
            if c is None:
                return []
            if hasattr(c, "tolist"):
                try:
                    return c.tolist()
                except Exception as e:  # noqa: BLE001 — object array 等
                    logger.debug("_field 执行失败: %s", e)
                    return list(c)
            return list(c)

        tokens = _field("tokenizer.ggml.tokens")
        merges = _field("tokenizer.ggml.merges")
        if not tokens:
            raise ValueError(f"GGUF 无 tokenizer.ggml.tokens: {gguf_path}")
        vocab: Dict[str, int] = {}
        for i, t in enumerate(tokens):
            vocab.setdefault(str(t), i)
        logger.info("QwenBPE.from_gguf: tokens=%d merges=%d", len(vocab), len(merges))
        return cls(vocab, [str(m) for m in merges])

    # ── 缓存 / 统一入口 ──
    def save_cache(self, dir_path: str) -> None:
        """落盘缓存（vocab/merges/meta），避免每次解析大 JSON"""
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(self._char_to_id, f, ensure_ascii=False)
        with open(d / "merges.json", "w", encoding="utf-8") as f:
            json.dump(self.merges, f, ensure_ascii=False)  # 原始 "a b" 对（勿存合并键）
        with open(d / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"bos_id": self.bos_id, "eos_id": self.eos_id,
                       "vocab_size": self.vocab_size}, f, ensure_ascii=False)

    @classmethod
    def load_cache(cls, dir_path: str, max_vocab_size: int = 0) -> Optional["QwenBPE"]:
        """从缓存加载；不存在/损坏返回 None（L8 降级）

        Args:
            dir_path: 缓存目录路径
            max_vocab_size: 最大词表大小（>0时过滤掉id >= max_vocab_size的token）
                           用于匹配目标模型的vocab_size，防止token id越界
        """
        d = Path(dir_path)
        v_f, m_f, meta_f = d / "vocab.json", d / "merges.json", d / "meta.json"
        if not (v_f.exists() and m_f.exists()):
            return None
        try:
            with open(v_f, "r", encoding="utf-8") as f:
                vocab = json.load(f)
            with open(m_f, "r", encoding="utf-8") as f:
                merges = json.load(f)
            bos = eos = 0
            if meta_f.exists():
                with open(meta_f, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                bos = int(meta.get("bos_id", 0))
                eos = int(meta.get("eos_id", 0))
            # [P228-opt17] 缓存有效性校验（防坏缓存再生——GGUF元数据垃圾混入导致token id错位）：
            # ① 合法GPT-2风格vocab[0]='!' ② 不得含GGUF元数据字符串 ③ bos_id不得异常
            # （历史事故：坏缓存'!' id=6 而非0，全部token错位→生成乱码）
            if not isinstance(vocab, dict) or not vocab:
                raise ValueError("缓存vocab为空或非dict")
            if any("tokenizer.ggml" in str(t) or "\x00" in str(t) for t in vocab):
                raise ValueError("缓存vocab含GGUF元数据垃圾，缓存无效")
            first = sorted(vocab.items(), key=lambda kv: kv[1])[0]
            # [2026-10-04] 放宽起点校验：经典 GPT-2 词表 id=0 为 '!'，
            # 但 Qwen 系列词表 id=0 是特殊 token（如 '<|endoftext|>'），同样合法；
            # 仅当非 '!' 且非 '<|...|>' 特殊 token 格式时判坏缓存
            if first[0] != "!" and not (
                first[0].startswith("<|") and first[0].endswith("|>")
            ):
                raise ValueError(f"缓存vocab起点异常: {first[0]!r}（应为'!'或Qwen特殊token）")
            if bos > 100000 or eos > 100000:
                raise ValueError(f"缓存bos/eos异常: {bos}/{eos}")
            # [2026-08-31] 过滤超范围token：tokenizer.json可能包含id > vocab_size的额外token
            # （如Qwen3新增token），导致embedding索引越界
            if max_vocab_size > 0:
                original_size = len(vocab)
                vocab = {k: v for k, v in vocab.items() if v < max_vocab_size}
                filtered = original_size - len(vocab)
                if filtered > 0:
                    logger.info(
                        "QwenBPE 词表过滤: 原始%d个token, 过滤%d个id>=%d的token, 剩余%d个",
                        original_size, filtered, max_vocab_size, len(vocab),
                    )
            return cls(vocab, merges, bos_id=bos, eos_id=eos)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("QwenBPE 缓存加载失败（将回退 tokenizer.json）: %s", e)
            return None

    @classmethod
    def resolve(cls, tokenizer_json: Optional[str] = None,
                cache_dir: Optional[str] = None,
                max_vocab_size: int = 0) -> Optional["QwenBPE"]:
        """统一入口：缓存优先 → tokenizer.json → None（L8 降级）

        Args:
            tokenizer_json: tokenizer.json 文件路径
            cache_dir: 缓存目录路径
            max_vocab_size: 最大词表大小（>0时过滤超范围token）
        """
        if cache_dir:
            bpe = cls.load_cache(cache_dir, max_vocab_size=max_vocab_size)
            if bpe is not None:
                return bpe
        if tokenizer_json and os.path.exists(tokenizer_json):
            try:
                bpe = cls.from_tokenizer_json(tokenizer_json)
                if max_vocab_size > 0:
                    # 从tokenizer.json加载后也过滤超范围token
                    original_size = len(bpe._char_to_id)
                    bpe._char_to_id = {k: v for k, v in bpe._char_to_id.items() if v < max_vocab_size}
                    bpe._id_to_token = {v: k for k, v in bpe._char_to_id.items()}
                    logger.info("QwenBPE 词表过滤: 原始%d, 过滤后%d", original_size, len(bpe._char_to_id))
                if cache_dir:
                    try:
                        bpe.save_cache(cache_dir)
                    except Exception as e:  # noqa: BLE001
                        logger.debug("QwenBPE 缓存写入失败: %s", e)
                return bpe
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("QwenBPE tokenizer.json 解析失败: %s", e)
        return None


__all__ = ["QwenBPE", "_bytes_to_unicode"]
