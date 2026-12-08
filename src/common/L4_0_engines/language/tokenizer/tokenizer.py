from __future__ import annotations


from common.L2_0_tools.path.canon import path_canon

import json
import logging
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = logging.getLogger("Tokenizer")

_VOCAB_DIR: Optional[str] = None
_VOCAB_PATH: Optional[str] = None

def _init_vocab_paths():
    global _VOCAB_DIR, _VOCAB_PATH
    if _VOCAB_DIR is None:
        _VOCAB_DIR = str(path_canon.get_data_dir("vocab"))
        os.makedirs(_VOCAB_DIR, exist_ok=True)
        _VOCAB_PATH = os.path.join(_VOCAB_DIR, "unified_vocab.json")
        # [P274 统一词表] 主词表优先 unified_vocab_freq.json（补丁29 训练同源
        # char 表，1681 字符 + specials，CJK 94.9%）；旧 unified_vocab.json
        # 为 6/21 多语言污染表（id 映射错位 1673/1681 曾致乱码），仅作降级。
        # [P451 §15.9] 频率词表真源=language_vocab.yaml vocab.vocab_file（真实位置
        # data/datasets/text/vocab/），不再写死 get_data_dir("vocab")（=data/vocab/ 错配）。
        _freq_rel = "data/datasets/text/vocab/unified_vocab_freq.json"
        try:
            from common.L3_0_base.config.config_router import load_yaml_config as _lvc
            _vf = ((_lvc("language_vocab") or {}).get("vocab", {}) or {}).get("vocab_file")
            if _vf:
                _freq_rel = str(_vf)
        except Exception as e:
            _logger.warning("_init_vocab_paths 执行失败: %s", e)
        try:
            _freq_rel = path_canon.canonicalize(_freq_rel)
        except Exception as e:
            _logger.warning("_init_vocab_paths 执行失败: %s", e)
        _proj_root = os.path.abspath(os.path.join(_VOCAB_DIR, "..", ".."))
        _FREQ_PATH = os.path.join(_proj_root, _freq_rel)
        if os.path.exists(_FREQ_PATH):
            _VOCAB_PATH = _FREQ_PATH

def _get_vocab_dir() -> str:
    _init_vocab_paths()
    return _VOCAB_DIR

def _get_vocab_path() -> str:
    _init_vocab_paths()
    return _VOCAB_PATH

def __getattr__(name: str):
    if name == "VOCAB_DIR":
        return _get_vocab_dir()
    if name == "VOCAB_PATH":
        return _get_vocab_path()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class WholeBrainTokenizer:
    SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<CLS>", "<SEP>", "<MASK>", "<SOS>", "<EOS>"]

    def __init__(self, max_vocab: int = 8192, max_chars: int = 4096,
                 embed_dim: int = 128, mode: str = "auto"):
        self.max_vocab = max_vocab
        self.max_chars = max_chars
        self.embed_dim = embed_dim
        self._token_to_id: Dict[str, int] = {}
        self._id_to_token: Dict[int, str] = {}
        self._token_embeddings: Dict[int, np.ndarray] = {}
        self._token_frequency: Dict[int, int] = {}
        self._next_id: int = 0
        self._built: bool = False
        # [补丁12] 词表模式：auto=读配置 / char=字符级（旧）/ qwen_bpe=Qwen 字节级 BPE
        if mode == "auto":
            try:
                from common.L1_0_definitions.config.vocab_config import _read_config
                _cfg = _read_config()
                mode = str((_cfg.get("vocab", {}) or {}).get("mode", "char")).lower()
            except Exception as e:
                _logger.warning("__init__ 执行失败: %s", e)
                mode = "char"
        self._mode = mode
        self._bpe = None
        if self._mode == "qwen_bpe":
            self._init_qwen_bpe()
            return  # qwen_bpe 模式不构建字符词表
        self._register_specials()
        self._init_char_vocab()

    def _init_qwen_bpe(self):
        """懒加载 QwenBPE（补丁12）：从配置的 tokenizer.json + 缓存构建；L8 失败回退字符模式"""
        try:
            from common.L4_0_engines.language.tokenizer.qwen_bpe import QwenBPE
            from common.L1_0_definitions.config.vocab_config import _read_config
            _cfg = (_read_config().get("vocab", {}) or {})
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
            tok_json = os.path.join(root, str(_cfg.get("qwen_tokenizer_json", "")))
            cache_dir = os.path.join(root, str(_cfg.get("qwen_cache_dir", "")))
            self._bpe = QwenBPE.resolve(tokenizer_json=tok_json, cache_dir=cache_dir)
            if self._bpe is not None:
                _logger.info("[Tokenizer] qwen_bpe 模式就绪: vocab_size=%d",
                             self._bpe.vocab_size)
            else:
                _logger.warning("[Tokenizer] qwen_bpe 构建失败，回退字符模式")
                self._mode = "char"
        except Exception as e:
            _logger.warning("[Tokenizer] qwen_bpe 初始化失败，回退字符模式: %s", e)
            self._mode = "char"
        if self._mode == "char":
            self._register_specials()
            self._init_char_vocab()

    def _register_specials(self):
        for tok in self.SPECIAL_TOKENS:
            self._register(tok, np.random.randn(self.embed_dim).astype(np.float32) * 0.02)

    def _register(self, token: str, embedding: Optional[np.ndarray] = None) -> int:
        if token in self._token_to_id:
            return self._token_to_id[token]
        tid = self._next_id
        self._token_to_id[token] = tid
        self._id_to_token[tid] = token
        if embedding is None:
            embedding = np.random.randn(self.embed_dim).astype(np.float32) * 0.02
        self._token_embeddings[tid] = embedding
        self._token_frequency[tid] = 0
        self._next_id += 1
        return tid

    def _init_char_vocab(self):
        ranges = [
            (0x4E00, 0x9FFF),
            (0x3400, 0x4DBF),
            (0x3040, 0x309F),
            (0x30A0, 0x30FF),
            (0xAC00, 0xD7AF),
            (0x0400, 0x04FF),
        ]
        for start, end in ranges:
            for cp in range(start, min(end + 1, start + 64)):
                ch = chr(cp)
                self._register(ch, self._char_embedding(ch))
        for ch in (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789 .,!?;:'\"()[]{}<>+-*/=%@#$&_|~`^"
        ):
            if ch not in self._token_to_id:
                self._register(ch, self._char_embedding(ch))

    @staticmethod
    def _char_embedding(ch: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(ch)) % (2**32))
        return rng.normal(0, 0.02, 128).astype(np.float32)

    def build_from_texts(self, texts: List[str], min_freq: int = 2,
                         max_subword_len: int = 4):
        word_counter: Counter = Counter()
        for text in texts:
            text = self._clean_text(text)
            words = self._segment_words(text)
            word_counter.update(words)
            for ch in text:
                if ch not in self._token_to_id and len(self._id_to_token) < self.max_chars:
                    self._register(ch, self._char_embedding(ch))

        freq_words = [(w, c) for w, c in word_counter.items()
                      if c >= min_freq and len(w) <= max_subword_len]
        freq_words.sort(key=lambda x: -x[1])

        limit = self.max_vocab - len(self._id_to_token)
        for word, freq in freq_words[:limit]:
            if word not in self._token_to_id:
                tid = self._register(word, self._word_embedding(word, freq))
                self._token_frequency[tid] = freq

        self._built = True
        _logger.info("[Tokenizer] 词汇表构建完成: %d tokens (specials=%d chars=%d words=%d)",
                      len(self._id_to_token), len(self.SPECIAL_TOKENS),
                      sum(1 for t in self._id_to_token.values() if len(t) == 1),
                      sum(1 for t in self._id_to_token.values() if len(t) > 1))

    @staticmethod
    def _clean_text(text: str) -> str:
        if text.startswith("{") or text.startswith("["):
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    text = " ".join(f"{k} {v}" for k, v in obj.items())
                elif isinstance(obj, list):
                    text = " ".join(str(x) for x in obj)
            except Exception as e:
                _logger.warning("_clean_text 执行失败: %s", e)
        text = re.sub(r"\s+", " ", text)
        return text.strip()[:2048]

    @staticmethod
    def _segment_words(text: str) -> List[str]:
        tokens: List[str] = []
        buf = ""
        for ch in text:
            if ch.isspace() or ch in ".,!?;:'\"()[]{}<>":
                if buf:
                    tokens.append(buf)
                    buf = ""
                if not ch.isspace():
                    tokens.append(ch)
            elif re.match(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]", ch):
                if buf:
                    tokens.append(buf)
                    buf = ""
                tokens.append(ch)
            else:
                buf += ch
        if buf:
            tokens.append(buf)
        return [t for t in tokens if t]

    @staticmethod
    def _word_embedding(word: str, freq: int) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(word)) % (2**32))
        emb = rng.normal(0, 0.02, 128).astype(np.float32)
        scale = min(1.0, np.log(freq + 1) / np.log(100))
        return emb * (0.5 + 0.5 * scale)

    def encode(self, text: str, max_len: int = 256) -> List[int]:
        if self._mode == "qwen_bpe" and self._bpe is not None:
            return self._bpe.encode(text, max_len=max_len)
        text = self._clean_text(text)
        words = self._segment_words(text)
        token_ids: List[int] = [self._token_to_id.get("<CLS>", 0)]

        for w in words:
            if w in self._token_to_id:
                token_ids.append(self._token_to_id[w])
            else:
                for ch in w:
                    tid = self._token_to_id.get(ch, self._token_to_id.get("<UNK>", 1))
                    token_ids.append(tid)

        token_ids.append(self._token_to_id.get("<SEP>", 3))

        if len(token_ids) > max_len:
            token_ids = token_ids[:max_len]
            token_ids[-1] = self._token_to_id.get("<SEP>", 3)
        else:
            pad_id = self._token_to_id.get("<PAD>", 0)
            token_ids += [pad_id] * (max_len - len(token_ids))

        for tid in token_ids:
            if tid in self._token_frequency:
                self._token_frequency[tid] += 1

        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        if self._mode == "qwen_bpe" and self._bpe is not None:
            return self._bpe.decode(token_ids)
        parts: List[str] = []
        for tid in token_ids:
            tok = self._id_to_token.get(tid, "")
            if tok in self.SPECIAL_TOKENS:
                continue
            parts.append(tok)
        return "".join(parts)

    def get_embedding_matrix(self) -> np.ndarray:
        matrix = np.zeros((self._next_id, self.embed_dim), dtype=np.float32)
        for tid, emb in self._token_embeddings.items():
            if tid < len(matrix):
                matrix[tid] = emb
        return matrix

    @property
    def vocab_size(self) -> int:
        if self._mode == "qwen_bpe" and self._bpe is not None:
            return self._bpe.vocab_size
        return self._next_id

    @property
    def pad_token_id(self) -> int:
        return self._token_to_id.get("<PAD>", 0)

    @property
    def unk_token_id(self) -> int:
        return self._token_to_id.get("<UNK>", 1)

    @property
    def cls_token_id(self) -> int:
        return self._token_to_id.get("<CLS>", 2)

    @property
    def sep_token_id(self) -> int:
        return self._token_to_id.get("<SEP>", 3)

    def save(self):
        _init_vocab_paths()
        os.makedirs(_VOCAB_DIR, exist_ok=True)
        data = {
            "config": {"max_vocab": self.max_vocab, "embed_dim": self.embed_dim},
            "tokens": {str(tid): tok for tid, tok in self._id_to_token.items()},
            "frequency": {str(tid): f for tid, f in self._token_frequency.items()},
            "next_id": self._next_id,
            "built": self._built,
            "special_tokens": self.SPECIAL_TOKENS,
        }
        try:
            with open(_VOCAB_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            _logger.info("[Tokenizer] 词汇表已保存: %d tokens → %s",
                          self._next_id, _VOCAB_PATH)
        except Exception as e:
            _logger.warning("[Tokenizer] 保存失败: %s", e)

    def load(self) -> bool:
        _init_vocab_paths()
        if not os.path.exists(_VOCAB_PATH):
            return False
        try:
            with open(_VOCAB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._token_to_id.clear()
            self._id_to_token.clear()
            self._token_embeddings.clear()
            self._token_frequency.clear()
            for tid_str, tok in data.get("tokens", {}).items():
                tid = int(tid_str)
                self._id_to_token[tid] = tok
                self._token_to_id[tok] = tid
                self._token_embeddings[tid] = np.random.randn(
                    self.embed_dim).astype(np.float32) * 0.02
                self._token_frequency[tid] = data.get("frequency", {}).get(tid_str, 0)
            self._next_id = data.get("next_id", len(self._id_to_token))
            self._built = data.get("built", False)
            _logger.info("[Tokenizer] 词汇表已加载: %d tokens", self._next_id)
            return True
        except Exception as e:
            _logger.warning("[Tokenizer] 加载失败: %s", e)
            return False

    def load_gguf_vocab(self, gguf_path: str, target_vocab_size: int = 0) -> dict:
        """从 GGUF 文件加载预训练模型词表，替换字符级词表

        将 Qwen 等预训练模型的 BPE 词表同步到 WholeBrainTokenizer，
        让 tokenizer 的 token id 空间与 SelfAssemblingModel 的 vocab_size 对齐。

        Args:
            gguf_path: GGUF 模型文件路径
            target_vocab_size: 目标词表大小（0=使用 GGUF 完整词表裁剪到该大小）

        Returns:
            加载统计 dict
        """
        report = {
            "success": False, "gguf_path": gguf_path,
            "source_vocab": 0, "loaded": 0, "truncated": 0, "error": None,
        }
        try:
            from common.L2_0_tools.seeds.extractors import extract_gguf
            _weights, _config, vocab = extract_gguf(gguf_path, max_tensors=1)
            report["source_vocab"] = len(vocab)
            if not vocab:
                report["error"] = "GGUF 无 vocab"
                return report

            # 按目标大小裁剪（与 SelfAssemblingModel.vocab_size 对齐）
            if target_vocab_size > 0 and len(vocab) > target_vocab_size:
                vocab = dict(list(vocab.items())[:target_vocab_size])
                report["truncated"] = report["source_vocab"] - len(vocab)

            # 重置内部词表，保留特殊 token
            self._token_to_id.clear()
            self._id_to_token.clear()
            self._token_embeddings.clear()
            self._token_frequency.clear()
            self._next_id = 0
            self._register_specials()

            # 加载 GGUF 词表（按 token id 排序，保持与预训练模型对齐）
            sorted_items = sorted(vocab.items(), key=lambda kv: kv[1])
            for tok, tid in sorted_items:
                # 跳过特殊 token 占用的 id（让特殊 token 保持原位）
                if tid < len(self.SPECIAL_TOKENS):
                    continue
                # 注册到 tokenizer，保留原始 id
                if tok not in self._token_to_id:
                    self._token_to_id[tok] = tid
                    self._id_to_token[tid] = tok
                    self._token_embeddings[tid] = self._char_embedding(tok)
                    self._token_frequency[tid] = 0
                    if tid >= self._next_id:
                        self._next_id = tid + 1

            self._built = True
            report["loaded"] = len(self._id_to_token)
            report["success"] = True
            _logger.info(
                "[Tokenizer] GGUF 词表加载: source=%d loaded=%d next_id=%d truncated=%d",
                report["source_vocab"], report["loaded"], self._next_id, report["truncated"],
            )
        except Exception as e:
            report["error"] = str(e)
            _logger.warning("[Tokenizer] GGUF 词表加载失败: %s", e)
        return report

    def align_vocab_size(self, target_size: int) -> bool:
        """对齐词表大小到目标值（与 SelfAssemblingModel.vocab_size 一致）

        如果当前词表小于目标，扩展到目标大小（剩余 id 用 <UNK_N> 占位）。
        如果当前词表大于目标，截断到目标大小。

        Args:
            target_size: 目标词表大小

        Returns:
            是否对齐成功
        """
        try:
            current = self._next_id
            if current < target_size:
                # 扩展：补充占位 token
                for tid in range(current, target_size):
                    placeholder = f"<UNK_{tid}>"
                    self._token_to_id[placeholder] = tid
                    self._id_to_token[tid] = placeholder
                    self._token_embeddings[tid] = np.random.randn(
                        self.embed_dim).astype(np.float32) * 0.02
                    self._token_frequency[tid] = 0
                self._next_id = target_size
                _logger.info("[Tokenizer] 词表扩展: %d → %d", current, target_size)
            elif current > target_size:
                # 截断
                to_remove = [tid for tid in self._id_to_token if tid >= target_size]
                for tid in to_remove:
                    tok = self._id_to_token.pop(tid, None)
                    if tok:
                        self._token_to_id.pop(tok, None)
                    self._token_embeddings.pop(tid, None)
                    self._token_frequency.pop(tid, None)
                self._next_id = target_size
                _logger.info("[Tokenizer] 词表截断: %d → %d", current, target_size)
            return True
        except Exception as e:
            _logger.warning("[Tokenizer] 词表对齐失败: %s", e)
            return False

    def get_stats(self) -> Dict[str, Any]:
        return {
            "vocab_size": self._next_id,
            "special_tokens": len(self.SPECIAL_TOKENS),
            "char_tokens": sum(1 for t in self._id_to_token.values() if len(t) == 1 and t not in self.SPECIAL_TOKENS),
            "word_tokens": sum(1 for t in self._id_to_token.values() if len(t) > 1),
            "built": self._built,
            "max_vocab": self.max_vocab,
            "embed_dim": self.embed_dim,
        }


_tokenizer: Optional[WholeBrainTokenizer] = None


def get_tokenizer(**kwargs) -> WholeBrainTokenizer:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = WholeBrainTokenizer(**kwargs)
        _tokenizer.load()
    return _tokenizer

TiandaoTokenizer = WholeBrainTokenizer  # [品牌兼容] 旧名别名指向同一类（新代码请用 WholeBrainTokenizer）
