from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

from ._types import EmbedSegment, OOVEntry, VocabUpdateEvent
from ._utils import (
    CLIP_GRAD,
    DEFAULT_EMBED_DIM,
    DEFAULT_MAX_DYNAMIC,
    EMA_DYNAMIC_ALPHA,
    EMA_PRETRAINED_ALPHA,
    EMBED_INIT_NOISE,
    OOV_FREQ_THRESHOLD,
    OOV_MAX_QUEUE,
    _get_aligned_data_dir,
    logger,
)

import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
try:
    from common.L4_0_engines.infra.unified.vocabulary.manager import UnifiedVocabularyManager
except ImportError:
    UnifiedVocabularyManager = None  # type: ignore


_logger = logging.getLogger(__name__)
class AlignedEmbeddingLayer(ToolBase):
    def __init__(self, pretrained_embeddings: np.ndarray,
                 embed_dim: int = DEFAULT_EMBED_DIM,
                 max_dynamic: int = DEFAULT_MAX_DYNAMIC,
                 ema_pretrained: float = EMA_PRETRAINED_ALPHA,
                 ema_dynamic: float = EMA_DYNAMIC_ALPHA):
        self.embed_dim = embed_dim
        self.max_dynamic = max_dynamic
        self.ema_pretrained = ema_pretrained
        self.ema_dynamic = ema_dynamic

        pretrained = np.asarray(pretrained_embeddings, dtype=np.float32)
        if pretrained.ndim == 1:
            pretrained = pretrained.reshape(1, -1)
        if pretrained.shape[1] != embed_dim:
            if pretrained.shape[1] < embed_dim:
                pad = np.zeros((pretrained.shape[0], embed_dim - pretrained.shape[1]),
                                dtype=np.float32)
                pretrained = np.hstack([pretrained, pad])
            else:
                pretrained = pretrained[:, :embed_dim]
        self._pretrained_emb = pretrained.copy()
        self._pretrained_size = pretrained.shape[0]

        self._dynamic_emb = np.zeros((0, embed_dim), dtype=np.float32)
        self._dynamic_size = 0

        self._weight_manager: Optional[Any] = None
        self._lock = threading.RLock()

    @property
    def pretrained_size(self) -> int:
        return self._pretrained_size

    @property
    def dynamic_size(self) -> int:
        return self._dynamic_size

    @property
    def total_size(self) -> int:
        return self._pretrained_size + self._dynamic_size

    def set_weight_manager(self, wm):
        self._weight_manager = wm

    def expand(self, new_embeddings: np.ndarray) -> int:
        new_emb = np.asarray(new_embeddings, dtype=np.float32)
        if new_emb.ndim == 1:
            new_emb = new_emb.reshape(1, -1)
        if new_emb.shape[1] != self.embed_dim:
            raise ValueError(
                f"Embed dim mismatch: {new_emb.shape[1]} != {self.embed_dim}")
        with self._lock:
            if self._dynamic_size + new_emb.shape[0] > self.max_dynamic:
                raise RuntimeError(
                    f"Dynamic vocab limit exceeded: {self._dynamic_size} "
                    f"+ {new_emb.shape[0]} > {self.max_dynamic}")
            offset = self._pretrained_size + self._dynamic_size
            self._dynamic_emb = np.vstack([self._dynamic_emb, new_emb])
            self._dynamic_size += new_emb.shape[0]
        return offset

    def embed(self, ids: Union[int, List[int], np.ndarray]) -> np.ndarray:
        if isinstance(ids, (int, np.integer)):
            ids = np.array([int(ids)])
        ids = np.asarray(ids, dtype=np.int64)
        flat = ids.flatten()
        out = np.zeros((len(flat), self.embed_dim), dtype=np.float32)
        pretrained_mask = flat < self._pretrained_size
        dynamic_mask = flat >= self._pretrained_size
        if np.any(pretrained_mask):
            out[pretrained_mask] = self._pretrained_emb[
                flat[pretrained_mask]]
        if np.any(dynamic_mask):
            dynamic_ids = flat[dynamic_mask] - self._pretrained_size
            valid_dyn = dynamic_ids < self._dynamic_size
            if np.any(valid_dyn):
                out[dynamic_mask][valid_dyn] = self._dynamic_emb[
                    dynamic_ids[valid_dyn]]
            if np.any(~valid_dyn):
                out[dynamic_mask][~valid_dyn] = self._pretrained_emb[
                    np.minimum(flat[dynamic_mask][~valid_dyn],
                                self._pretrained_size - 1)]
        if out.shape[0] == 1:
            return out[0]
        return out

    def embed_batch(self, token_ids: List[List[int]]) -> np.ndarray:
        max_len = max(len(seq) for seq in token_ids)
        batch = np.zeros((len(token_ids), max_len, self.embed_dim),
                          dtype=np.float32)
        for i, seq in enumerate(token_ids):
            if seq:
                embs = self.embed(np.array(seq))
                batch[i, :len(seq)] = embs
        return batch

    def pretrained_matrix(self) -> np.ndarray:
        return self._pretrained_emb.copy()

    def dynamic_matrix(self) -> np.ndarray:
        return self._dynamic_emb.copy()

    def full_matrix(self) -> np.ndarray:
        return np.vstack([self._pretrained_emb, self._dynamic_emb])

    def apply_ema(self, new_pretrained: Optional[np.ndarray] = None,
                   new_dynamic: Optional[np.ndarray] = None):
        with self._lock:
            if new_pretrained is not None:
                new = np.asarray(new_pretrained, dtype=np.float32)
                if new.shape == self._pretrained_emb.shape:
                    self._pretrained_emb = (
                        self.ema_pretrained * self._pretrained_emb +
                        (1.0 - self.ema_pretrained) * new)
            if new_dynamic is not None:
                new = np.asarray(new_dynamic, dtype=np.float32)
                if new.shape == self._dynamic_emb.shape:
                    self._dynamic_emb = (
                        self.ema_dynamic * self._dynamic_emb +
                        (1.0 - self.ema_dynamic) * new)

    def incremental_update(self, token_id: int, embedding: np.ndarray,
                            threshold: float = 0.01):
        emb = np.asarray(embedding, dtype=np.float32).flatten()
        if emb.shape[0] != self.embed_dim:
            return
        with self._lock:
            if token_id < self._pretrained_size:
                delta = emb - self._pretrained_emb[token_id]
                if np.linalg.norm(delta) > threshold:
                    self._pretrained_emb[token_id] += delta * 0.05
            else:
                dyn_id = token_id - self._pretrained_size
                if 0 <= dyn_id < self._dynamic_size:
                    delta = emb - self._dynamic_emb[dyn_id]
                    if np.linalg.norm(delta) > threshold:
                        self._dynamic_emb[dyn_id] += delta * 0.1

    def save(self, name: str = "aligned_embed"):
        pretrained_path = os.path.join(_get_aligned_data_dir(), f"{name}_pretrained.npy")
        dynamic_path = os.path.join(_get_aligned_data_dir(), f"{name}_dynamic.npy")
        config_path = os.path.join(_get_aligned_data_dir(), f"{name}_config.json")
        with self._lock:
            np.save(pretrained_path, self._pretrained_emb)
            if self._dynamic_size > 0:
                np.save(dynamic_path, self._dynamic_emb)
            config = {
                "pretrained_size": self._pretrained_size,
                "dynamic_size": self._dynamic_size,
                "embed_dim": self.embed_dim,
                "max_dynamic": self.max_dynamic,
                "ema_pretrained": self.ema_pretrained,
                "ema_dynamic": self.ema_dynamic,
            }
        with open(config_path, "w") as f:
            json.dump(config, f)

    @classmethod
    def load(cls, name: str = "aligned_embed",
              pretrained_embeddings: Optional[np.ndarray] = None):
        config_path = os.path.join(_get_aligned_data_dir(), f"{name}_config.json")
        pretrained_path = os.path.join(_get_aligned_data_dir(),
                                        f"{name}_pretrained.npy")
        dynamic_path = os.path.join(_get_aligned_data_dir(),
                                     f"{name}_dynamic.npy")
        if not os.path.exists(config_path):
            if pretrained_embeddings is not None:
                return cls(pretrained_embeddings)
            raise FileNotFoundError(f"No saved config at {config_path}")

        with open(config_path, "r") as f:
            config = json.load(f)
        if pretrained_embeddings is not None:
            pretrained = np.asarray(pretrained_embeddings, dtype=np.float32)
        elif os.path.exists(pretrained_path):
            pretrained = np.load(pretrained_path)
        else:
            pretrained = np.zeros((config["pretrained_size"],
                                    config["embed_dim"]), dtype=np.float32)

        inst = cls(
            pretrained_embeddings=pretrained,
            embed_dim=config["embed_dim"],
            max_dynamic=config["max_dynamic"],
            ema_pretrained=config.get("ema_pretrained", EMA_PRETRAINED_ALPHA),
            ema_dynamic=config.get("ema_dynamic", EMA_DYNAMIC_ALPHA),
        )
        if config["dynamic_size"] > 0 and os.path.exists(dynamic_path):
            dyn = np.load(dynamic_path)
            if dyn.shape[0] > 0:
                inst._dynamic_emb = dyn.astype(np.float32)
                inst._dynamic_size = dyn.shape[0]
        return inst

    def cosine_similarity(self, query_vec: np.ndarray,
                           segment: EmbedSegment = EmbedSegment.PRETRAINED,
                           top_k: int = 10) -> List[Tuple[int, float]]:
        query = np.asarray(query_vec, dtype=np.float32).flatten()
        query_norm = np.linalg.norm(query)
        if query_norm < 1e-8:
            return []
        query = query / query_norm
        matrix = (self._pretrained_emb if segment == EmbedSegment.PRETRAINED
                   else self._dynamic_emb)
        if matrix.size == 0:
            return []
        norms = np.linalg.norm(matrix, axis=1) + 1e-8
        sims = np.dot(matrix, query) / norms
        indices = np.argsort(-sims)[:top_k]
        offset = 0 if segment == EmbedSegment.PRETRAINED else self._pretrained_size
        return [(int(idx) + offset, float(sims[idx])) for idx in indices]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            pt_norm = float(np.linalg.norm(self._pretrained_emb))
            dy_norm = float(np.linalg.norm(self._dynamic_emb)) if self._dynamic_size > 0 else 0.0
            return {
                "pretrained_size": self._pretrained_size,
                "dynamic_size": self._dynamic_size,
                "total_size": self.total_size,
                "embed_dim": self.embed_dim,
                "max_dynamic": self.max_dynamic,
                "pretrained_norm": round(pt_norm, 2),
                "dynamic_norm": round(dy_norm, 2),
                "ema_pretrained": self.ema_pretrained,
                "ema_dynamic": self.ema_dynamic,
            }


class RealTimeVocabIntegrator(ToolBase):
    def __init__(self, vocab_manager: Any,
                 aligned_embedding: AlignedEmbeddingLayer,
                 weight_manager: Optional[Any] = None,
                 oov_threshold: int = OOV_FREQ_THRESHOLD):
        self.vocab = vocab_manager
        self.embed = aligned_embedding
        self.wm = weight_manager
        self.oov_threshold = oov_threshold

        self._oov_queue: Dict[str, OOVEntry] = {}
        self._pipeline_errors: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._stats: Dict[str, int] = defaultdict(int)
        self._events: deque = deque(maxlen=200)

    def process_text(self, text: str,
                      auto_add: bool = True,
                      confirmation_fn: Optional[Callable[[str], bool]] = None
                      ) -> Dict[str, Any]:
        tokens = self._tokenize(text)
        result = {"tokens": tokens, "oov_detected": [], "added": [],
                   "encode_result": [], "embedding_snapshot": None}
        oov_found = []
        with self._lock:
            for token in tokens:
                token_lower = token.lower().strip()
                if not token_lower:
                    continue
                sys_id = self.vocab.encode(token_lower)
                if sys_id == self.vocab.encode("<UNK>"):
                    if token_lower not in self._oov_queue:
                        self._oov_queue[token_lower] = OOVEntry(word=token_lower)
                    self._oov_queue[token_lower].bump(ctx=tokens)
                    oov_found.append(token_lower)
                    self._stats["oov_total"] += 1

            if oov_found and auto_add:
                for word in oov_found[:10]:
                    entry = self._oov_queue.get(word)
                    if entry and entry.count >= self.oov_threshold:
                        if confirmation_fn is None or confirmation_fn(word):
                            added = self._add_word_to_vocab(word, entry)
                            if added is not None:
                                result["added"].append(added)

            result["encode_result"] = [self.vocab.encode(t.lower().strip())
                                        for t in tokens if t.strip()]
            result["oov_detected"] = list(set(oov_found))
            result["embedding_snapshot"] = {
                "total_vocab": self.embed.total_size,
                "dynamic_count": self.embed.dynamic_size,
            }
        return result

    def _tokenize(self, text: str) -> List[str]:
        tokens = []
        for seg in re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+|[0-9]+', text):
            if re.match(r'[\u4e00-\u9fff]', seg):
                for ch in seg:
                    tokens.append(ch)
            else:
                tokens.append(seg)
        return tokens

    def _add_word_to_vocab(self, word: str,
                            entry: Optional[OOVEntry] = None) -> Optional[Dict[str, Any]]:
        existing_id = self.vocab.encode(word)
        if existing_id != self.vocab.encode("<UNK>"):
            return {"word": word, "system_id": existing_id, "method": "already_present"}

        init_vec, method, source = self._compute_init_embedding(word, entry)

        try:
            sys_id = self.vocab.dynamic_extend(word, embedding=init_vec)
        except Exception as e:
            self._pipeline_errors.append({
                "word": word, "error": str(e),
                "timestamp": time.time()})
            return None

        try:
            self.embed.expand(init_vec.reshape(1, -1))
        except RuntimeError as e:
            self._pipeline_errors.append({
                "word": word, "error": str(e),
                "timestamp": time.time()})
            return None

        if self.wm is not None:
            try:
                combined = self.embed.full_matrix()
                self.wm.save(f"embed_v{time.time():.0f}", combined)
            except Exception as e:
                _logger.warning("_add_word_to_vocab 操作失败: %s", e)

        cos_sim = 0.0
        if method == "pretrained_similar":
            src_vec = self.vocab.get_embedding(source)
            if src_vec is not None:
                cos_sim = float(np.dot(init_vec, src_vec) / max(
                    1e-8, np.linalg.norm(init_vec) * np.linalg.norm(src_vec)))

        event = VocabUpdateEvent(
            word=word, system_id=sys_id, init_method=method,
            init_source=source, cos_sim_to_source=cos_sim)
        self._events.append(event)
        self._stats["words_added"] += 1

        if word in self._oov_queue:
            del self._oov_queue[word]

        return {
            "word": word,
            "system_id": sys_id,
            "embed_offset": sys_id,
            "method": method,
            "source": source,
            "cos_sim": round(cos_sim, 4),
            "total_vocab": self.embed.total_size,
            "dynamic_count": self.embed.dynamic_size,
        }

    def _compute_init_embedding(self, word: str,
                                 entry: Optional[OOVEntry] = None
                                 ) -> Tuple[np.ndarray, str, str]:
        candidates = self.vocab.nearest(word, top_k=5)
        if candidates:
            best_word, best_sim = candidates[0]
            best_emb = self.vocab.get_embedding(best_word)
            if best_emb is not None and best_sim > 0.3:
                noise = np.random.randn(self.embed.embed_dim).astype(
                    np.float32) * EMBED_INIT_NOISE
                vec = best_emb + noise
                return vec, "pretrained_similar", best_word

        unk_emb = self.vocab.get_embedding("<UNK>")
        if unk_emb is not None:
            noise = np.random.randn(self.embed.embed_dim).astype(
                np.float32) * EMBED_INIT_NOISE
            return unk_emb + noise, "unk_fallback", "<UNK>"

        vec = np.random.randn(self.embed.embed_dim).astype(
            np.float32) * 0.02
        return vec, "random_init", "none"

    def force_add(self, word: str) -> Dict[str, Any]:
        entry = self._oov_queue.get(word)
        added = self._add_word_to_vocab(word, entry)
        if added is None:
            tid = self.vocab.encode(word)
            if tid != self.vocab.encode("<UNK>"):
                return {"word": word, "system_id": tid, "method": "already_present"}
            return {"word": word, "error": "add_failed"}
        return added

    def step_ema_sync(self):
        if self.wm is None:
            return
        try:
            current = self.embed.full_matrix()
            self.wm.save("embed_latest", current)
        except Exception as e:
            _logger.warning("step_ema_sync 操作失败: %s", e)

    def save_checkpoint(self, label: str = ""):
        tag = label or f"t{time.time():.0f}"
        self.embed.save(f"aligned_embed_{tag}")
        if self.wm is not None:
            try:
                self.wm.save(f"embed_checkpoint_{tag}",
                              self.embed.full_matrix())
            except Exception as e:
                logger.warning("Checkpoint weight save failed: %s", e)

    def rebuild_from_checkpoint(self, name: str = "aligned_embed") -> bool:
        try:
            loaded = AlignedEmbeddingLayer.load(name)
            if loaded.pretrained_size == self.embed.pretrained_size:
                with self._lock:
                    self.embed._pretrained_emb = loaded._pretrained_emb
                    self.embed._dynamic_emb = loaded._dynamic_emb
                    self.embed._dynamic_size = loaded._dynamic_size
                return True
        except Exception as e:
            logger.warning("Rebuild failed: %s", e)
        return False

    def get_oov_queue(self) -> List[Dict[str, Any]]:
        with self._lock:
            entries = sorted(
                self._oov_queue.values(),
                key=lambda e: (-e.count, -e.last_seen))
        return [{"word": e.word, "count": e.count,
                  "first_seen": e.first_seen,
                  "last_seen": e.last_seen} for e in entries[:20]]

    def most_similar_dynamic(self, word: str,
                               top_k: int = 5) -> List[Tuple[str, float]]:
        emb_vec = self.vocab.get_embedding(word)
        if emb_vec is None:
            return []
        sims = self.embed.cosine_similarity(
            emb_vec, segment=EmbedSegment.DYNAMIC, top_k=top_k)
        results = []
        for tid, sim in sims:
            w = self.vocab.decode(tid)
            results.append((w, sim))
        return results

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "words_added": self._stats["words_added"],
                "oov_total": self._stats["oov_total"],
                "oov_queue_size": len(self._oov_queue),
                "pipeline_errors": len(self._pipeline_errors),
                "total_vocab": self.embed.total_size,
                "pretrained_size": self.embed.pretrained_size,
                "dynamic_size": self.embed.dynamic_size,
                "max_dynamic": self.embed.max_dynamic,
            }


def demo_aligned_vocab():
    print("""
╔══════════════════════════════════════════════════════╗
║   🔄 实时词汇对齐 + 嵌入层动态扩展 Demo               ║
║                                                      ║
║   ① AlignedEmbeddingLayer: 双段嵌入(预训练+动态)      ║
║   ② EMA: 预训练α=0.95 动态α=0.70 分离叠加           ║
║   ③ RealTimeVocabIntegrator: OOV检测+自动添加         ║
║   ④ 新词初始化: 相似词继承+cosine校验                  ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① AlignedEmbeddingLayer: 构建双段嵌入")

    dim = 32
    pretrained = np.random.randn(50, dim).astype(np.float32) * 0.1
    ae = AlignedEmbeddingLayer(pretrained, embed_dim=dim, max_dynamic=200)
    print(f"  预训练: {ae.pretrained_size} tokens × {ae.embed_dim}d")
    print(f"  总大小: {ae.total_size}")

    vec = ae.embed(0)
    check_shape = vec.shape == (dim,)
    print(f"  embed(id=0) shape={vec.shape} ✅" if check_shape else f"  ❌ shape={vec.shape}")

    batch_embs = ae.embed_batch([[0, 1, 2], [3, 4]])
    print(f"  batch [2 seqs]: {batch_embs.shape}")

    section("② 动态扩展 + 分离EMA")

    new_vecs = np.random.randn(5, dim).astype(np.float32) * 0.08
    offset = ae.expand(new_vecs)
    print(f"  扩展 +5 tokens → offset={offset} total={ae.total_size}")

    dyn_id = offset + 2
    dyn_vec = ae.embed(dyn_id)
    print(f"  embed(dynamic_id={dyn_id}) norm={np.linalg.norm(dyn_vec):.4f}")

    perturbed = pretrained.copy()
    perturbed[0] += np.random.randn(dim).astype(np.float32) * 0.003
    ae.apply_ema(new_pretrained=perturbed)
    diff = float(np.linalg.norm(ae._pretrained_emb[0] - pretrained[0]))
    print(f"  EMA后 shift: {diff:.6f} (α={ae.ema_pretrained})")

    section("③ 相似度检索")

    sims = ae.cosine_similarity(pretrained[3], top_k=3)
    print(f"  top-3 similar to token[3]: {[(tid, round(s,4)) for tid,s in sims]}")

    section("④ RealTimeVocabIntegrator: 完整对接")


    uvm = UnifiedVocabularyManager(max_vocab=200, embed_dim=dim)
    uvm.merge_from_extracted(
        ["transformer", "attention", "neural", "network", "deep",
         "learning", "machine", "language", "model", "training",
         "梯度", "优化", "损失", "函数", "参数"],
        source="base-model",
        embeddings=np.random.randn(15, dim).astype(np.float32) * 0.1)

    ae2 = AlignedEmbeddingLayer(
        np.random.randn(uvm.get_stats()["vocab_size"], dim).astype(
            np.float32) * 0.1,
        embed_dim=dim, max_dynamic=100)

    integrator = RealTimeVocabIntegrator(uvm, ae2, oov_threshold=2)

    text1 = "transformer 的 attention 机制很强大"
    r1 = integrator.process_text(text1, auto_add=True)
    print(f"  \"{text1}\"")
    print(f"    分词: {r1['tokens']}")
    print(f"    未登录: {r1['oov_detected']}")

    text2 = "我们要训练一个 neural network 使用 machine learning"
    r2 = integrator.process_text(text2, auto_add=True)
    print(f"  \"{text2}\"")
    print(f"    OOV: {r2['oov_detected']}")
    print(f"    已添加入嵌入层: 词表={r2['embedding_snapshot']['total_vocab']}")

    text3 = "transformer attention transformer attention transformer"
    r3 = integrator.process_text(text3, auto_add=True)
    print(f"  \"{text3}\" → OOV={r3['oov_detected']}")

    section("⑤ 手动强制添加新词")

    added = integrator.force_add("正则化")
    print(f"  force_add('正则化'): {added}")

    ad2 = integrator.force_add("注意力")
    print(f"  force_add('注意力'): {ad2}")

    section("⑥ 序列化 + 检查点")

    integrator.save_checkpoint("demo")
    ae2.save("demo_test")

    loaded = AlignedEmbeddingLayer.load("demo_test")
    print(f"  加载检查点: pretrained={loaded.pretrained_size} "
          f"dynamic={loaded.dynamic_size} total={loaded.total_size}")

    section("⑦ OOV 队列统计")

    q = integrator.get_oov_queue()
    print(f"  OOV队列: {len(q)} 个待添加词汇")
    for item in q[:5]:
        print(f"    {item['word']:15s} count={item['count']:3d}")

    stats = integrator.get_stats()
    print(f"\n  Integrator: 已添加{stats['words_added']}词 "
          f"OOV累计{stats['oov_total']} 队列{stats['oov_queue_size']}")
    print(f"  嵌入层: pretrained={stats['pretrained_size']} "
          f"dynamic={stats['dynamic_size']} max={stats['max_dynamic']}")

    embed_stats = ae2.get_stats()
    print(f"  嵌入快照: {embed_stats}")

    print("\n✅ 实时词汇对齐 + 嵌入扩展 Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_aligned_vocab()
