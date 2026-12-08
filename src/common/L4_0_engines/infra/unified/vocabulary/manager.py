from __future__ import annotations
from common.L3_0_base import BaseModule

import difflib
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._types import LicenseTier, ModelMeta, SoftLabelBatch, VocabConflictResolution
from ._utils import (
    DEFAULT_MAX_VOCAB,
    DYNAMIC_EXTEND_LIMIT,
    EMBED_DIM,
    MERGE_CONFLICT_THRESHOLD,
    SIMILARITY_THRESHOLD,
    __getattr__,
    _init_vocab_paths,
    logger,
)


class UnifiedVocabularyManager(BaseModule):
    def __init__(self, max_vocab: int = DEFAULT_MAX_VOCAB,
                 embed_dim: int = EMBED_DIM,
                 liquid_oov: bool = False):
        """liquid_oov: [P439 O1 双路] OOV 推断走液态生成兜底（默认关，零回归）；
        开启后 _infer_embedding 的"相似词均值+随机噪声"升级为"邻域种子+液态语境调制"。"""
        self.max_vocab = max_vocab
        self.embed_dim = embed_dim
        self.liquid_oov = bool(liquid_oov)
        self._liquid_oov_gen = None
        self._id_to_token: Dict[int, str] = {}
        self._token_to_id: Dict[str, int] = {}
        self._embeddings: Dict[int, np.ndarray] = {}
        self._next_id: int = 0
        self._sources: Dict[str, str] = {}
        self._lock = threading.RLock()

        self._init_specials()
        self._load_default_vocab()

    def _init_specials(self):
        for token in ["<PAD>", "<UNK>", "<CLS>", "<SEP>", "<MASK>",
                        "<SOS>", "<EOS>", "<NULL>"]:
            self._register_token(token, np.random.randn(self.embed_dim).astype(
                np.float32) * 0.02, "builtin")

    def _register_token(self, token: str, embedding: np.ndarray,
                         source: str) -> int:
        token_id = self._next_id
        self._id_to_token[token_id] = token
        self._token_to_id[token] = token_id
        self._embeddings[token_id] = embedding.astype(np.float32)
        self._sources[token_id] = source
        self._next_id += 1
        return token_id

    def _load_default_vocab(self):
        from ._utils import _VOCAB_DATA_DIR, _init_vocab_paths
        _init_vocab_paths()
        vocab_path = os.path.join(os.path.dirname(_VOCAB_DATA_DIR or ""),
                                   "knowledge", "vocabulary.json")
        if os.path.exists(vocab_path):
            try:
                with open(vocab_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for token, sid in data.items():
                    if token in self._token_to_id:
                        continue
                    if len(self._id_to_token) >= self.max_vocab:
                        break
                    emb = np.random.randn(self.embed_dim).astype(
                        np.float32) * 0.02
                    self._register_token(token, emb, "default_vocab")
            except Exception as e:
                logger.debug("Skip default vocab: %s", e)

    def merge_from_extracted(self, token_list: List[str],
                              source: str,
                              embeddings: Optional[np.ndarray] = None,
                              resolution: VocabConflictResolution =
                              VocabConflictResolution.MERGE_EMBEDDINGS
                              ) -> Dict[str, int]:
        stats = {"added": 0, "conflict": 0, "merged": 0, "skipped": 0}
        with self._lock:
            for idx, token in enumerate(token_list):
                if len(self._id_to_token) >= self.max_vocab:
                    stats["skipped"] += len(token_list) - idx
                    break
                if token in self._token_to_id:
                    stats["conflict"] += 1
                    if resolution == VocabConflictResolution.MERGE_EMBEDDINGS:
                        existing_id = self._token_to_id[token]
                        if embeddings is not None and idx < embeddings.shape[0]:
                            old_emb = self._embeddings[existing_id]
                            new_emb = embeddings[idx].astype(np.float32)
                            sim = float(np.dot(old_emb, new_emb) / max(
                                1e-8, np.linalg.norm(old_emb) * np.linalg.norm(new_emb)))
                            if sim > MERGE_CONFLICT_THRESHOLD:
                                self._embeddings[existing_id] = (
                                    0.6 * old_emb + 0.4 * new_emb)
                                stats["merged"] += 1
                    elif resolution == VocabConflictResolution.OVERWRITE:
                        existing_id = self._token_to_id[token]
                        if embeddings is not None and idx < embeddings.shape[0]:
                            self._embeddings[existing_id] = embeddings[
                                idx].astype(np.float32)
                    continue
                emb = (embeddings[idx].astype(np.float32) if embeddings is not None
                       and idx < embeddings.shape[0]
                       else np.random.randn(self.embed_dim).astype(np.float32) * 0.02)
                self._register_token(token, emb, source)
                stats["added"] += 1
        return stats

    def dynamic_extend(self, token: str,
                        embedding: Optional[np.ndarray] = None) -> int:
        with self._lock:
            if token in self._token_to_id:
                return self._token_to_id[token]
            if len(self._id_to_token) >= self.max_vocab + DYNAMIC_EXTEND_LIMIT:
                return self._token_to_id.get("<UNK>", 1)
            if embedding is None:
                embedding = self._infer_embedding(token)
            return self._register_token(token, embedding, "dynamic")

    def _infer_embedding(self, token: str) -> np.ndarray:
        candidates: List[Tuple[float, np.ndarray]] = []
        t_lower = token.lower()
        for tid, tok in self._id_to_token.items():
            if tid < 8:
                continue
            score = difflib.SequenceMatcher(None, t_lower, tok.lower()).ratio()
            if score > SIMILARITY_THRESHOLD:
                candidates.append((score, self._embeddings[tid]))
        if candidates:
            candidates.sort(key=lambda x: -x[0])
            weights = np.array([c[0] for c in candidates[:3]])
            weights = weights / weights.sum()
            result = np.zeros(self.embed_dim, dtype=np.float32)
            for i, (w, emb) in enumerate(zip(weights, [c[1] for c in candidates[:3]])):
                result += w * emb
            # [P439 O1 双路] 液态生成兜底：邻域语义种子 + 语境调制（替代纯随机噪声）
            vec = self._liquid_oov_route(token, result)
            if vec is not None:
                return vec
            return result + np.random.randn(self.embed_dim).astype(np.float32) * 0.01
        vec = self._liquid_oov_route(token, None)
        if vec is not None:
            return vec
        return np.random.randn(self.embed_dim).astype(np.float32) * 0.02

    def _liquid_oov_route(self, token: str,
                          seed: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """[P439 O1] 推理期液态 OOV 生成兜底（liquid_oov=True 且生成器可用时）

        函数内延迟导入 LiquidOovGenerator（L4_0→L4_1 不构成静态环）；
        返回 None 表示不可用，调用方回退原随机噪声逻辑（零回归）。
        """
        if not self.liquid_oov:
            return None
        try:
            if self._liquid_oov_gen is None:
                from common.L4_1_models.liquid.oov_generator import (
                    LiquidOovGenerator)
                self._liquid_oov_gen = LiquidOovGenerator(
                    embed_dim=self.embed_dim, config_name="model_liquid_oov")
            if seed is None:
                unk = self._embeddings.get(self._token_to_id.get("<UNK>"))
                seed = unk if unk is not None else np.zeros(
                    self.embed_dim, dtype=np.float32)
            # 邻域相似词加权均值（_infer_embedding 的 result）作为语义种子，
            # 液态语境调制替代纯随机噪声 —— OOV 向量落在语义邻域（P435 方向）
            import torch
            vec = self._liquid_oov_gen.resolve(
                token, lookup=self.get_embedding, context=None,
                seed=torch.as_tensor(seed, dtype=torch.float32))
            if vec is not None:
                return vec.numpy().astype(np.float32)
        except Exception as e:  # noqa: BLE001
            logger.warning("液态 OOV 生成不可用: %s", e)
        return None

    def encode(self, token: str) -> int:
        return self._token_to_id.get(token, self._token_to_id.get("<UNK>", 1))

    def decode(self, token_id: int) -> str:
        return self._id_to_token.get(token_id, "<UNK>")

    def get_embedding(self, token_or_id: Any) -> Optional[np.ndarray]:
        if isinstance(token_or_id, str):
            tid = self._token_to_id.get(token_or_id)
        else:
            tid = token_or_id
        if tid is None or tid not in self._embeddings:
            return None
        return self._embeddings[tid]

    def encode_batch(self, tokens: List[str]) -> List[int]:
        return [self.encode(t) for t in tokens]

    def decode_batch(self, token_ids: List[int]) -> List[str]:
        return [self.decode(tid) for tid in token_ids]

    def embedding_matrix(self) -> np.ndarray:
        with self._lock:
            size = len(self._id_to_token)
            matrix = np.zeros((size, self.embed_dim), dtype=np.float32)
            for tid, emb in self._embeddings.items():
                if tid < size:
                    matrix[tid] = emb
        return matrix

    def similarity(self, token_a: str, token_b: str) -> float:
        emb_a = self.get_embedding(token_a)
        emb_b = self.get_embedding(token_b)
        if emb_a is None or emb_b is None:
            return 0.0
        return float(np.dot(emb_a, emb_b) / max(
            1e-8, np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))

    def nearest(self, token: str, top_k: int = 10) -> List[Tuple[str, float]]:
        emb = self.get_embedding(token)
        if emb is None:
            return []
        results: List[Tuple[float, str]] = []
        with self._lock:
            for tid, other in self._embeddings.items():
                if self._id_to_token.get(tid) == token:
                    continue
                sim = float(np.dot(emb, other) / max(
                    1e-8, np.linalg.norm(emb) * np.linalg.norm(other)))
                results.append((sim, self._id_to_token[tid]))
        results.sort(key=lambda x: -x[0])
        return [(token, sim) for sim, token in results[:top_k]]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "vocab_size": len(self._id_to_token),
                "max_vocab": self.max_vocab,
                "embed_dim": self.embed_dim,
                "special_tokens": len([t for t in self._token_to_id
                                        if t.startswith("<") and t.endswith(">")]),
                "sources": len(set(self._sources.values())),
            }

    def save(self, path: Optional[str] = None):
        save_path = path or os.path.join(VOCAB_DATA_DIR, "unified_vocab.json")
        with self._lock:
            data = {
                "config": {"max_vocab": self.max_vocab,
                            "embed_dim": self.embed_dim},
                "tokens": {tid: token for tid, token in self._id_to_token.items()},
                "embeddings": {str(tid): emb.tolist()
                                for tid, emb in self._embeddings.items()},
                "sources": {str(tid): src for tid, src in self._sources.items()},
                "next_id": self._next_id,
            }
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except Exception as e:
            logger.warning("Failed to save vocab: %s", e)

    def load(self, path: Optional[str] = None):
        load_path = path or os.path.join(VOCAB_DATA_DIR, "unified_vocab.json")
        if not os.path.exists(load_path):
            return False
        try:
            with open(load_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            with self._lock:
                self.max_vocab = data["config"].get("max_vocab", self.max_vocab)
                self.embed_dim = data["config"].get("embed_dim", self.embed_dim)
                self._id_to_token = {int(k): v for k, v in data["tokens"].items()}
                self._token_to_id = {v: k for k, v in self._id_to_token.items()}
                self._embeddings = {
                    int(k): np.array(v, dtype=np.float32)
                    for k, v in data["embeddings"].items()}
                self._sources = {int(k): v for k, v in data["sources"].items()}
                self._next_id = data.get("next_id", len(self._id_to_token))
            return True
        except Exception as e:
            logger.warning("Failed to load vocab: %s", e)
            return False


class OfflineDistiller(BaseModule):
    def __init__(self, vocab_manager: UnifiedVocabularyManager,
                 temperature: float = 4.0, alpha: float = 0.7):
        self.vocab = vocab_manager
        self.temperature = temperature
        self.alpha = alpha
        self._batches: Dict[str, SoftLabelBatch] = {}
        self._teacher_fn: Optional[Any] = None
        self._lock = threading.RLock()

    def set_teacher(self, teacher_fn):
        self._teacher_fn = teacher_fn

    def generate_soft_labels(self, tokens: List[str],
                              source_model: str,
                              confidence: float = 0.8) -> Optional[SoftLabelBatch]:
        token_ids = self.vocab.encode_batch(tokens)
        if self._teacher_fn is None:
            return None
        try:
            teacher_logits = self._teacher_fn(token_ids)
            soft = self._soften(np.asarray(teacher_logits, dtype=np.float32))
        except Exception as e:
            logger.warning("generate_soft_labels 执行失败: %s", e)
            probs = np.ones((len(token_ids), self.vocab.embed_dim),
                              dtype=np.float32) / self.vocab.embed_dim
            soft = probs
        batch_id = hashlib.sha256(
            f"{source_model}_{time.time()}_{len(tokens)}".encode()).hexdigest()[:16]
        batch = SoftLabelBatch(
            batch_id=batch_id, source_model=source_model,
            token_ids=token_ids, soft_labels=soft,
            temperature=self.temperature, confidence=confidence,
            token_count=len(token_ids),
        )
        with self._lock:
            self._batches[batch_id] = batch
        self._save_batch(batch)
        return batch

    def _soften(self, logits: np.ndarray) -> np.ndarray:
        x = logits.astype(np.float64)
        x = x - np.max(x, axis=-1, keepdims=True)
        x = x / max(0.1, self.temperature)
        e_x = np.exp(x)
        return (e_x / (e_x.sum(axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    def _save_batch(self, batch: SoftLabelBatch):
        path = os.path.join(SOFT_LABELS_DIR, f"{batch.batch_id}.npz")
        try:
            np.savez_compressed(
                path,
                token_ids=np.array(batch.token_ids, dtype=np.int32),
                soft_labels=batch.soft_labels,
                temperature=batch.temperature,
                confidence=batch.confidence,
            )
            meta_path = path.replace(".npz", ".json")
            with open(meta_path, "w") as f:
                json.dump({
                    "batch_id": batch.batch_id,
                    "source_model": batch.source_model,
                    "token_count": batch.token_count,
                    "temperature": batch.temperature,
                    "confidence": batch.confidence,
                    "timestamp": batch.timestamp,
                }, f)
        except Exception as e:
            logger.warning("Failed to save soft labels: %s", e)

    def load_batch(self, batch_id: str) -> Optional[SoftLabelBatch]:
        path = os.path.join(SOFT_LABELS_DIR, f"{batch_id}.npz")
        if not os.path.exists(path):
            return None
        try:
            data = np.load(path)
            batch = SoftLabelBatch(
                batch_id=batch_id,
                source_model="unknown",
                token_ids=data["token_ids"].tolist(),
                soft_labels=data["soft_labels"],
                temperature=float(data["temperature"]),
                confidence=float(data["confidence"]),
                token_count=int(len(data["token_ids"])),
            )
            meta_path = path.replace(".npz", ".json")
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                batch.source_model = meta.get("source_model", "unknown")
            return batch
        except Exception as e:
            logger.warning("Failed to load batch: %s", e)
            return None

    def load_batches_by_model(self, model_id: str) -> List[SoftLabelBatch]:
        batches: List[SoftLabelBatch] = []
        for fname in os.listdir(SOFT_LABELS_DIR):
            if fname.endswith(".json"):
                try:
                    with open(os.path.join(SOFT_LABELS_DIR, fname), "r") as f:
                        meta = json.load(f)
                    if meta.get("source_model") == model_id:
                        bid = meta["batch_id"]
                        batch = self.load_batch(bid)
                        if batch:
                            batches.append(batch)
                except Exception as e:
                    logger.warning("load_batches_by_model 执行失败: %s", e)
        return batches

    def compute_kl_loss(self, student_logits: np.ndarray,
                         batch: SoftLabelBatch) -> float:
        student_probs = self._soften(student_logits)
        teacher = batch.soft_labels
        min_len = min(len(student_probs), len(teacher))
        kl = 0.0
        for i in range(min_len):
            for j in range(min(student_probs.shape[1],
                                teacher.shape[1])):
                if teacher[i, j] > 1e-8:
                    kl += teacher[i, j] * np.log(teacher[i, j] / max(
                        1e-8, student_probs[i, j]))
        return float(kl / max(1, min_len))

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "batches_generated": len(self._batches),
                "temperature": self.temperature,
                "soft_labels_dir": SOFT_LABELS_DIR,
            }


class VocabManagerModelRegistry(BaseModule):
    def __init__(self):
        self._models: OrderedDict[str, ModelMeta] = OrderedDict()
        self._lock = threading.RLock()
        self._load()

    def _load(self):
        if os.path.exists(MODEL_REGISTRY_PATH):
            try:
                with open(MODEL_REGISTRY_PATH, "r") as f:
                    data = json.load(f)
                for mid, entry in data.items():
                    meta = ModelMeta(
                        model_id=mid,
                        source=entry["source"],
                        name=entry["name"],
                        license_tier=LicenseTier(entry.get("license_tier", "unknown")),
                        language=entry.get("language", "unknown"),
                        vocab_size=entry["vocab_size"],
                        embed_dim=entry.get("embed_dim", 0),
                        weight_count=entry["weight_count"],
                        weight_size_mb=entry.get("weight_size_mb", 0.0),
                        weight_mean=entry.get("weight_mean", 0.0),
                        weight_std=entry.get("weight_std", 0.0),
                        extraction_date=entry.get("extraction_date", time.time()),
                        manifest_path=entry.get("manifest_path", ""),
                        tags=entry.get("tags", []),
                    )
                    self._models[mid] = meta
            except Exception as e:
                logger.debug("Skip model registry load: %s", e)

    def _save(self):
        try:
            data = {}
            for mid, meta in self._models.items():
                data[mid] = {
                    "model_id": mid,
                    "source": meta.source,
                    "name": meta.name,
                    "license_tier": meta.license_tier.value,
                    "language": meta.language,
                    "vocab_size": meta.vocab_size,
                    "embed_dim": meta.embed_dim,
                    "weight_count": meta.weight_count,
                    "weight_size_mb": meta.weight_size_mb,
                    "weight_mean": meta.weight_mean,
                    "weight_std": meta.weight_std,
                    "extraction_date": meta.extraction_date,
                    "manifest_path": meta.manifest_path,
                    "tags": meta.tags,
                }
            with open(MODEL_REGISTRY_PATH, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning("Failed to save model registry: %s", e)

    def register(self, source: str, name: str = "",
                  license_tier: LicenseTier = LicenseTier.UNKNOWN,
                  language: str = "unknown",
                  vocab_size: int = 0, embed_dim: int = 0,
                  weight_count: int = 0, weight_size_mb: float = 0.0,
                  weight_mean: float = 0.0, weight_std: float = 0.0,
                  manifest_path: str = "",
                  tags: Optional[List[str]] = None) -> str:
        model_id = hashlib.sha256(
            f"{source}{time.time()}".encode()).hexdigest()[:16]
        if not name:
            name = os.path.basename(source) if source else "unknown"
        meta = ModelMeta(
            model_id=model_id, source=source, name=name,
            license_tier=license_tier, language=language,
            vocab_size=vocab_size, embed_dim=embed_dim,
            weight_count=weight_count, weight_size_mb=weight_size_mb,
            weight_mean=weight_mean, weight_std=weight_std,
            manifest_path=manifest_path, tags=tags or [],
        )
        with self._lock:
            self._models[model_id] = meta
            self._save()
        return model_id

    def get_model(self, model_id: str) -> Optional[ModelMeta]:
        return self._models.get(model_id)

    def list_by_license(self, tier: LicenseTier) -> List[ModelMeta]:
        return [m for m in self._models.values() if m.license_tier == tier]

    def list_by_language(self, lang: str) -> List[ModelMeta]:
        return [m for m in self._models.values()
                if lang.lower() in m.language.lower()]

    def list_teachers(self) -> List[ModelMeta]:
        return [m for m in self._models.values()
                if m.license_tier in (LicenseTier.OPEN, LicenseTier.COMMERCIAL)]

    def select_best(self, target_language: str = "zh") -> Optional[ModelMeta]:
        candidates = [m for m in self._models.values()
                       if target_language in m.language]
        if not candidates:
            candidates = list(self._models.values())
        if not candidates:
            return None
        candidates.sort(key=lambda m: (-m.vocab_size, -m.weight_count))
        for m in candidates:
            if m.license_tier not in (LicenseTier.RESTRICTED,):
                return m
        return candidates[0]

    def remove(self, model_id: str) -> bool:
        with self._lock:
            if model_id in self._models:
                del self._models[model_id]
                self._save()
                return True
        return False

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "models_registered": len(self._models),
                "by_license": {t.value: len(self.list_by_license(t))
                                for t in LicenseTier},
                "by_language": list(set(m.language
                                         for m in self._models.values())),
                "total_vocab_size": sum(m.vocab_size
                                         for m in self._models.values()),
            }


def demo_vocab():
    print("""
╔══════════════════════════════════════════════════════╗
║   📖 统一词汇表 + 离线蒸馏 + 模型仓库 Demo             ║
║                                                      ║
║   ① UnifiedVocabularyManager: 多词表合并+动态扩展      ║
║   ② OfflineDistiller: 离线软标签生成+存储              ║
║   ③ VocabManagerModelRegistry: 模型元数据仓库          ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① UnifiedVocabularyManager: 初始化+默认词表")

    uvm = UnifiedVocabularyManager(max_vocab=2000, embed_dim=64)
    print(f"  词表大小: {len(uvm._id_to_token)}")
    print(f"  特殊token: <PAD>={uvm.encode('<PAD>')} <UNK>={uvm.encode('<UNK>')}")

    enc = uvm.encode_batch(["你好", "世界", "不存在_xyz"])
    print(f"  编码: {enc}")

    section("② 多词表合并 (BERT + LLaMA 模拟)")

    bert_tokens = ["hello", "world", "language", "model", "transformer",
                    "attention", "apple", "banana", "computer", "science"]
    bert_embs = np.random.randn(len(bert_tokens), 64).astype(np.float32) * 0.1

    stats_bert = uvm.merge_from_extracted(
        bert_tokens, source="bert-base-uncased",
        embeddings=bert_embs,
        resolution=VocabConflictResolution.KEEP_EXISTING)

    llama_tokens = ["hello", "world", "transformer", "llama", "meta",
                     "artificial", "intelligence", "deep", "learning", "science"]
    llama_embs = np.random.randn(len(llama_tokens), 64).astype(np.float32) * 0.1

    stats_llama = uvm.merge_from_extracted(
        llama_tokens, source="meta-llama",
        embeddings=llama_embs,
        resolution=VocabConflictResolution.MERGE_EMBEDDINGS)

    print(f"  BERT合并: +{stats_bert['added']} 冲突{stats_bert['conflict']}")
    print(f"  LLaMA合并: +{stats_llama['added']} 冲突{stats_llama['conflict']} "
          f"嵌入混合{stats_llama['merged']}")
    print(f"  合并后词表: {uvm.get_stats()['vocab_size']}")

    section("③ 动态扩展: 遇到新词自动推断嵌入")

    new_id1 = uvm.dynamic_extend("reinforcement")
    new_id2 = uvm.dynamic_extend("knowledge_distillation")
    new_id3 = uvm.dynamic_extend("graph_neural_network")

    print(f"  新词ID: reinforcement={new_id1} "
          f"knowledge_distillation={new_id2} graph_neural_network={new_id3}")

    sim = uvm.similarity("transformer", "attention")
    print(f"  sim(transformer, attention) = {sim:.4f}")

    neighbors = uvm.nearest("transformer", top_k=5)
    print(f"  transformer的近邻: {[n[0] for n in neighbors[:5]]}")

    section("④ 序列化 + 重载")

    uvm.save()
    uvm2 = UnifiedVocabularyManager(max_vocab=2000, embed_dim=64)
    loaded = uvm2.load()
    print(f"  重载成功: {loaded} | 词表={uvm2.get_stats()['vocab_size']}")

    section("⑤ OfflineDistiller: 离线软标签")

    distiller = OfflineDistiller(uvm, temperature=2.0, alpha=0.7)
    distiller.set_teacher(lambda ids: np.random.randn(len(ids), 64).astype(
        np.float32) * 0.5)

    tokens = ["transformer", "attention", "deep", "learning"]
    batch = distiller.generate_soft_labels(
        tokens, source_model="test-teacher", confidence=0.85)
    print(f"  生成批次: {batch.batch_id} token_count={batch.token_count}")

    loaded_batch = distiller.load_batch(batch.batch_id)
    print(f"  从磁盘加载: {loaded_batch is not None} "
          f"tokens={loaded_batch.token_count} "
          f"labels_shape={loaded_batch.soft_labels.shape}")

    student_logits = np.random.randn(4, 64).astype(np.float32) * 0.3
    kl = distiller.compute_kl_loss(student_logits, batch)
    print(f"  KL散度 (学生→教师): {kl:.4f}")

    stats_dist = distiller.get_stats()
    print(f"  distill stats: {stats_dist}")

    section("⑥ VocabManagerModelRegistry: 模型元数据仓库")

    registry = VocabManagerModelRegistry()

    rid1 = registry.register(
        source="bert-base-chinese", name="BERT-Chinese",
        license_tier=LicenseTier.OPEN, language="zh",
        vocab_size=21128, embed_dim=768,
        weight_count=110000000, weight_size_mb=420.0,
        weight_mean=0.0001, weight_std=0.02,
        tags=["bert", "chinese", "encoder"])

    rid2 = registry.register(
        source="meta-llama/Llama-3-8B", name="LLaMA-3-8B",
        license_tier=LicenseTier.COMMERCIAL, language="en",
        vocab_size=128000, embed_dim=4096,
        weight_count=8000000000, weight_size_mb=15000.0,
        weight_mean=0.0002, weight_std=0.015,
        tags=["llama", "decoder", "generation"])

    print(f"  注册: {rid1} (BERT-Chinese) | {rid2} (LLaMA-3-8B)")

    open_models = registry.list_by_license(LicenseTier.OPEN)
    print(f"  开源模型: {len(open_models)} 个")
    print(f"  教师模型: {len(registry.list_teachers())} 个")

    best = registry.select_best(target_language="zh")
    print(f"  最佳中文教师: {best.name if best else 'none'}")

    stats_r = registry.get_stats()
    print(f"  仓库: {stats_r['models_registered']} 个模型")

    print("\n✅ 统一词汇表 + 离线蒸馏 + 模型仓库 Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo_vocab()
