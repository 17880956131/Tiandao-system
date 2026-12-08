# -*- coding: utf-8 -*-
"""深度学习引擎 — 认知矩阵的感知特征提取与在线训练外围协处理器

核心职责：
  1. 感知特征提取 — 对图像/文本/音频进行 CNN/MLP 编码，输出特征向量
  2. 在线微调 — 基于用户反馈在线更新模型权重（小批量梯度下降）
  3. 模型注册 — 管理多个任务模型（检测/分类/嵌入），权重存储在 weights/deep/
  4. 推理缓存 — 相似输入复用推理结果，减少重复计算

架构定位：
  认知矩阵 ←→ 深度学习引擎（外围可选组件）
  深度学习引擎 输出特征向量 → 认知矩阵融合到注意力分布中
  认知矩阵 输出能量/意图 → 调节引擎的推理温度和训练学习率

与现有模块的关系：
  - IntentEmbedding: 已有意图分类头 → 本引擎补充感知级特征提取
  - VisionEncoder: 已有视觉编码器 → 本引擎提供多模态+在线训练封装
  - 四头Transformer: 已有编码能力 → 本引擎提供专用的感知前处理

模型存储：
  weights/deep/encoders/ — 感知编码器权重
  weights/deep/task_models/ — 特定任务模型权重
  weights/deep/cache/ — 推理缓存

用法:
  engine = DeepLearningEngine()
  engine.register_model("visual_encoder", VisionMLPEncoder(...))
  feats = engine.extract("visual", image_data)
  engine.online_train("visual", batch_data, lr=0.001)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR

logger = logging.getLogger("DeepLearningEngine")

WEIGHT_DIR = str(WEIGHTS_DIR / "deep")
CACHE_DIR = str(WEIGHTS_DIR / "cache")

from common.L1_0_definitions.types.modeling.deep_learning_types import (
    InferenceCache,
    TrainRecord,
)


class BaseEncoderLearning(BaseModule):
    def __init__(self, input_dim: int, output_dim: int, name: str = "encoder"):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.name = name
        self._trainable = True
        import logging
        self._log = get_logger("cognitive.encoder")

    def encode(self, data: np.ndarray) -> np.ndarray:
        self._log.warning("[BaseEncoder] encode未实现，返回零向量")
        return np.zeros(self.output_dim, dtype=np.float32)

    def train_step(self, batch_data: np.ndarray,
                    batch_labels: np.ndarray,
                    lr: float = 0.001) -> float:
        self._log.warning("[BaseEncoder] train_step未实现")
        return 0.0

    def get_params(self) -> Dict[str, np.ndarray]:
        self._log.warning("[BaseEncoder] get_params未实现")
        return {}

    def set_params(self, params: Dict[str, np.ndarray]):
        self._log.warning("[BaseEncoder] set_params未实现")

    def save(self, path: str):
        np.savez_compressed(path, **self.get_params())

    def load(self, path: str):
        if os.path.exists(path):
            data = np.load(path, allow_pickle=True)
            self.set_params(dict(data))


class VisionMLPEncoder(BaseEncoderLearning):
    """视觉MLP编码器 — 图像 → 特征向量

    架构: Flatten → Linear(relu) → Linear(relu) → Linear(output_dim)
    """

    def __init__(self, input_shape: Tuple[int, int, int] = (64, 64, 3),
                 output_dim: int = 256, hidden_dim: int = 512, name: str = "vision_mlp"):
        input_dim = input_shape[0] * input_shape[1] * input_shape[2]
        super().__init__(input_dim, output_dim, name)
        self.input_shape = input_shape
        self.hidden_dim = hidden_dim

        s1 = np.sqrt(2.0 / (input_dim + hidden_dim))
        self.W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * s1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        s2 = np.sqrt(2.0 / (hidden_dim + hidden_dim // 2))
        self.W2 = np.random.randn(hidden_dim // 2, hidden_dim).astype(np.float32) * s2
        self.b2 = np.zeros(hidden_dim // 2, dtype=np.float32)
        s3 = np.sqrt(2.0 / (hidden_dim // 2 + output_dim))
        self.W3 = np.random.randn(output_dim, hidden_dim // 2).astype(np.float32) * s3
        self.b3 = np.zeros(output_dim, dtype=np.float32)

    def encode(self, image: np.ndarray) -> np.ndarray:
        x = image.ravel().astype(np.float32)[:self.input_dim]
        if len(x) < self.input_dim:
            x = np.pad(x, (0, self.input_dim - len(x)))
        x = x / (np.max(np.abs(x)) + 1e-8)
        h1 = np.maximum(0, self.W1 @ x + self.b1)
        h2 = np.maximum(0, self.W2 @ h1 + self.b2)
        out = self.W3 @ h2 + self.b3
        out = out / (np.linalg.norm(out) + 1e-8)
        return out.astype(np.float32)

    def train_step(self, batch_images: np.ndarray,
                    batch_labels: np.ndarray,
                    lr: float = 0.001) -> float:
        batch = np.atleast_2d(batch_images).astype(np.float32)
        labels = np.atleast_2d(batch_labels).astype(np.float32)
        n = min(batch.shape[0], labels.shape[0])

        loss_total = 0.0
        for i in range(n):
            x = batch[i].ravel()[:self.input_dim]
            if len(x) < self.input_dim:
                x = np.pad(x, (0, self.input_dim - len(x)))
            x = x / (np.max(np.abs(x)) + 1e-8)
            y = labels[i].ravel()[:self.output_dim]
            if len(y) < self.output_dim:
                y = np.pad(y, (0, self.output_dim - len(y)))

            h1 = np.maximum(0, self.W1 @ x + self.b1)
            h2 = np.maximum(0, self.W2 @ h1 + self.b2)
            out = self.W3 @ h2 + self.b3

            error = out - y
            loss = float(np.mean(error ** 2))
            loss_total += loss

            dW3 = np.outer(error, h2)
            db3 = error
            dh2 = self.W3.T @ error * (h2 > 0)
            dW2 = np.outer(dh2, h1)
            db2 = dh2
            dh1 = self.W2.T @ dh2 * (h1 > 0)
            dW1 = np.outer(dh1, x)
            db1 = dh1

            self.W3 -= lr * dW3
            self.b3 -= lr * db3
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

        self._clip_norms()
        return loss_total / max(n, 1)

    def _clip_norms(self):
        for w in (self.W1, self.W2, self.W3):
            n = np.linalg.norm(w) + 1e-8
            if n > 20:
                w *= 15 / n

    def get_params(self) -> Dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2,
                "b2": self.b2, "W3": self.W3, "b3": self.b3}

    def set_params(self, params: Dict[str, np.ndarray]):
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            if k in params:
                setattr(self, k, params[k].astype(np.float32))


class TextHashEncoder(BaseEncoderLearning):
    """文本哈希编码器 — 文本 → 语义特征向量（轻量级，不依赖外部模型）

    使用多层随机哈希投影模拟。适合快速原型和系统启动阶段。
    生产环境可替换为 HermesEncoder 实例。
    """

    def __init__(self, output_dim: int = 256,
                 num_hash_tables: int = 4, name: str = "text_hash"):
        super().__init__(output_dim, output_dim, name)
        self.num_hash_tables = num_hash_tables
        self.hash_dim = 128

        rng = np.random.RandomState(42)
        self._tables = [rng.randn(self.hash_dim, 256).astype(np.float32)
                         for _ in range(num_hash_tables)]

        s = np.sqrt(2.0 / (self.hash_dim * num_hash_tables + output_dim))
        self._proj = rng.randn(output_dim, self.hash_dim * num_hash_tables
                                ).astype(np.float32) * s

    def encode(self, text: str) -> np.ndarray:
        token_bytes = text.encode('utf-8')[:512]
        vecs = []
        for i in range(self.num_hash_tables):
            seed = abs(hash(str(i) + text[:100])) % (2 ** 31)
            rng = np.random.RandomState(seed)
            rand_vec = rng.randn(256).astype(np.float32) * 0.1
            idx = int(seed % self._tables[i].shape[1])
            vecs.append(self._tables[i][:, idx] + rand_vec[:self.hash_dim])
        concat = np.concatenate(vecs)
        out = self._proj @ concat
        return out / (np.linalg.norm(out) + 1e-8)

    def train_step(self, batch_data, batch_labels, lr=0.001):
        return 0.0

    def get_params(self):
        return {"proj": self._proj}

    def set_params(self, params):
        if "proj" in params:
            self._proj = params["proj"].astype(np.float32)


class DeepLearningEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。DeepLearningEngine是深度学习引擎，认知矩阵的感知协处理器，为认知矩阵提供深度特征提取能力。)

    深度学习引擎 — 认知矩阵的感知协处理器

    管理多个编码器模型，提供统一的推理和在线训练接口。

    模型注册表:
      visual_encoder → VisionMLPEncoder (图像→256D特征)
      text_encoder   → TextHashEncoder   (文本→256D特征)
      [可扩展]        → 用户自定义编码器
    """

    def __init__(self, cache_size: int = 200,
                 online_train_batch_size: int = 4):
        self._models: Dict[str, BaseEncoderLearning] = {}
        self._cache: Dict[str, InferenceCache] = {}
        self._max_cache = cache_size
        self._batch_size = online_train_batch_size
        self._train_history: List[TrainRecord] = []
        self._step = 0

        os.makedirs(WEIGHT_DIR, exist_ok=True)
        os.makedirs(CACHE_DIR, exist_ok=True)

    def register_model(self, name: str, encoder: BaseEncoderLearning,
                        load_if_exists: bool = True):
        self._models[name] = encoder
        weight_path = os.path.join(WEIGHT_DIR, "encoders", name + ".npz")
        if load_if_exists and os.path.exists(weight_path):
            encoder.load(weight_path)
            logger.info("加载编码器权重: %s (%s)", name, weight_path)

    def extract(self, modality: str, data: Any) -> np.ndarray:
        """提取感知特征向量

        Args:
            modality: "visual" | "text" 或自定义模型名称
            data: 原始输入数据

        Returns:
            特征向量 [output_dim]
        """
        model_name = modality + "_encoder" if modality in (
            "visual", "text") else modality
        if model_name not in self._models:
            logger.warning("模型未注册: %s, 返回随机特征", model_name)
            return np.random.randn(256).astype(np.float32) * 0.1

        model = self._models[model_name]

        if isinstance(data, str):
            cache_key = hashlib.md5(data.encode()).hexdigest()
        elif isinstance(data, np.ndarray):
            cache_key = hashlib.md5(data.tobytes()[:1024]).hexdigest()
        else:
            cache_key = hashlib.md5(str(data)[:200].encode()).hexdigest()

        if cache_key in self._cache:
            entry = self._cache[cache_key]
            entry.hit_count += 1
            entry.last_access = time.time()
            return entry.output_vector.copy()

        vec = model.encode(data)

        self._cache[cache_key] = InferenceCache(
            input_hash=cache_key, output_vector=vec.copy(),
            hit_count=0, last_access=time.time())
        if len(self._cache) > self._max_cache:
            oldest = min(self._cache, key=lambda k: self._cache[k].last_access)
            del self._cache[oldest]

        return vec

    def extract_batch(self, modality: str,
                       data_batch: List[Any]) -> np.ndarray:
        vectors = [self.extract(modality, d) for d in data_batch]
        return np.stack(vectors, axis=0).astype(np.float32)

    def online_train(self, modality: str,
                      batch_data: np.ndarray,
                      batch_labels: Optional[np.ndarray] = None,
                      lr: float = 0.001) -> Dict[str, Any]:
        """在线微调模型权重

        Args:
            modality: 模型名称
            batch_data: 训练数据
            batch_labels: 可选标签(若为None则使用自监督)
            lr: 学习率

        Returns:
            训练指标
        """
        self._step += 1
        model_name = modality + "_encoder" if modality in (
            "visual", "text") else modality
        if model_name not in self._models:
            return {"error": "model_not_found"}

        model = self._models[model_name]
        if not model._trainable:
            return {"loss": "not_trainable"}

        if batch_labels is None:
            batch_labels = np.random.randn(
                len(batch_data), model.output_dim).astype(np.float32) * 0.01

        loss = model.train_step(batch_data, batch_labels, lr)

        record = TrainRecord(
            model_name=model_name, loss=loss, grad_norm=0.0,
            lr=lr, step=self._step, timestamp=time.time())
        self._train_history.append(record)
        if len(self._train_history) > 200:
            self._train_history.pop(0)

        self._evict_cache_for_model(modality)

        return {"loss": round(loss, 6), "step": self._step, "lr": lr}

    def _evict_cache_for_model(self, modality: str):
        to_remove = [k for k in self._cache if len(k) < 10]
        for k in to_remove[:max(1, len(to_remove) // 4)]:
            del self._cache[k]

    def get_feature_fusion(self, modalities: Dict[str, Any],
                            weights: Dict[str, float] = None
                            ) -> np.ndarray:
        """多模态特征融合

        Args:
            modalities: {"visual": image, "text": "描述..."}
            weights: {"visual": 0.6, "text": 0.4} 或 None(等权)

        Returns:
            融合特征向量
        """
        features = {}
        for mod, data in modalities.items():
            features[mod] = self.extract(mod, data)

        if weights is None:
            w = {m: 1.0 / len(features) for m in features}
        else:
            w = {m: weights.get(m, 0.0) for m in features}

        total_w = sum(w.values()) + 1e-8
        dim = next(iter(features.values())).shape[0]

        fused = np.zeros(dim, dtype=np.float32)
        for mod, feat in features.items():
            fused += feat * (w[mod] / total_w)

        return fused / (np.linalg.norm(fused) + 1e-8)

    def get_model(self, name: str) -> Optional[BaseEncoderLearning]:
        return self._models.get(name)

    def save_all(self):
        for name, model in self._models.items():
            path = os.path.join(WEIGHT_DIR, "encoders", name + ".npz")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            model.save(path)
        logger.info("全部编码器权重已保存: %d models", len(self._models))

    def get_stats(self) -> Dict[str, Any]:
        return {
            "models": list(self._models.keys()),
            "cache_size": len(self._cache),
            "train_steps": self._step,
            "recent_loss": round(self._train_history[-1].loss, 6)
            if self._train_history else 0.0,
        }

    def reset(self):
        self._cache.clear()
        self._train_history.clear()
        self._step = 0
