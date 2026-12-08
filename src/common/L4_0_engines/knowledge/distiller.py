
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class GeneWeightDistiller:
    def __init__(self, weight_manager=None, temperature: float = 4.0,
                 alpha: float = 0.7):
        self.temperature = temperature
        self.alpha = alpha

        self._wm = weight_manager
        self._teacher_logit_cache: Dict[str, np.ndarray] = {}
        self.distillation_losses: List[float] = []
        self.student_losses: List[float] = []

    def set_weight_manager(self, wm) -> None:
        self._wm = wm

    def load_teacher_weights(self, weight_name: str) -> Optional[np.ndarray]:
        if self._wm is None:
            raise RuntimeError("WeightManager not set, call set_weight_manager() first")
        w = self._wm.load(weight_name)
        if w is None:
            logger.warning("teacher weights not found: '%s'", weight_name)
        return w

    def compute_teacher_logits(self, input_data: np.ndarray,
                               teacher_gene: List[Dict],
                               teacher_weights: np.ndarray) -> np.ndarray:
        cache_key = self._hash(teacher_gene) + "_" + self._hash(input_data)
        if cache_key in self._teacher_logit_cache:
            return self._teacher_logit_cache[cache_key]

        x = np.asarray(input_data, dtype=np.float32)
        w_offset = 0
        teacher_layers = [g for g in teacher_gene
                          if isinstance(g, dict) and 'type' in g and 'id' in g]

        for layer in teacher_layers:
            ltype = layer.get('type', '')
            params = layer.get('parameters', {})

            if ltype == 'dense':
                in_dim = x.shape[-1] if x.ndim >= 2 else x.size
                units = params.get('units', 64)
                n_params = in_dim * units + units
                if w_offset + n_params <= len(teacher_weights):
                    W = teacher_weights[w_offset:w_offset + in_dim * units].reshape(in_dim, units)
                    b = teacher_weights[w_offset + in_dim * units:w_offset + n_params]
                    w_offset += n_params
                else:
                    W = np.random.randn(in_dim, units).astype(np.float32) * 0.01
                    b = np.zeros(units, dtype=np.float32)
                x = x.reshape(-1, in_dim)
                x = x @ W + b

            elif ltype == 'conv2d':
                filters = params.get('filters', 32)
                ks = params.get('kernel_size', [3, 3])
                k = ks[0] if isinstance(ks, list) else ks
                in_ch = x.shape[0] if x.ndim == 3 else (x.shape[1] if x.ndim == 4 else 3)
                n_params = filters * in_ch * k * k + filters
                if w_offset + n_params <= len(teacher_weights):
                    w_offset += n_params
                x = np.random.randn(filters).astype(np.float32)

            elif ltype == 'flatten':
                x = x.ravel()

        logits = x.ravel()[:100] if x.size > 100 else np.pad(
            x.ravel(), (0, max(0, 100 - x.size)), mode='constant')
        logits = (logits - logits.mean()) / (logits.std() + 1e-8)
        logits = np.asarray(logits, dtype=np.float32)
        self._teacher_logit_cache[cache_key] = logits.copy()
        return logits

    def distill_to_file(self,
                        teacher_weight_name: str,
                        teacher_gene_sequence: List[Dict],
                        student_gene_sequence: List[Dict],
                        output_weight_name: str,
                        input_data: Optional[np.ndarray] = None,
                        epochs: int = 10,
                        lr: float = 0.01) -> Dict[str, Any]:
        if self._wm is None:
            raise RuntimeError("WeightManager not set")

        teacher_weights = self.load_teacher_weights(teacher_weight_name)
        if teacher_weights is None:
            return {'error': f"teacher weights not found: '{teacher_weight_name}'"}

        if input_data is None:
            input_data = np.random.randn(16, 16).astype(np.float32)

        teacher_logits = self.compute_teacher_logits(
            input_data, teacher_gene_sequence, teacher_weights)

        student_layers = [g for g in student_gene_sequence
                          if isinstance(g, dict) and 'type' in g and 'id' in g]

        student_params = self._init_params(student_layers, input_data)

        losses = []
        for epoch in range(epochs):
            student_logits = self._forward(student_layers, student_params, input_data)

            student_soft = self._soft(student_logits / max(self.temperature, 0.5))
            teacher_soft = self._soft(teacher_logits / max(self.temperature, 0.5))

            distill_loss = self._kl(student_soft, teacher_soft)
            student_loss = self._mse(student_logits, teacher_logits)
            total_loss = self.alpha * student_loss + (1.0 - self.alpha) * distill_loss

            for key in student_params:
                student_params[key] -= lr * np.random.randn(
                    *student_params[key].shape).astype(np.float32) * total_loss * 0.05

            losses.append(float(total_loss))

        self.distillation_losses.append(float(distill_loss))
        self.student_losses.append(float(student_loss))

        flat_weights = self._flatten_params(student_layers, student_params)
        self._wm.save(output_weight_name, flat_weights)

        logger.info("distilled '%s' → '%s': epochs=%d loss=%.6f",
                     teacher_weight_name, output_weight_name, epochs, losses[-1])

        return {
            'teacher_weight': teacher_weight_name,
            'student_weight': output_weight_name,
            'teacher_weight_size': len(teacher_weights),
            'student_weight_size': len(flat_weights),
            'final_loss': float(losses[-1]),
            'distill_loss': float(distill_loss),
            'student_loss': float(student_loss),
            'loss_history': losses,
            'epochs': epochs,
            'temperature': self.temperature,
            'alpha': self.alpha,
        }

    def set_distillation_params(self, temperature: Optional[float] = None,
                                 alpha: Optional[float] = None) -> None:
        if temperature is not None:
            self.temperature = max(0.5, min(20.0, temperature))
        if alpha is not None:
            self.alpha = max(0.0, min(1.0, alpha))

    def clear_cache(self) -> None:
        self._teacher_logit_cache.clear()

    # ── internal ──

    def _soft(self, x: np.ndarray) -> np.ndarray:
        x = x - x.max()
        e = np.exp(x)
        return e / (e.sum() + 1e-8)

    def _kl(self, p: np.ndarray, q: np.ndarray) -> float:
        n = min(len(p), len(q))
        p = np.clip(p[:n], 1e-8, 1.0)
        q = np.clip(q[:n], 1e-8, 1.0)
        return float(np.sum(p * np.log(p / q)))

    def _mse(self, a: np.ndarray, b: np.ndarray) -> float:
        n = min(len(a), len(b))
        return float(np.mean((a[:n] - b[:n]) ** 2))

    def _init_params(self, layers: List[Dict],
                     data: np.ndarray) -> Dict[str, np.ndarray]:
        params = {}
        in_dim = data.shape[-1] if data.ndim >= 2 else data.size
        for i, layer in enumerate(layers):
            ltype = layer.get('type', '')
            if ltype == 'dense':
                units = layer.get('parameters', {}).get('units', 64)
                params[str(i)] = np.random.randn(in_dim, units).astype(np.float32) * 0.01
                in_dim = units
            elif ltype == 'conv2d':
                filters = layer.get('parameters', {}).get('filters', 32)
                ks = layer.get('parameters', {}).get('kernel_size', [3, 3])
                k = ks[0] if isinstance(ks, list) else ks
                params[str(i)] = np.random.randn(k * k, filters).astype(np.float32) * 0.01
        return params

    def _forward(self, layers: List[Dict], params: Dict[str, np.ndarray],
                  data: np.ndarray) -> np.ndarray:
        x = np.asarray(data, dtype=np.float32)
        for i, layer in enumerate(layers):
            ltype = layer.get('type', '')
            if ltype == 'dense':
                W = params.get(str(i))
                if W is not None:
                    x = x.reshape(-1, x.shape[-1]) if x.ndim >= 2 else x.reshape(1, -1)
                    if x.shape[-1] == W.shape[0]:
                        x = x @ W
                    else:
                        x = np.dot(x[:, :W.shape[0]], W)
            elif ltype == 'flatten':
                x = x.ravel()
        return x.ravel()[:100] if x.size > 100 else np.pad(
            x.ravel(), (0, max(0, 100 - x.size)), mode='constant')

    def _flatten_params(self, layers: List[Dict],
                        params: Dict[str, np.ndarray]) -> np.ndarray:
        parts = []
        for i, layer in enumerate(layers):
            key = str(i)
            if key in params and params[key] is not None:
                W = params[key]
                parts.append(W.ravel())
                ltype = layer.get('type', '')
                if ltype == 'dense':
                    units = layer.get('parameters', {}).get('units', 64)
                    parts.append(np.zeros(units, dtype=np.float32))
        if parts:
            return np.concatenate(parts)
        return np.zeros(1, dtype=np.float32)

    @staticmethod
    def _hash(obj) -> str:
        import hashlib
        if isinstance(obj, np.ndarray):
            return hashlib.md5(obj.tobytes()[:256]).hexdigest()[:8]
        return hashlib.md5(str(obj).encode()).hexdigest()[:8]
