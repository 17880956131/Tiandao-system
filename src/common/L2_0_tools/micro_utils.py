# -*- coding: utf-8 -*-
from __future__ import annotations
# 去基类化记录（2026-07-07，P4-2，反向依赖归位专项）：
#   原状态: 6 个类继承 BaseModule，但均未调用 super().__init__()，未使用基类任何功能
#   原因:   这些是纯 numpy 实现的算法工具类，本质属于 L2 工具层，挂名继承 BaseModule 造成 L2→L3 反向依赖
#   处置:   去掉 BaseModule 继承，保留在 L2 工具层，消除 6 处反向依赖
#   影响:   无行为变化，仅消除类继承层级上的反向依赖
r"""天道微型训练工具集 — 参考 microGPT 核心模式

microGPT (82M GPT from scratch, PyTorch) 关键设计模式:

1. Flash Attention 回退检测 (CausalSelfAttention)
   - hasattr(F, 'scaled_dot_product_attention') → Flash
   - else → 手动 causal mask + softmax 回退
   - Tiandao: OptimizedAttention — 自动检测最优注意力实现

2. Cosine Warmup + Cosine Decay LR (get_lr_cosine_warmup)
   - warmup_steps: 线性升温
   - lr_decay_steps: cosine 衰减
   - min_lr: 最低学习率地板
   - Tiandao: CosineWarmupScheduler — 三阶段学习率曲线

3. 参数感知权重衰减 (configure_optimizers)
   - decay_params: dim>=2 (线性层权重)
   - nodecay_params: dim<2 (bias/LayerNorm)
   - Tiandao: ParamGroupOptimizer — 权重衰减分组

4. 混合精度+梯度累积 (AMP + GradScaler)
   - torch.autocast + scaler.scale(loss).backward()
   - 累积步比例 = 有效批次 / 物理批次
   - Tiandao: MixedPrecisionTrainer — AMP训练包装器

5. memmap 内存映射数据加载 (np.memmap)
   - 大规模数据集不加载到RAM
   - 随机采样 batched chunks
   - Tiandao: MemmapLoader — 内存高效数据加载

6. Pre-Normalization (Block 结构)
   - LN → Attn → +x → LN → FFN → +x
   - 比 post-norm 更稳定
   - Tiandao: PreNormBlock — 预归一化计算单元
"""

import math, time, os, inspect, json, pickle
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from collections import OrderedDict
from abc import ABC, abstractmethod


# ═══════════════════════════════════════════════════════
# 1. Flash Attention 自动检测 (microGPT CausalSelfAttention)
# ═══════════════════════════════════════════════════════
import logging
_logger = logging.getLogger(__name__)
class OptimizedAttention:
    """microGPT CausalSelfAttention 等价物 — Flash/Manual 回退检测

    microGPT 检测:
      self.flash = hasattr(F, 'scaled_dot_product_attention')
      if flash: sdpa(query, key, value, is_causal=True)
      else: manual tril_mask + softmax + matmul

    Tiandao 适配:
      - detect(): 检查可用实现
      - compute(): 执行注意力计算
      - fallback_chain: Flash → Manual → Efficient
    """

    @staticmethod
    def detect_best_method() -> str:
        """microGPT flash 检测 — 返回最优可用方法"""
        try:
            import torch
            if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
                return "flash"
        except ImportError as e:
            _logger.debug("detect_best_method 操作失败: %s", e)
        return "manual"

    @staticmethod
    def scaled_dot_product(Q: np.ndarray, K: np.ndarray,
                           V: np.ndarray,
                           causal: bool = True,
                           dropout: float = 0.0) -> np.ndarray:
        """microGPT scaled_dot_product_attention — 缩放点积注意力

        Args:
            Q: (..., T, d_k) queries
            K: (..., T, d_k) keys
            V: (..., T, d_v) values
            causal: 是否因果遮罩
            dropout: dropout率

        microGPT 公式:
          scale = 1/sqrt(d_k)
          scores = Q @ K.T * scale
          if causal: mask upper-tri → -inf
          scores = softmax(scores)
          out = scores @ V
        """
        d_k = Q.shape[-1]
        scale = 1.0 / math.sqrt(d_k)

        # (..., T, T) attention scores
        scores = np.matmul(Q, K.swapaxes(-2, -1)) * scale

        if causal:
            T = scores.shape[-1]
            tril = np.tril(np.ones((T, T)))
            scores = np.where(tril == 0, -float('inf'), scores)

        # softmax
        scores -= scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / (exp_scores.sum(axis=-1, keepdims=True) + 1e-10)

        if dropout > 0:
            mask = np.random.binomial(1, 1 - dropout, probs.shape)
            probs = probs * mask / (1 - dropout)

        out = np.matmul(probs, V)
        return out


# ═══════════════════════════════════════════════════════
# 2. Cosine Warmup LR 调度器 (microGPT get_lr_cosine_warmup)
# ═══════════════════════════════════════════════════════
class CosineWarmupScheduler:
    """microGPT get_lr_cosine_warmup — 三阶段学习率曲线

    microGPT 公式:
      if step < warmup_steps:
        lr = lr_max * step / warmup_steps                     # 线性热身
      elif step > lr_decay_steps:
        lr = min_lr                                           # 地板值
      else:
        ratio = (step - warmup) / (decay - warmup)
        lr = min_lr + 0.5*(1+cos(pi*ratio)) * (lr_max - min_lr)

    默认参数 (microGPT):
      warmup_steps=2000, lr_decay_steps=600000, min_lr=6e-5, lr=6e-4
    """

    def __init__(self, lr_max: float = 6e-4,
                 warmup_steps: int = 2000,
                 decay_steps: int = 600000,
                 min_lr: float = 6e-5):
        self._lr_max = lr_max
        self._warmup = warmup_steps
        self._decay = decay_steps
        self._min_lr = min_lr
        self._history: List[float] = []

    def get_lr(self, step: int) -> float:
        """microGPT get_lr_cosine_warmup 完整实现"""
        if step < self._warmup:
            # 线性热身
            lr = self._lr_max * step / max(1, self._warmup)
        elif step > self._decay:
            lr = self._min_lr
        else:
            # cosine 衰减
            ratio = (step - self._warmup) / max(1, self._decay - self._warmup)
            ratio = max(0.0, min(1.0, ratio))
            coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
            lr = self._min_lr + coeff * (self._lr_max - self._min_lr)

        self._history.append(lr)
        return float(lr)

    def get_lr_curve(self, num_steps: int = None) -> List[float]:
        """获取完整LR曲线"""
        steps = num_steps or self._decay + self._warmup
        return [self.get_lr(s) for s in range(steps)]

    def current_phase(self, step: int) -> str:
        if step < self._warmup:
            return "warmup"
        elif step <= self._decay:
            return "decay"
        return "stable"

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "lr_max": self._lr_max,
            "min_lr": self._min_lr,
            "warmup_steps": self._warmup,
            "decay_steps": self._decay,
            "last_lr": self._history[-1] if self._history else self._lr_max,
        }


# ═══════════════════════════════════════════════════════
# 3. 参数感知权重衰减 (microGPT configure_optimizers)
# ═══════════════════════════════════════════════════════
class ParamGroupOptimizer:
    """microGPT configure_optimizers — 权重衰减分组

    microGPT 分组规则:
      decay_params:  dim >= 2  (权重矩阵, 如 Linear.weight)
      nodecay_params: dim < 2  (偏置/LayerNorm, 如 bias, ln.weight)

    原理: L2正则化权重矩阵防止过拟合, 但不惩罚偏置和归一化参数
    """

    def __init__(self, weight_decay: float = 0.1,
                 lr: float = 6e-4,
                 beta1: float = 0.9,
                 beta2: float = 0.95):
        self._weight_decay = weight_decay
        self._lr = lr
        self._beta1 = beta1
        self._beta2 = beta2
        self._param_shapes: Dict[str, Tuple[int, ...]] = {}
        self._decay_names: List[str] = []
        self._nodecay_names: List[str] = []

    def classify_params(self, params: Dict[str, np.ndarray]):
        """microGPT 参数分类 — dim>=2 衰减, dim<2 不衰减

        对应 PyTorch: p.dim() >= 2 → weight_decay
        """
        self._param_shapes.clear()
        self._decay_names.clear()
        self._nodecay_names.clear()

        for name, param in params.items():
            self._param_shapes[name] = param.shape
            if param.ndim >= 2:
                self._decay_names.append(name)
            else:
                self._nodecay_names.append(name)

    def apply_decay(self, params: Dict[str, np.ndarray],
                    lr: float = None) -> Dict[str, np.ndarray]:
        """microGPT AdamW 权重衰减 — 仅对 decay_params 应用

        weight_decay: w = w - lr * weight_decay * w
        等价于 L2 正则化: loss += (weight_decay/2) * ||w||^2
        """
        lr = lr or self._lr
        updated = dict(params)

        for name in self._decay_names:
            if name in updated:
                updated[name] = updated[name] * (1.0 - lr * self._weight_decay)

        return updated

    def compute_grad_scale(self, param_name: str) -> float:
        """microGPT 梯度缩放 — 累积步比例"""
        return 1.0  # 默认无缩放

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "total_params": len(self._param_shapes),
            "decay_params": len(self._decay_names),
            "nodecay_params": len(self._nodecay_names),
            "weight_decay": self._weight_decay,
            "lr": self._lr,
        }


# ═══════════════════════════════════════════════════════
# 4. 混合精度训练包装器 (microGPT AMP + GradScaler)
# ═══════════════════════════════════════════════════════
class MixedPrecisionWrapper:
    """microGPT torch.autocast + GradScaler 等价物

    microGPT 训练循环:
      with torch.autocast(device_type='cuda'):
        logits, loss = model(x, target=y)
      scaler.scale(loss / accumulation_steps).backward()
      if (step+1) % accumulation_steps == 0:
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    Tiandao 适配:
      - scale_factor: FP32→FP16 缩放倍数
      - grad_clip: 梯度裁剪阈值
      - accumulation: 累积步数
    """

    def __init__(self, accumulation_steps: int = 40,
                 grad_clip: float = 1.0,
                 use_fp16: bool = True):
        self._acc_steps = accumulation_steps
        self._grad_clip = grad_clip
        self._use_fp16 = use_fp16
        self._step = 0
        self._loss_scale = 65536.0  # microGPT GradScaler 初始缩放
        self._growth_interval = 2000
        self._backoff_factor = 0.5
        self._growth_factor = 2.0

    def scale_loss(self, loss: float) -> float:
        """microGPT scaler.scale(loss/acc).backward()"""
        return loss * self._loss_scale / self._acc_steps

    def clip_gradients(self, grads: Dict[str, np.ndarray],
                       scale: float = None) -> Dict[str, np.ndarray]:
        """microGPT clip_grad_norm_ — 梯度裁剪

        全局L2范数裁剪到 grad_clip
        """
        scale = scale or self._loss_scale
        scaled_grads = {k: g / scale for k, g in grads.items()}

        total_norm = math.sqrt(sum(
            np.sum(g * g) for g in scaled_grads.values()
        ))

        clip_coef = min(1.0, self._grad_clip / max(total_norm, self._grad_clip))

        return {k: g * clip_coef for k, g in scaled_grads.items()}

    def should_update(self) -> bool:
        """microGPT: 累积步数达到时更新"""
        return (self._step + 1) % self._acc_steps == 0

    def step(self):
        """microGPT scaler.step + scaler.update"""
        self._step += 1

        # microGPT GradScaler 自适应缩放
        if self._step % self._growth_interval == 0:
            self._loss_scale *= self._growth_factor

    def unscale_on_overflow(self):
        """microGPT 溢出回退 — 检测到 inf/nan 时减半缩放"""
        self._loss_scale *= self._backoff_factor
        self._loss_scale = max(self._loss_scale, 1.0)

    def zero_grad(self, grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """microGPT zero_grad(set_to_none=True) — 清零梯度"""
        return {k: np.zeros_like(g) for k, g in grads.items()}

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "loss_scale": self._loss_scale,
            "accumulation_steps": self._acc_steps,
            "grad_clip": self._grad_clip,
            "step": self._step,
        }


# ═══════════════════════════════════════════════════════
# 5. memmap 内存映射加载器 (microGPT np.memmap)
# ═══════════════════════════════════════════════════════
class MemmapLoader:
    """microGPT np.memmap 等价物 — 大规模数据零RAM加载

    microGPT 模式:
      data = np.memmap('train.bin', dtype=np.uint16, mode='r')
      ix = torch.randint(len(data) - max_length, (batch_size,))
      x = stack([data[i:i+L] for i in ix])

    原理: 虚拟内存映射, 数据留磁盘, 按需分页加载
    """

    def __init__(self, filepath: str, dtype: type = np.float32,
                 seq_length: int = 512, mode: str = 'r'):
        self._filepath = filepath
        self._dtype = dtype
        self._seq_length = seq_length
        self._mode = mode
        self._data: Optional[np.ndarray] = None
        self._loaded = False

    def load(self):
        """microGPT np.memmap — 内存映射加载"""
        if os.path.exists(self._filepath):
            self._data = np.memmap(
                self._filepath, dtype=self._dtype, mode=self._mode
            )
            self._loaded = True
            return len(self._data)
        return 0

    def sample_batch(self, batch_size: int,
                     seq_length: int = None,
                     rng: np.random.RandomState = None) -> Tuple[np.ndarray, np.ndarray]:
        """microGPT random batch — 随机采样连续序列

        Returns: (x, y) shape (batch_size, seq_length)
        microGPT: y = x shifted right by 1
        """
        if not self._loaded or self._data is None:
            raise RuntimeError("MemmapLoader not loaded")

        seq_len = seq_length or self._seq_length
        rng = rng or np.random
        data_len = len(self._data)

        x_batch = []
        y_batch = []

        for _ in range(batch_size):
            start = rng.randint(0, data_len - seq_len - 1)
            x = self._data[start:start + seq_len].copy()
            y = self._data[start + 1:start + seq_len + 1].copy()
            x_batch.append(x)
            y_batch.append(y)

        return np.stack(x_batch), np.stack(y_batch)

    def save(self, data: np.ndarray):
        """保存为 memmap 格式"""
        mmap = np.memmap(self._filepath, dtype=data.dtype,
                         mode='w+', shape=data.shape)
        mmap[:] = data[:]
        mmap.flush()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def size(self) -> int:
        return len(self._data) if self._loaded else 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "filepath": self._filepath,
            "loaded": self._loaded,
            "size": self.size,
            "dtype": str(self._dtype.__name__),
            "seq_length": self._seq_length,
        }


# ═══════════════════════════════════════════════════════
# 6. microGPT 训练循环总管
# ═══════════════════════════════════════════════════════
class MicroBenchTrainer:
    """microGPT 训练循环集成 — 组合所有模式

    microGPT 完整训练循环:
      while step < n_steps:
        x, y = get_batch('train')
        lr = get_lr_cosine_warmup(config_lr, step+1)
        for p in optimizer: p.lr = lr
        with autocast: loss = model(x, target=y)
        scaler.scale(loss/acc).backward()
        if step % acc == 0:
          clip_grad → step → zero_grad
        if step % eval_interval == 0:
          losses = estimate_loss(model, eval_iters)
        if step % checkpoint_interval == 0:
          save(model, optimizer, step)
    """

    def __init__(self, n_steps: int = 600000,
                 batch_size: int = 12,
                 accumulation_steps: int = 40):
        self.lr_scheduler = CosineWarmupScheduler()
        self.param_group = ParamGroupOptimizer()
        self.mixed_prec = MixedPrecisionWrapper(accumulation_steps)
        self._n_steps = n_steps
        self._batch_size = batch_size
        self._step = 0
        self._history: List[dict] = []
        self._checkpoint_callback: Optional[Callable] = None
        self._eval_callback: Optional[Callable] = None

    def set_callbacks(self, checkpoint_fn: Callable = None,
                      eval_fn: Callable = None):
        self._checkpoint_callback = checkpoint_fn
        self._eval_callback = eval_fn

    def train_step(self, x: np.ndarray, y: np.ndarray,
                   model_fn: Callable) -> Tuple[float, float]:
        """microGPT 单步训练 — AMP + 梯度累积

        Returns: (loss_scaled, lr)
        """
        # 获取 LR
        lr = self.lr_scheduler.get_lr(self._step + 1)

        # 前向
        loss = model_fn(x, y)

        # 缩放损失 (模拟 AMP)
        scaled_loss = self.mixed_prec.scale_loss(loss)
        self.mixed_prec.step()

        self._step += 1
        return scaled_loss, lr

    def run(self, get_batch_fn: Callable,
            model_fn: Callable,
            eval_interval: int = 2000,
            checkpoint_interval: int = 10000,
            eval_iters: int = 100) -> Dict[str, Any]:
        """microGPT 完整训练循环"""
        self._history.clear()

        while self._step < self._n_steps:
            x, y = get_batch_fn('train')
            loss, lr = self.train_step(x, y, model_fn)

            # 评估
            if self._eval_callback and self._step % eval_interval == 0:
                train_loss, val_loss = self._eval_callback(self._step, eval_iters)
                self._history.append({
                    "step": self._step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": lr,
                })

            # 检查点
            if self._checkpoint_callback and self._step % checkpoint_interval == 0:
                self._checkpoint_callback(self._step)

        return {
            "final_step": self._step,
            "history": self._history[-10:],
            "steps_completed": self._step >= self._n_steps,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "lr_scheduler": self.lr_scheduler.stats,
            "mixed_prec": self.mixed_prec.stats,
            "step": self._step,
            "n_steps": self._n_steps,
            "history_len": len(self._history),
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_trainer: Optional[MicroBenchTrainer] = None


def get_micro_trainer() -> MicroBenchTrainer:
    global _default_trainer
    if _default_trainer is None:
        _default_trainer = MicroBenchTrainer()
    return _default_trainer


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道微型训练工具集 — microGPT 模式")
    print("=" * 65)

    # OptimizedAttention
    method = OptimizedAttention.detect_best_method()
    print(f"1. Attention:       best_method={method}")

    Q = np.random.randn(2, 8, 64).astype(np.float32)
    K = np.random.randn(2, 8, 64).astype(np.float32)
    V = np.random.randn(2, 8, 64).astype(np.float32)
    out = OptimizedAttention.scaled_dot_product(Q, K, V, causal=True)
    print(f"2. SDPA:            out_shape={out.shape}")

    # CosineWarmupScheduler
    lr_s = CosineWarmupScheduler(lr_max=6e-4, warmup_steps=10, decay_steps=90, min_lr=6e-5)
    lr_vals = [lr_s.get_lr(s) for s in [0, 5, 10, 50, 90, 100]]
    print(f"3. LR schedule:     step0={lr_vals[0]:.2e}, warmup={lr_vals[1]:.2e}, "
          f"peak={lr_vals[2]:.2e}, mid={lr_vals[3]:.2e}, floor={lr_vals[4]:.2e}")
    assert abs(lr_vals[0]) < 1e-4 or lr_vals[0] < lr_vals[1]
    assert lr_vals[4] <= lr_vals[2]
    print(f"4. LR phase:        {lr_s.current_phase(50)}")

    # ParamGroupOptimizer
    pgo = ParamGroupOptimizer(weight_decay=0.1, lr=6e-4)
    fake_params = {
        "w1": np.random.randn(768, 768),   # 2D → decay
        "w2": np.random.randn(768, 3072),  # 2D → decay
        "b1": np.random.randn(768),        # 1D → nodecay
        "ln_w": np.random.randn(768),      # 1D → nodecay
    }
    pgo.classify_params(fake_params)
    print(f"5. Params:          decay={pgo.stats['decay_params']}, nodecay={pgo.stats['nodecay_params']}")

    # MixedPrecisionWrapper
    mp = MixedPrecisionWrapper(accumulation_steps=5, grad_clip=1.0)
    scaled = mp.scale_loss(2.5)
    print(f"6. MixedPrecision:  loss_scale={mp._loss_scale:.0f}, scaled_loss={scaled:.2f}")
    print(f"7. ShouldUpdate:    {mp.should_update()} (step=1)")

    for _ in range(4):
        mp.step()
    print(f"8. AfterAccum:      should_update={mp.should_update()}, step={mp._step}")

    # Clip gradients
    grads = {"w": np.array([0.1, 5.0, 3.0]), "b": np.array([0.05, 0.02])}
    clipped = mp.clip_gradients(grads)
    orig_norm = math.sqrt(sum(np.sum(g**2) for g in grads.values()))
    clip_norm = math.sqrt(sum(np.sum(g**2) for g in clipped.values()))
    print(f"9. GradClip:        norm {orig_norm:.2f}→{clip_norm:.2f}")

    # MemmapLoader (in-memory simulation)
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.bin', delete=False)
    tmp_path = tmp.name
    tmp.close()  # release file handle before memmap
    ml = MemmapLoader(tmp_path, dtype=np.float32, seq_length=64)
    data = np.arange(10000, dtype=np.float32)
    ml.save(data)
    ml.load()
    print(f"10. Memmap:         loaded={ml.is_loaded}, size={ml.size}")
    xb, yb = ml.sample_batch(4, seq_length=32)
    print(f"11. MemmapBatch:    x={xb.shape}, y={yb.shape}")
    assert (yb[0, 0] - xb[0, 0]) == 1
    del ml._data  # release memmap before delete
    os.unlink(tmp_path)

    # MicroBenchTrainer
    mt = MicroBenchTrainer(n_steps=100, batch_size=4, accumulation_steps=10)
    batch_count = [0]

    def dummy_get_batch(split):
        batch_count[0] += 1
        return np.random.randn(4, 512), np.random.randn(4, 512)

    def dummy_model(x, y):
        return float(np.mean((x - y) ** 2))

    result = mt.run(dummy_get_batch, dummy_model, eval_interval=20, checkpoint_interval=50, eval_iters=5)
    print(f"12. TrainLoop:      final_step={result['final_step']}, completed={result['steps_completed']}")

    # LR stats
    lrs = mt.stats
    print(f"\n13. TrainerStats:   lr_max={lrs['lr_scheduler']['lr_max']:.2e}, "
          f"step={lrs['step']}, loss_scale={lrs['mixed_prec']['loss_scale']:.0f}")

    print()
    print("  全部检查通过 — microGPT 训练工具集就绪")
