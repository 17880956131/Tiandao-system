# -*- coding: utf-8 -*-
"""本地扩散算法 — 类型定义

从 engine.py 提取的 NoiseSchedule 数据类。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np


@dataclass
class NoiseSchedule:
    betas: np.ndarray
    alphas: np.ndarray
    alphas_cumprod: np.ndarray
    alphas_cumprod_prev: np.ndarray
    sqrt_alphas_cumprod: np.ndarray
    sqrt_one_minus_alphas_cumprod: np.ndarray
    sigmas: np.ndarray
    total_steps: int

    @classmethod
    def linear(cls, steps: int = 100,
               beta_start: float = 1e-4,
               beta_end: float = 0.02) -> 'NoiseSchedule':
        betas = np.linspace(beta_start, beta_end, steps, dtype=np.float32)
        return cls._build(betas)

    @classmethod
    def cosine(cls, steps: int = 100, s: float = 0.008) -> 'NoiseSchedule':
        t = np.linspace(0, steps, steps + 1, dtype=np.float32)
        alphas_cumprod = np.cos((t / steps + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = np.clip(betas, 0.0, 0.999)
        return cls._build(betas)

    @classmethod
    def fast(cls, steps: int = 20) -> 'NoiseSchedule':
        return cls.cosine(steps)

    @classmethod
    def _build(cls, betas: np.ndarray) -> 'NoiseSchedule':
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)
        alphas_cumprod_prev = np.pad(alphas_cumprod[:-1], (1, 0), constant_values=1.0)

        sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)

        sigmas = np.sqrt(
            (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
            * (1 - alphas_cumprod / alphas_cumprod_prev)
        )
        sigmas = np.nan_to_num(sigmas, 0.0)

        return cls(
            betas=betas.astype(np.float32),
            alphas=alphas.astype(np.float32),
            alphas_cumprod=alphas_cumprod.astype(np.float32),
            alphas_cumprod_prev=alphas_cumprod_prev.astype(np.float32),
            sqrt_alphas_cumprod=sqrt_alphas_cumprod.astype(np.float32),
            sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod.astype(np.float32),
            sigmas=sigmas.astype(np.float32),
            total_steps=len(betas),
        )

    def add_noise(self, x0: np.ndarray,
                  t: Union[int, np.ndarray]) -> np.ndarray:
        if isinstance(t, (int, np.integer)):
            t = np.array([t])
        noise = np.random.randn(*x0.shape).astype(np.float32)
        a = self.sqrt_alphas_cumprod[t].reshape([-1] + [1] * (x0.ndim - 1))
        b = self.sqrt_one_minus_alphas_cumprod[t].reshape([-1] + [1] * (x0.ndim - 1))
        return a * x0 + b * noise
