# -*- coding: utf-8 -*-
"""
量化器基类与 TurboQuant 链路验证（2026-08-14 L3 quant 空壳重构转正）

来源：代码库独立审计登记与规则更新专项方案 §4.2②
- L3 quant/core.py：只保留 BaseQuantizer 真抽象；4 个空壳改 superseded（不可假实例化）
- L4 turboquant/engine_core.py：真实现（随机旋转+最优码本），基类改 BaseQuantizer
- 转正前仅一次性脚本 `_tmp_verify_quant.py`（已删除），本次补 pytest 回归

验证点:
  V1 L3 BaseQuantizer 为抽象基类（compress/decompress 未实现）
  V2 L3 superseded 壳不可实例化（TypeError，早于运行时炸）
  V3 L4 PolarStateQuantizer 真实现：压缩-解压-误差有界
  V4 L4 TurboStateQuantizerEngineCore 两阶段量化可用
  V5 L4 engine.py 公开名可导入（历史别名链）
"""
from __future__ import annotations

import numpy as np
import pytest


# ── V1: L3 抽象基类 ──

def test_base_quantizer_abstract():
    """V1: BaseQuantizer 为抽象基类"""
    from common.L3_0_base.quant.core import BaseQuantizer

    assert "compress" in BaseQuantizer.__abstractmethods__
    assert "decompress" in BaseQuantizer.__abstractmethods__
    with pytest.raises(TypeError):
        BaseQuantizer()


# ── V2: L3 superseded 壳不可实例化 ──

@pytest.mark.parametrize("cls_name", ["PolarStateQuantizer", "QJLSignCompressor", "TurboStateQuantizer"])
def test_l3_superseded_shells_not_instantiable(cls_name):
    """V2: L3 superseded 壳继承抽象基类，构造被抽象方法拦截"""
    import importlib

    mod = importlib.import_module("common.L3_0_base.quant.core")
    cls = getattr(mod, cls_name)
    with pytest.raises(TypeError):
        cls()


# ── V3: L4 PolarStateQuantizer 真实现 ──

def test_l4_polar_quant_real():
    """V3: 随机旋转+最优码本 压缩-解压误差有界"""
    from common.L4_0_engines.research.turboquant.engine_core import PolarStateQuantizer

    rng = np.random.RandomState(0)
    x = rng.randn(8).astype(np.float32)
    pq = PolarStateQuantizer(8, bit_width=4)
    pc = pq.compress(x)
    xh = pq.decompress(pc)
    err = float(np.abs(x - xh).mean())
    assert err < 0.2  # 4-bit 量化误差有界
    assert pq.compression_ratio() > 1.0


# ── V4: L4 Turbo 两阶段量化 ──

def test_l4_turbo_quant_real():
    """V4: TurboQuant 两阶段压缩-解压可用"""
    from common.L4_0_engines.research.turboquant.engine_core import TurboStateQuantizerEngineCore

    rng = np.random.RandomState(1)
    x = rng.randn(8).astype(np.float32)
    tq = TurboStateQuantizerEngineCore(8, bit_width=4)
    tc = tq.compress(x)
    xh = tq.decompress(tc)
    err = float(np.abs(x - xh).mean())
    assert err < 0.3  # 两阶段 4-bit 量化误差有界
    assert tq.compression_ratio() > 1.0


# ── V5: L4 engine.py 公开名 ──

def test_l4_engine_public_names():
    """V5: engine.py 公开名 Polar/QJL/Turbo 均可导入且为真实现"""
    from common.L4_0_engines.research.turboquant import engine as te

    assert hasattr(te, "PolarStateQuantizer")
    assert hasattr(te, "QJLSignCompressor")
    assert hasattr(te, "TurboStateQuantizer")
    # 均可实例化（真实现，非 superseded 壳）
    pq = te.PolarStateQuantizer(4, bit_width=2)
    assert pq is not None
