import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
import pytest


class TestPrecisionLevel:
    def test_all_levels(self):
        from tiandao.toolkit.laptop_optimizer import PrecisionLevel
        assert PrecisionLevel.FP32.value == "fp32"
        assert PrecisionLevel.FP16.value == "fp16"
        assert PrecisionLevel.INT8.value == "int8"
        assert PrecisionLevel.INT4.value == "int4"


class TestMemoryEstimate:
    def test_estimate_fp32(self):
        from tiandao.toolkit.laptop_optimizer import (
            MemoryEstimate, PrecisionLevel)
        est = MemoryEstimate(
            precision=PrecisionLevel.FP32, param_count=10_000_000,
            param_mb=38.1, gradient_mb=38.1, optimizer_mb=76.3,
            total_mb=152.5)
        d = est.to_dict()
        assert d["precision"] == "fp32"
        assert d["total_mb"] > 0

    def test_fits_in(self):
        from tiandao.toolkit.laptop_optimizer import (
            MemoryEstimate, PrecisionLevel)
        est = MemoryEstimate(
            precision=PrecisionLevel.INT8, param_count=1_000_000,
            param_mb=1.0, gradient_mb=1.0, optimizer_mb=2.0, total_mb=4.0)
        assert est.fits_in(8192)
        assert not est.fits_in(3)


class TestLaptopOptimizer:
    def test_init_no_model(self):
        from tiandao.toolkit.laptop_optimizer import LaptopOptimizer
        opt = LaptopOptimizer()
        assert not opt.is_quantized
        est = opt.estimate_memory(param_count=1_000_000)
        assert est.total_mb > 0

    def test_get_recommendation(self):
        from tiandao.toolkit.laptop_optimizer import LaptopOptimizer
        opt = LaptopOptimizer()
        rec = opt.get_recommendation()
        assert "precision" in rec
        assert "batch_size" in rec
        assert "strategy" in rec

    def test_cpu_paths(self):
        from tiandao.toolkit.laptop_optimizer import LaptopOptimizer
        opt = LaptopOptimizer()
        paths = opt.cpu_inference_path()
        assert "onnx_cpu" in paths
        assert "openvino" in paths
        assert "pytorch_cpu" in paths

    def test_profile_no_model(self):
        from tiandao.toolkit.laptop_optimizer import LaptopOptimizer
        opt = LaptopOptimizer()
        result = opt.profile_model()
        assert not result

    def test_kv_cache(self):
        from tiandao.toolkit.laptop_optimizer import LaptopOptimizer, KVCache
        opt = LaptopOptimizer()
        opt.enable_kv_cache(num_layers=4)
        cache = opt.get_kv_cache(0)
        assert cache is not None
        assert cache.seq_len == 0
        opt.clear_kv_cache()
        assert opt.get_kv_cache(0).seq_len == 0


class TestKVCache:
    def test_update(self):
        from tiandao.toolkit.laptop_optimizer import KVCache
        cache = KVCache()
        k = np.random.randn(1, 8, 64).astype(np.float32)
        v = np.random.randn(1, 8, 64).astype(np.float32)
        k2 = np.random.randn(1, 4, 64).astype(np.float32)
        v2 = np.random.randn(1, 4, 64).astype(np.float32)
        cache.update(k, v)
        assert cache.seq_len == 8
        cache.update(k2, v2)
        assert cache.seq_len == 12


class TestInferencePipeline:
    def test_init(self):
        from tiandao.toolkit.inference_pipeline import (
            InferencePipeline, InferenceConfig)
        pipe = InferencePipeline(config=InferenceConfig(max_seq_len=128))
        assert pipe._config.max_seq_len == 128

    def test_estimate_memory(self):
        from tiandao.toolkit.inference_pipeline import (
            InferencePipeline, InferenceConfig)
        pipe = InferencePipeline(config=InferenceConfig(max_seq_len=128))
        mem = pipe.estimate_memory_for_batch(batch_size=4)
        assert mem > 0

    def test_generate_no_model(self):
        from tiandao.toolkit.inference_pipeline import (
            InferencePipeline, InferenceConfig)
        pipe = InferencePipeline(config=InferenceConfig(max_seq_len=32))
        result = pipe.generate("hello", max_new_tokens=5)
        assert len(result.tokens) > 0
        assert result.latency_ms >= 0

    def test_generate_stream(self):
        from tiandao.toolkit.inference_pipeline import (
            InferencePipeline, InferenceConfig)
        pipe = InferencePipeline(config=InferenceConfig(max_seq_len=32))
        tokens = list(pipe.generate_stream("hi", max_new_tokens=5))
        assert len(tokens) > 0

    def test_pipeline_config_init(self):
        from tiandao.toolkit.inference_pipeline import InferenceConfig
        cfg = InferenceConfig(batch_size=4, use_kv_cache=False)
        assert cfg.batch_size == 4
        assert not cfg.use_kv_cache
