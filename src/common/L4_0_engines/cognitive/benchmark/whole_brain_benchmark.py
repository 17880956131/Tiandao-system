# -*- coding: utf-8 -*-
"""
WholeBrainBenchmark — 天道系统标准评估框架 v1.0

填补缺口:
  之前系统没有任何标准 benchmark 集成。
  本模块提供可扩展的评估框架，支持:

  1. 意图识别准确度 (Intent Accuracy)
  2. 实体提取 F1 (Entity Extraction F1)
  3. 文本连贯性 (Coherence Score)
  4. 推理时延 (Latency)
  5. 意识稳定性 (Consciousness Stability)
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ._types import BenchmarkResult, BenchmarkSuiteResult

logger = get_logger("benchmark")


class WholeBrainBenchmark(BaseModule):
    def __init__(self):
        self._tests: Dict[str, Callable] = {}
        self._intent_tests = self._build_intent_tests()
        self._entity_tests = self._build_entity_tests()

    def register(self, name: str, fn: Callable):
        self._tests[name] = fn

    def run_all(self) -> BenchmarkSuiteResult:
        suite = BenchmarkSuiteResult()
        t0 = time.time()

        results = [
            self._bench_intent_accuracy(),
            self._bench_entity_extraction(),
            self._bench_text_coherence(),
            self._bench_text_generation_ppl(),
            self._bench_inference_latency(),
            self._bench_inference_throughput(),
            self._bench_consciousness_stability(),
        ]
        results += [self._run_custom_test(name, fn) for name, fn in self._tests.items()]

        suite.results = [r for r in results if r is not None]
        suite.total_duration_ms = (time.time() - t0) * 1000
        suite.passed = sum(1 for r in suite.results if r.score > 0)
        suite.failed = len(suite.results) - suite.passed
        return suite

    def _run_custom_test(self, name: str, fn: Callable) -> Optional[BenchmarkResult]:
        try:
            t0 = time.time()
            score = fn()
            return BenchmarkResult(
                name=name, score=score, unit="custom",
                duration_ms=(time.time() - t0) * 1000)
        except Exception as e:
            logger.debug("bench %s failed: %s", name, e)
            return BenchmarkResult(name=name, score=-1, unit="error")

    def _build_intent_tests(self):
        return [
            ("打开摄像头", "device_control"),
            ("查询今天的天气", "query"),
            ("帮我把音量调高两格", "device_control"),
            ("搜索最新的AI论文", "query"),
            ("启动系统自检", "device_control"),
            ("这个苹果是蓝色的", "statement"),
            ("你好", "statement"),
            ("今天几号", "query"),
            ("关闭浏览器", "device_control"),
            ("为什么天空是蓝色的", "question"),
            ("计算1024除以32", "query"),
            ("播放下一首歌", "device_control"),
            ("当前时间是多少", "query"),
            ("明天会下雨吗", "query"),
            ("帮我发一封邮件", "device_control"),
        ]

    def _build_entity_tests(self):
        return [
            ("打开摄像头", ["摄像头"]),
            ("查询今天的天气", ["天气"]),
            ("帮我把音量调高两格", ["音量"]),
            ("搜索最新的AI论文", ["AI", "论文"]),
            ("关闭浏览器", ["浏览器"]),
        ]

    def _bench_intent_accuracy(self) -> BenchmarkResult:
        try:
            from common.L4_1_models.cognitive.language.encoder import LanguageEncoder
            encoder = LanguageEncoder(embedding_dim=256)
        except Exception as e:
            logger.warning("_bench_intent_accuracy 执行失败: %s", e)
            return BenchmarkResult(name="intent_accuracy", score=-1, unit="error")

        correct = 0
        t0 = time.time()
        for text, expected in self._intent_tests:
            enc = encoder.encode(text)
            intent = enc.semantic_features.get('intent', '?')
            if intent == expected:
                correct += 1
        dt = (time.time() - t0) * 1000

        acc = correct / len(self._intent_tests) if self._intent_tests else 0
        return BenchmarkResult(
            name="intent_accuracy", score=acc, unit="acc",
            samples=len(self._intent_tests), duration_ms=dt,
            metadata={"correct": correct, "total": len(self._intent_tests)})

    def _bench_entity_extraction(self) -> BenchmarkResult:
        try:
            from common.L4_1_models.cognitive.language.encoder import LanguageEncoder
            encoder = LanguageEncoder(embedding_dim=256)
        except Exception as e:
            logger.warning("_bench_entity_extraction 执行失败: %s", e)
            return BenchmarkResult(name="entity_extraction", score=-1, unit="error")

        total_precision = 0.0
        total_recall = 0.0
        n = 0
        t0 = time.time()

        for text, expected_keywords in self._entity_tests:
            keywords = encoder.extract_keywords(text, top_n=10)
            extracted_str = ''.join(keywords)
            expected = [w.lower() for w in expected_keywords]

            tp = 0
            for ew in expected:
                if ew in extracted_str:
                    tp += 1

            precision = tp / len(keywords) if keywords else 0
            recall = tp / len(expected) if expected else 0
            total_precision += precision
            total_recall += recall
            n += 1

        dt = (time.time() - t0) * 1000
        avg_p = total_precision / n if n else 0
        avg_r = total_recall / n if n else 0
        f1 = (2 * avg_p * avg_r / (avg_p + avg_r + 1e-9)) if n > 0 else 0
        return BenchmarkResult(
            name="entity_extraction", score=f1, unit="f1",
            samples=n, duration_ms=dt,
            metadata={"avg_precision": avg_p, "avg_recall": avg_r})

    def _bench_text_coherence(self) -> BenchmarkResult:
        try:
            from common.L4_0_engines.infra.output.unified.output.pipeline import UnifiedOutputPipeline
            pipe = UnifiedOutputPipeline()
        except Exception as e:
            logger.warning("_bench_text_coherence 执行失败: %s", e)
            return BenchmarkResult(name="text_coherence", score=-1, unit="error")

        texts = [
            ("打开摄像头", "打", 0.7),
            ("查询天气", "查", 0.7),
            ("苹果是红色的", "苹", 0.7),
        ]

        passed = 0
        t0 = time.time()
        for text, entity, energy in texts:
            try:
                tr = pipe.text(text, active_entity=entity, energy=energy)
                val = tr.output_params.get('validation', {})
                if val.get('passed', False):
                    passed += 1
            except Exception as e:
                logger.warning("_bench_text_coherence 执行失败: %s", e)
        dt = (time.time() - t0) * 1000

        coherence = passed / len(texts) if texts else 0
        return BenchmarkResult(
            name="text_coherence", score=coherence, unit="pass_rate",
            samples=len(texts), duration_ms=dt)

    def _bench_text_generation_ppl(self) -> BenchmarkResult:
        try:
            import torch
            import torch.nn.functional as F
            from common.L5_2_services.self_optimizing.base import get_model
            model = get_model()
            model.eval()
        except Exception as e:
            logger.warning("_bench_text_generation_ppl 执行失败: %s", e)
            return BenchmarkResult(name="text_generation_ppl", score=-1, unit="error")

        test_texts = [
            ("the system detected a camera in the room", [12, 88, 203, 71, 45, 330, 12, 88, 203]),
            ("user asked to adjust the sensor with high", [45, 156, 290, 71, 45, 330, 12, 88, 203]),
            ("processing data from visual stream at time", [12, 88, 203, 71, 45, 330, 12, 88, 203]),
        ]

        total_loss = 0.0
        total_tokens = 0
        t0 = time.time()

        for text, token_ids in test_texts:
            valid_ids = [t for t in token_ids if t < 500]
            if len(valid_ids) < 3:
                continue
            input_ids = torch.tensor([valid_ids[:-1]], dtype=torch.long)
            target_ids = torch.tensor([valid_ids[1:]], dtype=torch.long)

            with torch.no_grad():
                logits = model.lm_forward(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, 500),
                    target_ids.reshape(-1),
                    reduction='sum')
                total_loss += loss.item()
                total_tokens += target_ids.numel()

        dt = (time.time() - t0) * 1000
        ppl = float(np.exp(total_loss / max(total_tokens, 1)))
        return BenchmarkResult(
            name="text_generation_ppl", score=ppl, unit="ppl",
            samples=total_tokens, duration_ms=dt,
            metadata={"total_loss": total_loss, "total_tokens": total_tokens})

    def _bench_inference_latency(self) -> BenchmarkResult:
        try:
            import torch
            from common.L5_2_services.self_optimizing.base import get_model
            model = get_model()
            model.eval()
        except Exception as e:
            logger.warning("_bench_inference_latency 执行失败: %s", e)
            return BenchmarkResult(name="inference_latency", score=-1, unit="error")

        tokens = torch.randint(0, 500, (1, 8))
        with torch.no_grad():
            model.forward(tokens)

        latencies = []
        for _ in range(20):
            with torch.no_grad():
                tokens = torch.randint(0, 500, (1, 8))
                t0 = time.time()
                model.forward(tokens)
                latencies.append((time.time() - t0) * 1000)

        avg_latency = float(np.mean(latencies))
        return BenchmarkResult(
            name="inference_latency", score=avg_latency, unit="ms",
            samples=20,
            metadata={"min_ms": float(np.min(latencies)),
                      "max_ms": float(np.max(latencies)),
                      "std_ms": float(np.std(latencies))})

    def _bench_inference_throughput(self) -> BenchmarkResult:
        try:
            import torch
            from common.L5_2_services.self_optimizing.base import get_model
            model = get_model()
            model.eval()
        except Exception as e:
            logger.warning("_bench_inference_throughput 执行失败: %s", e)
            return BenchmarkResult(name="inference_throughput", score=-1, unit="error")

        t0 = time.time()
        batch_count = 0
        with torch.no_grad():
            while (time.time() - t0) < 1.0:
                tokens = torch.randint(0, 500, (1, 8))
                model.forward(tokens)
                batch_count += 1
        elapsed = time.time() - t0

        tokens_per_sec = (batch_count * 8) / elapsed
        return BenchmarkResult(
            name="inference_throughput", score=tokens_per_sec, unit="tok/s",
            samples=batch_count,
            metadata={"batches": batch_count, "elapsed_s": elapsed,
                      "batch_size": 8})

    def _bench_consciousness_stability(self) -> BenchmarkResult:
        try:
            from common.L3_0_base.models_cognitive.cognitive.execution_loop import (
                CognitiveConsciousnessMatrix)
            from common.L4_0_engines.cognitive.integrations.bridges.hilbert.realtime import HilbertRealtimeBridge
        except Exception as e:
            logger.warning("_bench_consciousness_stability 执行失败: %s", e)
            return BenchmarkResult(name="consciousness_stability", score=-1, unit="error")

        bridge = HilbertRealtimeBridge(hilbert_dim=64, evo_dt=0.05)
        matrix = CognitiveConsciousnessMatrix(time_steps=20, entity_dim=128, relation_dim=64, state_dim=256)

        stabilities = []
        t0 = time.time()
        for _ in range(20):
            sensory = np.random.randn(256).astype(np.float32) * 0.3 + 0.5
            hib = bridge.feed(sensory)
            matrix.update(sensory, residual=True, residual_weight=hib.stability_factor * 0.25)
            stabilities.append(hib.stability_factor)
        dt = (time.time() - t0) * 1000

        mean_stability = float(np.mean(stabilities))
        std_stability = float(np.std(stabilities))
        score = mean_stability * (1.0 - std_stability)

        return BenchmarkResult(
            name="consciousness_stability", score=score, unit="stability",
            samples=20, duration_ms=dt,
            metadata={"mean_sf": mean_stability, "std_sf": std_stability,
                      "decoherences": bridge._decoherence_count,
                      "alerts": bridge._alert_count})


def run_benchmark_cli():
    benchmark = WholeBrainBenchmark()
    result = benchmark.run_all()
    print(result.summary())
    print()

    total_score = 0.0
    count = 0
    for r in result.results:
        if r.score >= 0:
            if r.unit in ("acc", "pass_rate", "f1", "stability"):
                total_score += r.score
                count += 1
            elif r.unit == "ppl" and r.score > 0:
                total_score += float(np.exp(-r.score / 100.0))
                count += 1
    if count > 0:
        print(f"  Overall Score: {total_score/count:.4f}  ({count} metrics)")
    return result


if __name__ == "__main__":
    run_benchmark_cli()

TiandaoBenchmark = WholeBrainBenchmark  # [品牌兼容] 旧名别名，指向同一类（新代码请用 WholeBrainBenchmark）
