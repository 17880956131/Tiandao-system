# -*- coding: utf-8 -*-
r"""
双线验证训练编排器 — 数据集学习 + 物理环境感知 + 联网搜索验证

数据流:
  Line 1 (数据集线):
    data/datasets/ 扫描 → text_to_feature → [128维] → TripleLineVerification

  Line 2 (物理+网络线):
    capture_sensory() → physical_feature [128维]
    RealWebFetcher → web_attributes → web_feature [128维]
    → physical+web 融合为 Line-2 特征

  Cross Validation:
    cos_sim(Line1, Line2) + TripleLineVerification.verify()
    → consistency_score → loss = 1.0 - consistency_score

与现有模块关系:
  - 包装 PhysicalDataTrainer.step() 增强
  - 接入 TripleLineVerification 做三向交叉验证
  - 使用 RealWebFetcher 联网搜索验证数据集概念
  - 输出增强报告到 logs/diagnostics/dual_line_training_report.json
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import traceback as _tb

from common.L5_2_services.unified.vocabulary.manager.trainer import get_physical_trainer
from common.L1_0_definitions.constants.path_constants import DIAGNOSTIC_DIR
from common.L5_2_services.orchestrators.dual.line.verification._types import (
    DualLineStepMetrics,
    DualLineReport
)

_logger = logging.getLogger("DualLineOrchestrator")


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.dot(a, b))
    nrm = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
    return max(0.0, dot / nrm)


def _pad_to_dim(arr: np.ndarray, dim: int = 128) -> np.ndarray:
    flat = arr.flatten().astype(np.float64)
    if flat.size >= dim:
        return flat[:dim]
    out = np.zeros(dim, dtype=np.float64)
    out[:flat.size] = flat
    return out


class WebSearchVerifier(BaseModule):
    r"""
    联网搜索验证器 — 封装 RealWebFetcher 作为训练验证源

    对每个数据集批次的概念在互联网上搜索对应属性，
    返回 web_feature 用于与数据集特征交叉验证。
    """

    def __init__(self, enable_web: bool = True, cache_size: int = 200):
        self._enable = enable_web
        self._cache: Dict[str, np.ndarray] = {}
        self._cache_size = cache_size
        self._query_count = 0
        self._fetcher: Any = None

    def fetch_attributes(self, concepts: List[str]) -> Tuple[np.ndarray, int]:
        """对概念列表联网搜索，返回聚合特征向量"""
        if not self._enable or not concepts:
            return np.zeros(128, dtype=np.float64), 0

        features: List[np.ndarray] = []
        queries = 0

        for concept in concepts[:3]:  # 每个批次最多查3个概念
            if concept in self._cache:
                features.append(self._cache[concept])
                continue
            feat = self._search_concept(concept)
            if feat is not None:
                queries += 1
                self._cache[concept] = feat
                if len(self._cache) > self._cache_size:
                    oldest = next(iter(self._cache))
                    del self._cache[oldest]
                features.append(feat)

        self._query_count += queries
        if not features:
            return np.zeros(128, dtype=np.float64), 0

        aggregated = np.mean(features, axis=0)
        nrm = np.linalg.norm(aggregated) or 1e-12
        return aggregated / nrm, queries

    def _search_concept(self, concept: str) -> Optional[np.ndarray]:
        """联网搜索单个概念 → 返回 128 维特征"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
        except ImportError:
            return self._local_fallback(concept)

        try:
            if self._fetcher is None:
                self._fetcher = RealWebFetcher()
            result = self._fetcher.fetch(concept)
        except Exception:
            return self._local_fallback(concept)

        summary = result.get("summary", "") if isinstance(result, dict) else str(result)
        if not summary:
            return self._local_fallback(concept)

        return self._text_to_feature(summary)

    @staticmethod
    def _text_to_feature(text: str, dim: int = 128) -> np.ndarray:
        """文本 → 128维哈希特征"""
        feat = np.zeros(dim, dtype=np.float64)
        for i, ch in enumerate(text[:1024]):
            idx = ((ord(ch) * 2654435761 + i * 1597334677) & 0x7FFFFFFF) % dim
            feat[idx] += 1.0 / (len(text[:1024]) + 1)
        total = float(np.sum(feat))
        if total > 0:
            feat /= total
        return feat

    @staticmethod
    def _local_fallback(concept: str) -> Optional[np.ndarray]:
        """无法联网时用词哈希作为回退"""
        return WebSearchVerifier._text_to_feature(concept)

    @property
    def query_count(self) -> int:
        return self._query_count


class DualLineTrainingOrchestrator(BaseModule):
    r"""(P37 审计：项目共61个Orchestrator类。DualLineTrainingOrchestrator是双线验证训练编排器，三条数据流入：Line1(数据集)+Line2a(物理)+Line2b(联网)，交叉验证训练。)

    双线验证训练编排器

    三条数据流入:
      Line 1 (数据集): data/datasets/ 扫描 → 文本特征
      Line 2a (物理): 摄像头/传感器 → 256维 → 128维池化
      Line 2b (联网): RealWebFetcher → 概念搜索 → 128维
      → Line2 = 0.6*physical + 0.4*web

    验证:
      TripleLineVerification.verify() 三向交叉验证
      cos_sim(Line1, Line2) 直接一致性
      loss = 1.0 - (0.4*cos_sim + 0.6*triple_overall)
    """

    def __init__(self, data_dir: str = "data",
                 enable_web_search: bool = True,
                 enable_triple_line: bool = True,
                 batch_size: int = 8,
                 dim: int = 128):
        self._data_dir = data_dir
        self._dim = dim
        self._batch_size = batch_size
        self._web_verifier = WebSearchVerifier(enable_web=enable_web_search)
        self._triple_verifier: Any = None
        self._enable_triple = enable_triple_line
        self._step_counter = 0
        self._history: List[DualLineStepMetrics] = []
        self._best_cross = 0.0
        self._trainer: Any = None

    def bind_trainer(self, trainer: Any) -> None:
        """绑定 PhysicalDataTrainer 实例"""
        self._trainer = trainer
        _logger.info("[DualLine] 已绑定 PhysicalDataTrainer")

    def run_step(self) -> DualLineStepMetrics:
        """执行单步双线验证训练"""
        if self._trainer is None:
            self.bind_trainer(get_physical_trainer())

        trainer = self._trainer
        sensory, src_label = trainer.capture_sensory()
        if sensory is None or (isinstance(sensory, np.ndarray) and sensory.size == 0):
            sensory = np.random.rand(self._dim).astype(np.float32) * 0.1
            src_label = "synthetic_降级"
        raw_items = trainer.load_dataset_batch(max_items=self._batch_size)
        items = [dict(i) if hasattr(i, 'items') else i
                 for i in (raw_items if isinstance(raw_items, list) else [])]
        if not items:
            _logger.info("[DualLine] 无数据集样本，跳过")
            metrics = DualLineStepMetrics(
                step=self._step_counter, sensory_source=src_label,
                timestamp=datetime.now().isoformat(timespec="seconds"),
                loss=1.0,
            )
            self._history.append(metrics)
            return metrics
        # 安全化: 确保每个 item 的 text/category 是字符串
        for it in items:
            for key in ("text", "category"):
                val = it.get(key, "")
                if isinstance(val, np.ndarray):
                    it[key] = str(val.flatten()[:20].tolist())
                elif isinstance(val, bytes):
                    it[key] = val.decode("utf-8", errors="replace")
                elif not isinstance(val, str):
                    it[key] = str(val)
        sensory = np.asarray(sensory, dtype=np.float64)

        self._step_counter += 1
        metrics = DualLineStepMetrics(
            step=self._step_counter,
            sensory_source=src_label,
            timestamp=datetime.now().isoformat(timespec="seconds"),
        )

        # ── Line 1: 数据集特征 ──
        line1_features = self._build_line1(sensory, items)
        line1_score = self._line1_quality(line1_features)
        metrics.line1_dataset_score = round(line1_score, 4)

        # ── Line 2a: 物理环境特征 ──
        if sensory is None:
            sensory = np.zeros(self._dim, dtype=np.float64)
        physical_feat = _pad_to_dim(sensory, self._dim)
        metrics.line2_physical_score = round(
            float(np.linalg.norm(physical_feat)) / (self._dim ** 0.5), 4)

        # ── Line 2b: 联网搜索验证 ──
        concepts = self._extract_concepts(items)
        web_feat, web_queries = self._web_verifier.fetch_attributes(concepts)
        metrics.line2_web_score = round(
            float(np.linalg.norm(web_feat)), 4) if web_queries > 0 else 0.0
        metrics.web_queries_made = web_queries

        # ── Line 2 融合 ──
        line2_combined = 0.6 * physical_feat + 0.4 * web_feat
        line2_nrm = np.linalg.norm(line2_combined) or 1e-12
        line2_combined = line2_combined / line2_nrm

        # ── 交叉验证: 余弦相似度 ──
        line1_aggregated = self._aggregate_features(line1_features)
        cos_consistency = _cos_sim(line1_aggregated, line2_combined)

        # ── 三线验证 (可选) ──
        triple_result: Dict[str, Any] = {}
        if self._enable_triple:
            triple_result = self._run_triple_check(
                line1_aggregated, line2_combined)
            triple_sim = triple_result.get("overall_similarity", cos_consistency)
        else:
            triple_sim = cos_consistency

        # ── 融合分数 ──
        overall = 0.4 * cos_consistency + 0.6 * triple_sim
        metrics.cross_consistency = round(overall, 4)
        metrics.triple_line_result = triple_result
        metrics.loss = round(1.0 - overall, 4)
        metrics.dataset_categories = [i.get("category", "unknown")
                                       for i in items[:5]]

        # ── 更新最佳 ──
        if overall > self._best_cross:
            self._best_cross = overall

        # ── 调用底层训练器的 step() 保持兼容 ──
        try:
            trainer._step_counter = self._step_counter
            trainer.step()
        except Exception as e:
            _logger.debug("run_step 操作失败: %s", e)

        if overall < 0.5 and sensory is not None:
            try:
                inconsistency_signal = (1.0 - overall) * self._dim
                padded = np.zeros(self._dim, dtype=np.float32)
                arr = np.asarray(sensory, dtype=np.float32).flatten()
                padded[:min(len(arr), self._dim)] = arr[:min(len(arr), self._dim)]
                noisy = padded + np.random.randn(self._dim).astype(np.float32) * 0.01 * inconsistency_signal
                trainer.train_step(noisy)
                if hasattr(trainer, 'train_step'):
                    ns = np.clip(inconsistency_signal / self._dim, 0.01, 0.5)
                    trainer._lr = max(0.0001, min(0.05, trainer._lr * (1.0 + ns)))
            except Exception as e:
                _logger.debug("run_step 操作失败: %s", e)

        self._history.append(metrics)
        if len(self._history) > 500:
            self._history = self._history[-500:]

        _logger.info(
            "[DualLine Step %d] L1=%.3f L2p=%.3f L2w=%.3f " +
            "cos=%.3f triple=%.3f cross=%.3f loss=%.3f web=%d",
            self._step_counter,
            metrics.line1_dataset_score, metrics.line2_physical_score,
            metrics.line2_web_score, cos_consistency, triple_sim,
            overall, metrics.loss, web_queries,
        )

        return metrics

    def run_training(self, max_steps: int = 30) -> DualLineReport:
        """执行多步双线验证训练"""
        start = time.time()
        report = DualLineReport(start_time=datetime.now().isoformat(timespec="seconds"))

        for _ in range(max_steps):
            try:
                metrics = self.run_step()
                report.steps.append(metrics)
            except Exception as e:
                _logger.error("[DualLine] 训练步异常: %s", str(e)[:80])
                _logger.error("[DualLine] Traceback: %s",
                              _tb.format_exc()[-400:])
                time.sleep(0.5)
                continue
            time.sleep(0.3)

        # 汇总统计
        if report.steps:
            crosses = [s.cross_consistency for s in report.steps]
            losses = [s.loss for s in report.steps]
            report.total_steps = len(report.steps)
            report.avg_cross_consistency = round(float(np.mean(crosses)), 4)
            report.best_cross_consistency = self._best_cross
            report.avg_loss = round(float(np.mean(losses)), 4)
            report.web_queries_total = sum(s.web_queries_made for s in report.steps)

            passed = sum(1 for s in report.steps
                         if s.triple_line_result.get("passed", False))
            report.triple_checks_passed = passed
            report.triple_checks_total = sum(
                1 for s in report.steps if s.triple_line_result)

        report.end_time = datetime.now().isoformat(timespec="seconds")
        self._save_report(report)
        _logger.info("[DualLine] 训练完成: %d步 avg=%.4f best=%.4f web=%d",
                     report.total_steps, report.avg_cross_consistency,
                     report.best_cross_consistency, report.web_queries_total)
        return report

    # ── Line 1: 数据集特征构建 ──

    def _build_line1(self, sensory: Optional[np.ndarray],
                     items: List[Dict[str, Any]]) -> List[np.ndarray]:
        features: List[np.ndarray] = []
        for item in items:
            text = str(item.get("text", ""))
            if len(text) < 2:
                continue
            try:
                from common.L5_2_services.unified.vocabulary.manager.trainer import text_to_feature
                feat = text_to_feature(text, dim=self._dim)
            except ImportError:
                feat = WebSearchVerifier._text_to_feature(text, self._dim)
            features.append(feat)
        return features

    def _line1_quality(self, features: List[np.ndarray]) -> float:
        if len(features) < 2:
            return 0.0
        sims = []
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                sims.append(_cos_sim(features[i], features[j]))
        return float(np.mean(sims))

    # ── 概念提取 ──

    @staticmethod
    def _extract_concepts(items: List[Dict[str, Any]]) -> List[str]:
        concepts: List[str] = []
        seen: set = set()
        for item in items:
            category = str(item.get("category", ""))
            if category and category not in seen and len(category) > 1 and category != "unknown":
                concepts.append(category)
                seen.add(category)
            text = str(item.get("text", ""))
            if text:
                words = [w for w in text.split() if len(w) > 2 and w.isalpha()]
                for w in words[:2]:
                    if w not in seen:
                        concepts.append(w)
                        seen.add(w)
        return concepts[:8]

    # ── 三线验证 ──

    def _run_triple_check(self, line1: np.ndarray,
                          line2: np.ndarray) -> Dict[str, Any]:
        try:
            if self._triple_verifier is None:
                from common.L4_1_models.cognitive.triple.line.verification import (
                    TripleLineVerification,
                )
                self._triple_verifier = TripleLineVerification(threshold=0.5)

            from common.L1_0_definitions.types.verification_types import (
                VerificationResult, VerificationLineType,
            )
            r1 = VerificationResult(
                line_type=VerificationLineType.COGNITIVE_FREQUENCY,
                result_vector=line1, confidence=0.6, metadata={"source": "dataset"},
            )
            r2 = VerificationResult(
                line_type=VerificationLineType.KNOWLEDGE_GRAPH,
                result_vector=line2, confidence=0.6, metadata={"source": "physical_web"},
            )
            r3 = self._triple_verifier.encode_circuit_result(
                np.stack([line1[:128], line2[:128]], axis=0),
                confidence=0.7)
            check = self._triple_verifier.verify(r1, r2, r3)
            return {
                "passed": check.passed,
                "overall_similarity": round(check.overall_similarity, 4),
                "line_similarities": check.line_similarities,
                "contradictions": check.contradictions[:3],
                "vote": check.vote,
            }
        except Exception as e:
            return {"passed": False, "error": str(e)[:80], "overall_similarity": 0.0}

    # ── 特征聚合 ──

    @staticmethod
    def _aggregate_features(features: List[np.ndarray]) -> np.ndarray:
        if not features:
            return np.zeros(128, dtype=np.float64)
        return np.mean(features, axis=0)

    # ── 报告保存 ──

    def _save_report(self, report: DualLineReport) -> str:
        report_path = str(DIAGNOSTIC_DIR / "dual_line_training_report.json")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)

        steps_data = []
        for s in report.steps[-50:]:
            steps_data.append({
                "step": s.step,
                "line1_dataset_score": s.line1_dataset_score,
                "line2_physical_score": s.line2_physical_score,
                "line2_web_score": s.line2_web_score,
                "cross_consistency": s.cross_consistency,
                "loss": s.loss,
                "web_queries": s.web_queries_made,
                "triple_passed": s.triple_line_result.get("passed", False),
                "sensory_source": s.sensory_source,
                "categories": s.dataset_categories[:5],
            })

        data = {
            "version": "2.0.0",
            "start_time": report.start_time,
            "end_time": report.end_time,
            "total_steps": report.total_steps,
            "avg_cross_consistency": report.avg_cross_consistency,
            "best_cross_consistency": report.best_cross_consistency,
            "avg_loss": report.avg_loss,
            "web_queries_total": report.web_queries_total,
            "triple_checks_passed": report.triple_checks_passed,
            "triple_checks_total": report.triple_checks_total,
            "steps": steps_data,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return report_path


# ═══════════════════════════════════════════════════════
# 5. 便捷入口
# ═══════════════════════════════════════════════════════


def create_dual_line_orchestrator(
    enable_web: bool = True,
    enable_triple: bool = True,
    data_dir: str = "data",
) -> DualLineTrainingOrchestrator:
    return DualLineTrainingOrchestrator(
        data_dir=data_dir,
        enable_web_search=enable_web,
        enable_triple_line=enable_triple,
    )


def run_dual_line_training(
    max_steps: int = 30,
    enable_web: bool = True,
    enable_triple: bool = True,
) -> DualLineReport:
    orchestrator = create_dual_line_orchestrator(
        enable_web=enable_web, enable_triple=enable_triple)
    orchestrator.bind_trainer(get_physical_trainer())
    return orchestrator.run_training(max_steps=max_steps)


__all__ = [
    "DualLineTrainingOrchestrator",
    "WebSearchVerifier",
    "DualLineStepMetrics",
    "DualLineReport",
    "create_dual_line_orchestrator",
    "run_dual_line_training",
]

def get_dual_line_verification_orchestrator():
    return None
