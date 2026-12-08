# -*- coding: utf-8 -*-
"""
PhysicalDataTrainer 核心逻辑子模块

职责：
  - DatasetSource: 扫描 data/ 目录下的数据集文件并加载
  - PhysicalDataTrainer: 主训练器类（capture_sensory 由 physics 模块注入）
"""
from __future__ import annotations

# 提升归位记录（2026-07-07，P4-4b）：
#   原位置: common.L2_0_tools.training.physical.data_storage.trainer.core
#   新位置: common.L4_0_engines.infra.training.physical.data_trainer  (本文件)
#   原因:   BaseModule 子类是行为类（训练器/数据集加载器，有完整生命周期），应在 L4 引擎层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

from common.L3_0_base import BaseModule
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent  # [P494] 补齐继承基类导入（否则 NameError）

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.types.physical.data_storage.trainer.types import (
    TrainerReport,
    TrainStepMetrics,
    text_to_feature,
)

_logger = logging.getLogger("PhysicalDataTrainer")
_l = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据集加载器
# ---------------------------------------------------------------------------

class DatasetSource(BaseModule):
    """扫描 data/ 目录下的数据集文件并加载成可训练样本。"""

    def __init__(self, project_root: str):
        self._project_root = project_root
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
        self._discovered: Dict[str, List[str]] = {}

    def discover(self) -> Dict[str, List[str]]:
        """发现 data/ 目录下所有可用的数据集文件。"""
        data_root = os.path.join(self._project_root, "data")
        if not os.path.isdir(data_root):
            _logger.warning("[Dataset] data/ 目录不存在: %s", data_root)
            return self._discovered

        patterns = (".parquet", ".jsonl", ".json", ".csv")
        self._discovered = {}

        for root, _, files in os.walk(data_root):
            rel = os.path.relpath(root, data_root).lower()
            skip_tokens = ("weights", "snapshots", "states", "backup")
            if any(tok in rel for tok in skip_tokens):
                continue
            for f in files:
                if f.lower().endswith(patterns):
                    category = os.path.basename(root) or "root"
                    full = os.path.join(root, f)
                    self._discovered.setdefault(category, []).append(full)
        _logger.info(
            "[Dataset] 发现 %d 个分类，共 %d 个数据集文件",
            len(self._discovered),
            sum(len(v) for v in self._discovered.values()),
        )
        return self._discovered

    def load_category(self, category: str, max_items: int = 50) -> List[Dict[str, Any]]:
        """加载指定分类下的样本。"""
        files = self._discovered.get(category, [])
        if category in self._cache:
            return self._cache[category][:max_items]

        items: List[Dict[str, Any]] = []
        for fp in files:
            try:
                loaded = self._load_file(fp)
                if loaded:
                    items.extend(loaded)
                    if len(items) >= max_items:
                        break
            except Exception as exc:
                _logger.debug("[Dataset] 加载失败 %s: %s", fp, exc)
        self._cache[category] = items[:max_items]
        return self._cache[category]

    def _load_file(self, filepath: str) -> Optional[List[Dict[str, Any]]]:
        name = os.path.basename(filepath).lower()
        if name.endswith(".parquet"):
            return self._load_parquet(filepath)
        if name.endswith(".jsonl"):
            return self._load_jsonl(filepath)
        if name.endswith(".json"):
            return self._load_json(filepath)
        if name.endswith(".csv"):
            return self._load_csv(filepath)
        return None

    @staticmethod
    def _load_parquet(filepath: str) -> List[Dict[str, Any]]:
        try:
            import pandas as pd
            df = pd.read_parquet(filepath)
            records = df.to_dict(orient="records")
            return [{"text": json.dumps(r, ensure_ascii=False, default=str),
                     "source": filepath} for r in records]
        except Exception as e:
            _logger.debug("parquet load skip: %s", e)
            return []

    @staticmethod
    def _load_jsonl(filepath: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    text = rec.get("prompt") or rec.get("text") or json.dumps(
                        rec, ensure_ascii=False, default=str
                    )
                    out.append({"text": str(text), "source": filepath})
                except json.JSONDecodeError as e:
                    _logger.warning("_load_jsonl 执行失败: %s", e)
                    continue
        return out

    @staticmethod
    def _load_json(filepath: str) -> List[Dict[str, Any]]:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return [{"text": json.dumps(r, ensure_ascii=False, default=str),
                         "source": filepath} for r in data]
            if isinstance(data, dict):
                return [{"text": json.dumps(data, ensure_ascii=False, default=str),
                         "source": filepath}]
        except Exception as e:
            _l.debug("pdt-1: %s", e)
        return []

    @staticmethod
    def _load_csv(filepath: str) -> List[Dict[str, Any]]:
        try:
            import csv
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                return [{"text": json.dumps(row, ensure_ascii=False),
                         "source": filepath} for row in reader]
        except Exception as e:
            _logger.debug("csv load skip: %s", e)
            return []


# ---------------------------------------------------------------------------
# 主训练器
# ---------------------------------------------------------------------------

class PhysicalDataTrainer(BaseTrainableComponent, BaseModule):
    """物理环境 + 数据集 同步双向验证训练器（已改造为 TrainableComponent）

    [P346] 新增 train_step() 统一训练接口
    """

    def get_component_name(self) -> str:
        return "physical_data"

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """统一训练接口：占位实现，实际训练逻辑在 run() 中（过渡期）"""
        return TrainStepResult(loss=torch.tensor(0.0, requires_grad=True), metrics={})

    _instance: Optional["PhysicalDataTrainer"] = None

    def __init__(self, project_root: Optional[str] = None, config: Optional[Dict[str, Any]] = None):
        super().__init__()  # BaseTrainableComponent(ABC, nn.Module)，不设 _initialized
        BaseModule.__init__(self)  # [P494] 确保 _initialized 等生命周期属性（MRO 不会自动到 BaseModule）
        self._project_root = project_root or self._infer_project_root()
        self._config = config or {}
        self._max_steps = int(self._config.get("max_steps", 50))
        self._batch_size = int(self._config.get("batch_size", 8))
        self._consistency_threshold = float(self._config.get("consistency_threshold", 0.15))
        self._sleep_between_steps = float(self._config.get("sleep_between_steps", 1.0))

        self._core_model: Optional[Any] = None
        self._optimizer: Optional[Any] = None

        self._dataset_source = DatasetSource(self._project_root)
        self._report = TrainerReport(start_time=datetime.now().isoformat(timespec="seconds"))
        self._step_counter = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._consistency_history: deque = deque(maxlen=10)
        self._force_synthetic = False
        self._last_sensory: Optional[np.ndarray] = None
        self._last_sensory_touch: Optional[np.ndarray] = None  # [P494] 订阅回调 touch 帧缓存

        self._dataset_source.discover()

    def _on_pool_frame(self, sensor_frame):
        """[P494] 订阅管道回调：接收 camera/rgb 帧 → 缓存供物理一致性训练。"""
        try:
            data = getattr(sensor_frame, "data", None)
            if data is None:
                return
            with self._lock:
                self._last_sensory = np.asarray(data)
        except Exception as e:
            _logger.debug("[Trainer] on_pool_frame: %s", e)

    def _on_pool_touch(self, sensor_frame):
        """[P494] 订阅管道回调：接收 touch/coord 帧 → 缓存供物理一致性训练。"""
        try:
            data = getattr(sensor_frame, "data", None)
            if data is None:
                return
            with self._lock:
                self._last_sensory_touch = np.asarray(data)
        except Exception as e:
            _logger.debug("[Trainer] on_pool_touch: %s", e)

    # [P494] 订阅配置声明了 _on_perception_frame/_on_perception_touch 但类未实现
    # → 订阅失败 warning（写了≠接上）。真接上：复用 _on_pool_frame/_on_pool_touch 的缓存逻辑。
    def _on_perception_frame(self, sensor_frame):
        try:
            data = getattr(sensor_frame, "data", None)
            if data is None:
                return
            with self._lock:
                self._last_sensory = np.asarray(data)
        except Exception as e:
            _logger.debug("[Trainer] on_perception_frame: %s", e)

    def _on_perception_touch(self, sensor_frame):
        try:
            data = getattr(sensor_frame, "data", None)
            if data is None:
                return
            with self._lock:
                self._last_sensory_touch = np.asarray(data)
        except Exception as e:
            _logger.debug("[Trainer] on_perception_touch: %s", e)

    def set_core_model(self, model: Any, optimizer: Optional[Any] = None) -> None:
        if model is None:
            _logger.warning("[Trainer] set_core_model: model is None, 跳过")
            return

        self._core_model = model
        if optimizer is None:
            try:
                import torch
                self._optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                _logger.info("[Trainer] 主模型已注入，优化器=Adam(lr=1e-4)")
            except Exception as e:
                _logger.warning("[Trainer] 优化器创建失败: %s", e)
        else:
            try:
                self._optimizer = optimizer
                opt_name = getattr(type(optimizer), '__name__', 'Unknown')
                _logger.info("[Trainer] 主模型已注入，优化器=%s", opt_name)
            except Exception as e:
                self._optimizer = optimizer
                _logger.info("[Trainer] 主模型已注入 (优化器已挂载)")

        try:
            import torch
            self._lr_scheduler = torch.optim.lr_scheduler.StepLR(
                self._optimizer, step_size=10, gamma=0.7
            )
            _logger.info("[Trainer] 学习率衰减已启用: StepLR(step_size=10, gamma=0.7)")
        except Exception as e:
            self._lr_scheduler = None

        self._grad_accum_steps = int(self._config.get("grad_accum_steps", 4))
        self._grad_accum_counter = 0

    @classmethod
    def get_instance(cls, project_root: Optional[str] = None) -> "PhysicalDataTrainer":
        if cls._instance is None:
            cls._instance = cls(project_root=project_root)
        return cls._instance

    def as_data_provider(self):
        return self

    @staticmethod
    def _infer_project_root() -> str:
        here = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.dirname(os.path.dirname(os.path.dirname(here)))
        if os.path.isdir(os.path.join(candidate, "data")):
            return candidate
        for _ in range(5):
            here = os.path.dirname(here)
            if os.path.isfile(os.path.join(here, "src", "tiandao",
                                           "system", "tiandao_system.py")):
                return here
        return os.getcwd()

    def load_dataset_batch(self, max_items: int = 8) -> List[Dict[str, Any]]:
        categories = list(self._dataset_source._discovered.keys())
        if not categories:
            self._dataset_source.discover()
            categories = list(self._dataset_source._discovered.keys())
        if not categories:
            return []

        items: List[Dict[str, Any]] = []
        for cat in categories:
            batch = self._dataset_source.load_category(cat, max_items=max_items)
            for item in batch:
                item["category"] = cat
            items.extend(batch)
            if len(items) >= max_items:
                break
        return items[:max_items]

    def build_sync_sample(
        self,
        sensory_feature: np.ndarray,
        dataset_items: List[Dict[str, Any]],
        src_label: str = "",
    ) -> List[Tuple[np.ndarray, np.ndarray, str, str]]:
        samples: List[Tuple[np.ndarray, np.ndarray, str, str]] = []
        if sensory_feature is None or not dataset_items:
            return samples

        is_synthetic = src_label == "synthetic"

        if not is_synthetic:
            sensory = sensory_feature.copy()
            if sensory.ndim > 1:
                sensory = sensory.flatten()
            if sensory.size >= 128:
                sensory = sensory[:128]
            else:
                sensory = np.pad(sensory, (0, 128 - sensory.size), mode="constant").astype(np.float32)

        for item in dataset_items:
            text = item.get("text", "")
            text_feat = text_to_feature(text, dim=128)
            category = item.get("category", os.path.basename(item.get("source", "unknown")))

            if is_synthetic:
                noise = np.random.default_rng(abs(hash(text)) % (2**31)).normal(0, 0.03, 128).astype(np.float32)
                sensory = text_feat + noise
                norm = np.linalg.norm(sensory) or 1e-6
                sensory = sensory / norm

            samples.append((text_feat, sensory, category, item.get("source", "unknown")))
        return samples

    def step(self) -> Optional[TrainStepMetrics]:
        sensory, src_label = self.capture_sensory()
        items = self.load_dataset_batch(max_items=self._batch_size)
        if not items:
            _logger.info("[Step] 无可加载数据集样本，跳过本步")
            return None

        samples = self.build_sync_sample(sensory, items, src_label)
        if not samples:
            return None

        cos_scores = []
        for text_feat, phys, category, _ in samples:
            dot = float(np.dot(text_feat, phys))
            nrm = (np.linalg.norm(text_feat) * np.linalg.norm(phys)) or 1e-6
            cos_scores.append(max(0.0, dot / nrm))

        forward_score = float(np.mean(cos_scores)) if cos_scores else 0.0

        sensory_consistency = 0.0
        if self._last_sensory is not None and sensory is not None:
            dot = float(np.dot(self._last_sensory, sensory))
            nrm = (np.linalg.norm(self._last_sensory) * np.linalg.norm(sensory)) or 1e-6
            sensory_consistency = max(0.0, min(1.0, dot / nrm))
        self._last_sensory = sensory.copy() if sensory is not None else None

        cycle_score = 0.5 * forward_score + 0.5 * sensory_consistency

        self._consistency_history.append(cycle_score)
        if src_label != "synthetic":
            if not self._force_synthetic and len(self._consistency_history) >= 10:
                low_count = sum(1 for s in self._consistency_history if s < 0.02)
                if low_count >= 10:
                    self._force_synthetic = True
                    self._synthetic_step_counter = 0
                    _logger.warning("[Trainer] 一致性连续 %d步 < 0.02, 强制切换到synthetic模式", low_count)
            if self._force_synthetic:
                self._synthetic_step_counter = getattr(self, '_synthetic_step_counter', 0) + 1
            if self._force_synthetic:
                exit_ok = self._synthetic_step_counter >= 10
                if not exit_ok:
                    recent = list(self._consistency_history)[-3:]
                    exit_ok = len(recent) >= 3 and all(s > 0.15 for s in recent)
                if exit_ok:
                    self._force_synthetic = False
                    self._synthetic_step_counter = 0
                    _logger.info("[Trainer] 一致性恢复 (%.3f avg), 退出 synthetic 模式",
                                sum(recent) / len(recent) if recent else 0)

        try:
            from common.L4_0_engines.desktop.mano.engine import BidirectionalValidator
            validator = BidirectionalValidator()
            intents = " ".join([i.get("text", "")[:80] for i in items[:3]])
            pred_action = f"training_attention_consistency_{forward_score:.3f}"
            recon_intent = f"dataset_{len(items)}_samples"
            bc_score = validator.cycle_consistency(intents, pred_action, recon_intent)
            if bc_score > 0.01:
                cycle_score = bc_score
        except Exception as e:
            _logger.debug("bi_validator skip: %s", e)

        model_recon_loss = 0.0
        model_latent_norm = 0.0
        model_trained = False

        if self._core_model is not None and sensory is not None:
            try:
                import torch
                sensory_tensor = torch.from_numpy(sensory[:256]).float()
                if sensory_tensor.size(0) < 256:
                    sensory_tensor = torch.cat([
                        sensory_tensor,
                        torch.zeros(256 - sensory_tensor.size(0))
                    ])
                # [VISION-WIRE/规则R] 原 :445 向真实 sensory 注入 randn_like 噪声造训练
                # 信号，已移除（禁 randn/合成噪声）。noise_std 配置键保留兼容，但不再据此
                # 加噪；真实向量原样进模型。原值注释：noise_std = sensory_noise_std(默认0.01)
                sensory_tensor = sensory_tensor.unsqueeze(0)

                # [P370] 迁移到标准 train_step 接口
                if hasattr(self._core_model, 'train_step') and callable(getattr(self._core_model, 'train_step')):
                    _batch = {"sensory_features": sensory_tensor}
                    _result = self._core_model.train_step(_batch, self._global_step)
                    _loss = _result.total_loss() if hasattr(_result, 'total_loss') else _result
                    model_recon_loss = float(_loss.item()) if hasattr(_loss, 'item') else float(_loss)
                    model_latent_norm = getattr(_result, 'metrics', {}).get('latent_norm', 0.0) if hasattr(_result, 'metrics') else 0.0
                else:
                    train_result = self._core_model.train_sensory_step(sensory_tensor)
                    model_recon_loss = train_result.get("recon_loss", 0.0)
                    model_latent_norm = train_result.get("latent_norm", 0.0)
                model_trained = True

                if self._optimizer is not None:
                    self._grad_accum_counter += 1
                    if self._grad_accum_counter >= self._grad_accum_steps:
                        self._optimizer.step()
                        if getattr(self, '_lr_scheduler', None) is not None:
                            self._lr_scheduler.step()
                        self._optimizer.zero_grad()
                        self._grad_accum_counter = 0

                _logger.info(
                    "[Step] 主模型训练: recon_loss=%.4f latent_norm=%.4f",
                    model_recon_loss, model_latent_norm
                )
            except Exception as e:
                _logger.warning("[Step] 主模型训练失败: %s", str(e)[:80])

        latent_norm_delta = abs(model_latent_norm - getattr(self, '_last_latent_norm', 0.0))
        self._last_latent_norm = model_latent_norm
        loss = model_recon_loss * 2.0 + latent_norm_delta * 0.001
        accuracy = max(0.0, min(1.0, cycle_score))
        backward_score = sensory_consistency

        self._step_counter += 1
        metrics = TrainStepMetrics(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            step=self._step_counter,
            loss=float(loss),
            accuracy=float(accuracy),
            cycle_consistency=float(cycle_score),
            forward_score=float(forward_score),
            backward_score=float(backward_score),
            dataset_name=", ".join(set(i.get("category", "unknown") for i in items)),
            sensory_source=src_label,
            sample_count=len(samples),
            model_recon_loss=model_recon_loss,
            model_latent_norm=model_latent_norm,
            model_trained=model_trained,
        )
        self._record_metrics(metrics)
        _logger.info(
            "[Step %d] 一致性=%.3f loss=%.3f 样本=%d source=%s model_trained=%s",
            self._step_counter, cycle_score, loss, len(samples), src_label, model_trained,
        )
        try:
            from common.L2_0_tools.training.telemetry import get_telemetry
            get_telemetry().update_train_step(
                self._step_counter, float(loss), float(cycle_score),
                src_label, len(samples),
            )
        except Exception as e:
            _l.debug("pdt-5: %s", e)
        return metrics

    def run_training(self, max_steps: Optional[int] = None) -> TrainerReport:
        steps = max_steps if max_steps is not None else self._max_steps
        _logger.info("[Trainer] 开始训练循环，目标 %d 步", steps)
        for _ in range(steps):
            try:
                self.step()
            except Exception as exc:
                msg = f"训练步异常: {exc}"
                _logger.warning("[Trainer] %s", msg)
                self._report.errors.append(msg)
            time.sleep(self._sleep_between_steps)

        self._report.end_time = datetime.now().isoformat(timespec="seconds")
        self._finalize_report()
        self._write_report()
        _logger.info(
            "[Trainer] 完成: %d 步, 平均一致性=%.3f, 最佳一致性=%.3f",
            self._report.total_steps, self._report.avg_consistency,
            self._report.best_consistency,
        )
        return self._report

    def start_background(self, interval_s: float = 5.0) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._bg_loop, args=(interval_s,), daemon=True,
        )
        self._thread.start()
        _logger.info("[Trainer] 后台训练已启动 interval=%.1fs", interval_s)

    def stop_background(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._write_report()
        _logger.info("[Trainer] 后台训练已停止")

    def _bg_loop(self, interval_s: float) -> None:
        while self._running:
            try:
                self.step()
            except Exception as exc:
                _logger.debug("[Trainer] bg step error: %s", exc)
            time.sleep(interval_s)
            if self._step_counter % 10 == 0:
                self._write_report()

    def _record_metrics(self, m: TrainStepMetrics) -> None:
        with self._lock:
            self._report.total_steps += 1
            self._report.total_samples += m.sample_count
            self._report.dataset_counts[m.dataset_name] = (
                self._report.dataset_counts.get(m.dataset_name, 0) + m.sample_count
            )
            self._report.sensory_counts[m.sensory_source] = (
                self._report.sensory_counts.get(m.sensory_source, 0) + 1
            )
            self._report.history.append({
                "step": m.step,
                "loss": round(m.loss, 4),
                "accuracy": round(m.accuracy, 4),
                "cycle_consistency": round(m.cycle_consistency, 4),
                "dataset": m.dataset_name,
                "sensory": m.sensory_source,
                "samples": m.sample_count,
                "model_recon_loss": round(m.model_recon_loss, 4),
                "model_latent_norm": round(m.model_latent_norm, 4),
                "model_trained": m.model_trained,
            })
            if m.cycle_consistency > self._report.best_consistency:
                self._report.best_consistency = m.cycle_consistency

    def _finalize_report(self) -> None:
        if not self._report.history:
            return
        losses = [h["loss"] for h in self._report.history]
        cons = [h["cycle_consistency"] for h in self._report.history]
        self._report.avg_loss = float(np.mean(losses))
        self._report.avg_consistency = float(np.mean(cons))

    def _write_report(self) -> str:
        self._finalize_report()
        out_dir = os.path.join(self._project_root, "logs", "output")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "physical_training_report.json")
        payload = {
            "start_time": self._report.start_time,
            "end_time": self._report.end_time,
            "total_steps": self._report.total_steps,
            "total_samples": self._report.total_samples,
            "avg_loss": round(self._report.avg_loss, 4),
            "avg_consistency": round(self._report.avg_consistency, 4),
            "best_consistency": round(self._report.best_consistency, 4),
            "dataset_counts": self._report.dataset_counts,
            "sensory_counts": self._report.sensory_counts,
            "errors": self._report.errors[-100:],
            "recent_steps": self._report.history[-100:],
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            _l.debug("pdt-6: %s", e)
        return path

    @property
    def report(self) -> TrainerReport:
        return self._report

    @property
    def running(self) -> bool:
        return self._running


# 注入 capture_sensory 方法（来自 physics 模块）
from common.L2_0_tools.training.physical.data_storage.trainer.physics import capture_sensory_impl
PhysicalDataTrainer.capture_sensory = capture_sensory_impl


def get_physical_trainer(project_root: Optional[str] = None) -> PhysicalDataTrainer:
    """模块级便捷函数：获取/创建 PhysicalDataTrainer 单例。"""
    return PhysicalDataTrainer.get_instance(project_root=project_root)


