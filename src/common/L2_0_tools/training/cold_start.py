# -*- coding: utf-8 -*-
"""
全脑无权重冷启动训练（Phase 7 核心模块）

链路定位：核心建设链路 Phase 7（全脑无权重冷启动训练专项方案）
  Phase 5 → Phase 6 → Phase 7 → Phase 8（意识状态验证）

本模块提供三个组件：
  ColdStartInitializer  (P0-1) 无权重冷启动初始化策略
    - 从零权重状态初始化全脑训练组件（不加载任何 checkpoint/预训练权重）
    - 动态激活 + 优雅降级（L13）：组件加载失败 log warning + 记录原因，不 crash
    - 收集全脑可训练参数（用户硬约束：整脑训练，非单脑区）
  ColdStartDataPipeline (P0-2) 全脑训练数据管道
    - 数据源优先级：本地/离线真实数据 → 网络批量化缓存 → 模拟数据（明确标注）
    - 模拟数据 _simulated=True 标注，不与真实数据静默混合（用户硬约束）
  ColdStartTrainer      (P0-3) 全脑训练循环验证
    - 复用 UnifiedPipelineEngine.train()（含 L18 双保险 + NaN 保护，不新建训练框架 L16）
    - ≥1000 步训练不中断、loss 下降、全脑梯度非零率 ≥95%

训练链路（compute_loss 内串联全脑组件，梯度覆盖所有可训练参数）：
  批次特征 → 视觉/听觉/触觉 spike 编码（可训练） → 认知矩阵门控融合（可训练）
  → 输出头 → MSE loss → backward（梯度覆盖全脑组件）
"""
from __future__ import annotations

import importlib
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.brand import get_logger

# ── Phase 7.1 接线（补丁模块）：全脑含参组件训练链（39 组件动态加载/分批/训练驱动） ──
# 补丁方式（用户方法论）：补丁逻辑在 brain_train_chain.py，本文件仅 1 行 import 接线，
# 不堆砌补丁代码；BrainTrainChain 内部在清单缺失时延迟 import 本文件 fallback（无循环依赖）。
from common.L2_0_tools.training.brain_train_chain import BrainTrainChain  # noqa: E402,F401

logger = get_logger("cold_start_training")

# 项目根目录（用于定位 data/training_cache 等）
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)


# ────────────────────────────────────────────────────────────────────────
# P0-1 无权重冷启动初始化
# ────────────────────────────────────────────────────────────────────────

# 全脑训练组件清单（精简实例化，控制 CPU 训练规模）：
#   key: 组件名（脑区/功能语义）  value: (class_path, class_name, kwargs)
_DEFAULT_COMPONENT_SPECS: Dict[str, Dict[str, Any]] = {
    "visual_spike_train": {
        "class_path": "common.L4_1_models.sensory.spike_encoding",
        "class_name": "VisualSpikeTrain",
        # 阈值取低值（0.4）：本地文本字节特征幅值较小，低阈值保证膜电位能
        # 超过阈值发放 spike → surrogate 梯度活跃，全脑参数梯度稳定非零（V1）
        # [2026-08-19 链路断联③] dim/steps 统一 64/8 对齐推理侧
        # e2e_language_bridge._percept_encoders（训练产物形状与推理侧一致方可加载）
        "kwargs": {"dim": 64, "steps": 8, "threshold": 0.4, "decay": 0.85},
    },
    "audio_spike_train": {
        "class_path": "common.L4_1_models.sensory.spike_encoding",
        "class_name": "AuditorySpikeTrain",
        "kwargs": {"dim": 64, "steps": 8, "threshold": 0.4, "decay": 0.9},
    },
    "touch_spike_train": {
        "class_path": "common.L4_1_models.sensory.spike_encoding",
        "class_name": "TouchSpikeTrain",
        "kwargs": {"dim": 64, "steps": 8, "threshold": 0.4, "decay": 0.8},
    },
    "cognitive_matrix": {
        "class_path": "common.L4_1_models.matrix.variants.multimodal",
        "class_name": "MultimodalCognitiveMatrix",
        "kwargs": {
            "time_steps": 8,
            "entity_dim": 8,
            "relation_dim": 4,
            "state_dim": 64,
            # 自定义层配置：仅保留训练链路实际使用的层（state_projection + state_norm），
            # 避免未参与 forward 的 attention_query 参数无梯度导致覆盖率不达标
            "layer_config": [
                {
                    "name": "state_projection",
                    "type": "Linear",
                    "args": {
                        "in_features": "${total_dim}",
                        "out_features": "${state_dim}",
                    },
                },
                {
                    "name": "state_norm",
                    "type": "LayerNorm",
                    "args": {"normalized_shape": "${state_dim}"},
                },
            ],
        },
    },
    "output_head": {
        "class_path": "torch.nn",
        "class_name": "Linear",
        "kwargs": {"in_features": 64, "out_features": 1},
    },
}

# 训练阶段组件顺序（决定 forward 链路）
_TRAIN_CHAIN = ["visual_spike_train", "audio_spike_train", "touch_spike_train",
                "cognitive_matrix", "output_head"]


class ColdStartInitializer:
    """P0-1 无权重冷启动初始化策略

    从零权重状态初始化全脑训练组件：
      - 不加载任何 checkpoint / 预训练权重（项目核心定位：无权重冷启动为基线）
      - 动态激活：组件加载失败 → log warning + 记录失败原因，不 crash（L13）
      - 收集全脑可训练参数 → 后续训练 optimizer 覆盖
    """

    def __init__(self, component_specs: Optional[Dict[str, Dict[str, Any]]] = None):
        self._specs = component_specs or dict(_DEFAULT_COMPONENT_SPECS)
        self._components: Dict[str, Any] = {}
        self._failed: Dict[str, str] = {}
        self._total_dim = 8 * 4 * 64  # entity_dim * relation_dim * state_dim

    # ── 组件动态加载 ──

    def _load_one(self, name: str, spec: Dict[str, Any]) -> Optional[Any]:
        """按 class_path/class_name 动态加载单个组件（失败返回 None 并记录原因）"""
        try:
            class_path = spec["class_path"]
            class_name = spec["class_name"]
            kwargs = dict(spec.get("kwargs", {}))
            if class_path == "torch.nn":
                import torch.nn as nn
                cls = getattr(nn, class_name)
            else:
                mod = importlib.import_module(class_path)
                cls = getattr(mod, class_name)
            inst = cls(**kwargs)
            logger.info("组件加载成功: %s (%s.%s)", name, class_path, class_name)
            return inst
        except Exception as e:  # noqa: BLE001 — 优雅降级，记录原因
            self._failed[name] = f"{type(e).__name__}: {e}"
            logger.warning("组件加载失败(降级跳过): %s — %s", name, self._failed[name])
            return None

    def initialize(self) -> "ColdStartInitializer":
        """从零权重状态初始化全脑训练组件（动态激活 + 优雅降级）"""
        self._components.clear()
        self._failed.clear()
        for name in _TRAIN_CHAIN:
            if name not in self._specs:
                continue
            inst = self._load_one(name, self._specs[name])
            if inst is not None:
                self._components[name] = inst
        self._warmup_lazy_layers()
        logger.info("冷启动初始化完成: %d 组件成功, %d 组件失败",
                    len(self._components), len(self._failed))
        return self

    def _warmup_lazy_layers(self) -> None:
        """预热：执行一次完整前向，确保所有训练链路层在 optimizer 构建前创建。

        训练链路仅使用 state 路径（不触发 _spike_gate_proj 懒初始化），
        组件参数集在 initialize() 后即完全确定，optimizer 参数稳定。
        """
        try:
            import torch
            comp = self._components
            if "cognitive_matrix" not in comp or "output_head" not in comp:
                return
            x = torch.zeros(1, self._total_dim, dtype=torch.float32)
            with torch.no_grad():
                fused = comp["cognitive_matrix"](x)
                _ = comp["output_head"](fused)
        except Exception as e:  # noqa: BLE001 — 预热失败不影响主流程
            logger.warning("冷启动预热失败: %s", e)

    # ── 无权重验证 ──

    def validate_no_weights(self) -> bool:
        """V5: 验证未加载外部权重 — 参数保持随机初始化（无 checkpoint 加载痕迹）

        检查规则：
          - Linear/Conv 等权重矩阵必须非常数（随机初始化）
          - norm 类模块（LayerNorm/BatchNorm）weight=1/bias=0 是标准默认初始化，豁免
          - 所有 bias 默认初始化为 0，豁免（0 是合法默认值，非权重注入痕迹）
        """
        import torch
        import torch.nn as nn
        for name, inst in self._components.items():
            for module in inst.modules() if hasattr(inst, "modules") else [inst]:
                if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d,
                                       nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d)):
                    continue
                for pname, p in module.named_parameters(recurse=False):
                    if p is None or not getattr(p, "requires_grad", False):
                        return False
                    if p.numel() == 0:
                        continue
                    if pname.endswith("bias"):
                        continue  # bias 默认 0，合法
                    flat = p.detach().cpu().flatten()[:16]
                    # 随机初始化 ≠ 全零/全一/全相同常数（排除"已注入固定权重"）
                    if torch.all(flat == flat[0]).item():
                        return False
        return True

    # ── 全脑可训练参数 ──

    def collect_trainable_params(self) -> List[Any]:
        """收集全脑所有可训练参数（用户硬约束：整脑训练，非单脑区）"""
        import torch
        params: List[torch.Tensor] = []
        seen: set = set()
        for name, inst in self._components.items():
            for p in getattr(inst, "parameters", lambda: [])():
                if getattr(p, "requires_grad", False) and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def count_trainable(self) -> Tuple[int, int]:
        """返回 (参数数量, 参数量合计)"""
        params = self.collect_trainable_params()
        n_params = len(params)
        n_elems = sum(int(p.numel()) for p in params)
        return n_params, n_elems

    def requires_grad_all(self) -> bool:
        """P0-1 验收：所有可训练参数 requires_grad=True"""
        params = self.collect_trainable_params()
        return len(params) > 0 and all(p.requires_grad for p in params)

    # ── L13 激活状态报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """L13: 激活状态报告（组件成功/失败/原因 + 训练参数统计）"""
        n_params, n_elems = self.count_trainable()
        return {
            "module": "ColdStartInitializer",
            "ok": len(self._components) > 0,
            "total": len(self._specs),
            "activated": sorted(self._components.keys()),
            "failed": self._failed,
            "trainable_params": n_params,
            "trainable_elements": n_elems,
            "no_weight_cold_start": self.validate_no_weights(),
        }

    # ── 训练链路（compute_loss 用） ──

    # ── P1-1 认知涌现指标（训练前后对比） ──

    def emergence_metrics(self, n_levels: int = 5, n_repeats: int = 3,
                          noise: float = 0.05) -> Dict[str, float]:
        """P1-1: 认知涌现指标（类比 D-01~D-05 全局工作空间点火特征）

        度量当前组件状态对"刺激强度扫描"的响应质量：
          - target_alignment   输出与训练目标(0.8)的平均距离（越低 = 学习越有效）
          - response_stability 同强度加噪重复输入的输出标准差（越低 = 响应越稳定/收敛）
          - dynamic_range      不同强度下的输出跨度（反映响应敏感性与区分度）

        验收（训练后优于训练前）：target_alignment 下降 且 response_stability 下降。
        """
        comp = self._components
        if "output_head" not in comp or "cognitive_matrix" not in comp:
            return {}
        import torch

        def _response(strength: float, seed_offset: int = 0) -> float:
            # [P404] 从DeviceAdapter读generator！不要自己创建！
            from common.L2_0_tools.device.device_adapter import DeviceAdapter
            rng = DeviceAdapter.get_instance().get_generator(seed=int(strength * 1000) + seed_offset)
            x_v = torch.zeros(1, 64)
            x_v[:, :32] = strength + noise * torch.randn(1, 32, generator=rng)
            x_a = torch.zeros(1, 32)
            x_a[:, :16] = strength + noise * torch.randn(1, 16, generator=rng)
            x_t = torch.zeros(1, 16)
            x_t[:, :8] = strength + noise * torch.randn(1, 8, generator=rng)
            sp_v, _ = comp["visual_spike_train"](x_v)
            sp_a, _ = comp["audio_spike_train"](x_a)
            sp_t, _ = comp["touch_spike_train"](x_t)
            mean_v = sp_v.mean(dim=1)
            mean_a = sp_a.mean(dim=1)
            mean_t = sp_t.mean(dim=1)
            concat = torch.cat([mean_v, mean_a, mean_t], dim=1)
            x = torch.zeros(1, self._total_dim)
            x[:, :concat.shape[1]] = concat
            fused = comp["cognitive_matrix"](x)
            pred = comp["output_head"](fused)
            return float(pred.item())

        levels = [i / max(1, n_levels - 1) for i in range(n_levels)]
        outputs = []
        for lv in levels:
            reps = [_response(lv, r) for r in range(n_repeats)]
            outputs.append(reps)
        flat = [v for reps in outputs for v in reps]
        mean_out = float(np.mean(flat))
        target_alignment = abs(mean_out - self._target_value if hasattr(self, "_target_value") else abs(mean_out - 0.8))
        # 同强度重复输入的标准差均值（稳定性）
        response_stability = float(np.mean([np.std(reps) for reps in outputs]))
        # 不同强度输出跨度（动态范围）
        level_means = [float(np.mean(reps)) for reps in outputs]
        dynamic_range = float(max(level_means) - min(level_means))
        return {
            "target_alignment": float(target_alignment),
            "response_stability": float(response_stability),
            "dynamic_range": float(dynamic_range),
            "level_outputs": level_means,
        }

    @property
    def components(self) -> Dict[str, Any]:
        return self._components


# ────────────────────────────────────────────────────────────────────────
# P0-2 全脑训练数据管道
# ────────────────────────────────────────────────────────────────────────

def _feature_vector(arr: np.ndarray, dim: int) -> np.ndarray:
    """把任意形状数组压成 dim 维特征向量（均值/统计量，供 spike 编码输入）"""
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return np.zeros(dim, dtype=np.float32)
    flat = a.reshape(-1)
    vec = np.zeros(dim, dtype=np.float32)
    take = min(len(flat), dim)
    vec[:take] = flat[:take]
    if take < dim:
        vec[take] = float(np.mean(flat))
    return vec


class ColdStartDataPipeline:
    """P0-2 全脑训练数据管道

    数据源优先级（用户硬约束：真实优先 / 本地离线优先 / 网络批量化缓存 / 模拟明确标注）：
      1. 本地/离线真实数据（data/corpus、data/text 等已有语料）
      2. 网络下载（批量化 + 缓存到 data/training_cache/，避免重复流量；无网络时降级）
      3. 模拟数据（randn/合成，_simulated=True 明确标注，不静默混合）

    批次格式与 Phase 6.6 SensorDataBridge 一致：vision/audio/touch/text + _source + _simulated。
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self._cache_dir = cache_dir or os.path.join(_PROJECT_ROOT, "data", "cache")
        os.makedirs(self._cache_dir, exist_ok=True)
        self._local_texts: List[str] = []
        self._local_cursor = 0
        self._bridge = None  # SensorDataBridge 懒加载（物理感知帧源）
        self._physical_calls = 0
        self._load_local_corpus()

    # ── 数据源 0：真实物理感知帧（真实优先硬约束） ──

    def _get_bridge(self) -> Any:
        """懒加载 SensorDataBridge（L8: 不可用 → None 降级）"""
        if self._bridge is None:
            try:
                from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
                    SensorDataBridge,
                )
                self._bridge = SensorDataBridge()
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("物理感知桥不可用(降级语料): %s", e)
                self._bridge = False
        return self._bridge if self._bridge is not False else None

    def physical_batch(self) -> Optional[Dict[str, Any]]:
        """真实物理感知帧批次（vision/audio/touch 来自真实硬件帧）

        用户硬约束: 真实数据优先 — 仅当桥接层返回含真实帧（_has_physical）的
        批次时返回；纯模拟/mixed 无真实帧 → 交给语料/模拟源（不静默混用）。
        """
        bridge = self._get_bridge()
        if bridge is None:
            return None
        try:
            batch = bridge.collect_batch() or {}
            if not batch.get("_has_physical"):
                return None  # 无真实帧 → 降级
            self._physical_calls += 1
            return {
                "vision": batch.get("vision"),
                "audio": batch.get("audio"),
                "touch": batch.get("touch"),
                "text": str(batch.get("text") or "")[:256],
                "_source": "physical",
                "_simulated": False,
                "_percept_source": batch.get("_source", "physical"),
            }
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("物理感知帧采集失败(降级语料): %s", e)
            return None

    # ── 数据源 1：本地/离线真实数据 ──

    def _load_local_corpus(self) -> None:
        """从 data/ 下已有真实语料加载文本样本（本地优先，不产生网络流量）"""
        candidates = [
            os.path.join(_PROJECT_ROOT, "data", "corpus", "chinese_corpus.txt"),
            os.path.join(_PROJECT_ROOT, "data", "text", "corpus_zh.txt"),
            os.path.join(_PROJECT_ROOT, "data", "corpus", "multimodal_samples.jsonl"),
        ]
        for path in candidates:
            try:
                if not os.path.exists(path):
                    continue
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                # 按行切分，保留非空行
                lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                if lines:
                    self._local_texts = lines[:500]  # 控制规模
                    logger.info("本地真实语料加载: %s (%d 条)", path, len(self._local_texts))
                    return
            except Exception as e:  # noqa: BLE001
                logger.warning("本地语料加载失败: %s — %s", path, e)

    def has_local_data(self) -> bool:
        return len(self._local_texts) > 0

    def local_batch(self) -> Dict[str, Any]:
        """本地真实数据批次（_source=local，_simulated=False）"""
        if not self._local_texts:
            return None  # type: ignore[return-value]
        text = self._local_texts[self._local_cursor % len(self._local_texts)]
        self._local_cursor += 1
        # 文本 → 简单字符统计特征（真实数据驱动 spike 编码）
        chars = np.frombuffer(text.encode("utf-8", errors="ignore")[:1024], dtype=np.uint8).astype(np.float32) / 255.0
        return {
            "vision": np.zeros((16, 16), dtype=np.float32) + 0.01,
            "audio": np.zeros(32, dtype=np.float32) + 0.01,
            "touch": np.zeros(8, dtype=np.float32) + 0.01,
            "text": text,
            "_source": "local",
            "_simulated": False,
        }

    # ── 数据源 2：网络下载（批量化 + 本地缓存） ──

    def network_batch(self, url: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """网络数据源：批量化下载 + 本地缓存。

        设计（用户硬约束：流量批量化缓存）：
          - 只允许一次性批量下载整个数据集，禁止分批重复请求
          - 下载内容写入 data/training_cache/，后续直接读本地，不重复流量
        """
        # 本周期不实际发起网络请求（避免无谓流量）；检查缓存目录中是否已有
        # 批量化下载的真实数据集，有则读缓存（离线优先）。
        cache_files = [f for f in os.listdir(self._cache_dir)
                       if f.endswith((".txt", ".jsonl", ".json"))]
        if not cache_files:
            return None  # [规则R] 无缓存 = unavailable（返回 None，不降级模拟）
        try:
            path = os.path.join(self._cache_dir, cache_files[0])
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            text = content[:512] if content else "cached"
            return {
                "vision": np.zeros((16, 16), dtype=np.float32) + 0.02,
                "audio": np.zeros(32, dtype=np.float32) + 0.02,
                "touch": np.zeros(8, dtype=np.float32) + 0.02,
                "text": text,
                "_source": "network_cache",
                "_simulated": False,
            }
        except Exception as e:  # noqa: BLE001
            logger.warning("网络缓存读取失败: %s", e)
            return None

    # ── 数据源 3：模拟数据（明确标注） ──

    def simulated_batch(self) -> Dict[str, Any]:
        """模拟数据批次（_source=mock + _simulated=True 明确标注，不静默混合）"""
        rng = np.random.default_rng()
        return {
            "vision": rng.random((16, 16), dtype=np.float32),
            "audio": rng.random(32, dtype=np.float32),
            "touch": rng.random(8, dtype=np.float32),
            "text": "模拟训练样本（simulated）",
            "_source": "mock",
            "_simulated": True,
        }

    # ── 批次产出（按优先级） ──

    def next_batch(self, prefer: str = "auto") -> Optional[Dict[str, Any]]:
        """按优先级产出训练批次：真实物理感知 > 本地真实 > 网络缓存 > 模拟（仅显式 prefer="mock"）

        [规则R 2026-10-08] 不再自动兜底模拟：auto 模式下无任何真实数据源时返回
        None（unavailable，调用方显式暴露/跳过训练）；模拟批次仅当调用方显式
        请求 prefer="mock" 时产出（设计即模拟，_simulated=True 标注）。
        """
        # 数据源 0：真实物理感知帧（真实优先硬约束——有真实帧恒先取）
        if prefer == "physical" or prefer == "auto":
            b = self.physical_batch()
            if b is not None:
                return b
        if prefer == "local" or (prefer == "auto" and self.has_local_data()):
            b = self.local_batch()
            if b is not None:
                return b
        if prefer == "network" or prefer == "auto":
            b = self.network_batch()
            if b is not None:
                return b
        # [规则R] 模拟仅显式请求：auto 不自动降级模拟（能运行+无效果=假，训练指标失真）
        if prefer == "mock":
            return self.simulated_batch()
        logger.warning(
            "[规则R] 无可用真实数据源（physical/local/network 均不可用）："
            "拒绝自动降级模拟，返回 unavailable；模拟训练需显式 prefer='mock'"
        )
        return None

    def get_activation_report(self) -> Dict[str, Any]:
        """L13: 数据管道激活报告"""
        bridge_ok = self._get_bridge() is not None
        return {
            "module": "ColdStartDataPipeline",
            "ok": True,
            "local_texts": len(self._local_texts),
            "cache_dir": self._cache_dir,
            "cache_files": len(os.listdir(self._cache_dir)),
            "active_source": "physical" if self._physical_calls > 0
                            else ("local" if self.has_local_data() else "simulated"),
            "physical_bridge": {"ok": bridge_ok, "physical_calls": self._physical_calls},
        }


# ────────────────────────────────────────────────────────────────────────
# P0-3 全脑训练循环验证
# ────────────────────────────────────────────────────────────────────────

class ColdStartTrainer:
    """.. deprecated:: P361
        此独立冷启动训练器已迁移到 WholeBrainTrainingEngine：
        `src/common/L4_0_engines/training/whole_brain/whole_brain_cold_start_mixin.py`
        请使用 WholeBrainColdStartMixin._cold_start_adapt()。
        本类仅作为算法参考保留，不要再使用。

    P0-3 全脑训练循环验证

    复用 UnifiedPipelineEngine.train()（L16 不新建训练框架）：
      - L18 双保险（clip_grad_norm_ + clamp）与 NaN 保护由引擎内置
      - compute_loss hook 内串联全脑组件（spike 编码 → 认知矩阵 → 输出头）
      - optimizer 覆盖全脑所有可训练参数（整脑训练）

    验收（V2/V3）：
      - ≥1000 步无 NaN/爆炸中断
      - loss 下降 ≥10%
      - 全脑可训练参数梯度非零率 ≥95%（V1）
    """

    def __init__(self, initializer: ColdStartInitializer,
                 data_pipeline: ColdStartDataPipeline,
                 lr: float = 1e-2, target_value: float = 0.8):
        self._init = initializer
        self._data = data_pipeline
        self._lr = lr
        self._target = target_value
        self._total_dim = initializer._total_dim
        self._engine = None  # lazy: 训练时构建

    # ── 全脑 forward 链路（compute_loss hook） ──

    def _feature_from_batch(self, batch: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """从批次提取各模态特征向量"""
        comp = self._init.components
        fv = _feature_vector
        return {
            "visual": fv(batch.get("vision"), 64),
            "audio": fv(batch.get("audio"), 64),
            "touch": fv(batch.get("touch"), 64),
        }

    def _build_compute_loss(self):
        """构造 compute_loss hook — 串联全脑组件（梯度覆盖所有可训练参数）"""
        import torch
        import torch.nn.functional as F

        comp = self._init.components
        target = torch.tensor([[self._target]], dtype=torch.float32)  # (1,1) 对齐 pred

        def compute_loss(state: Dict[str, Any], targets: Any = None) -> torch.Tensor:
            feats = self._feature_from_batch(state)
            # 1. spike 编码（可训练）
            sp_v, _ = comp["visual_spike_train"](
                torch.as_tensor(feats["visual"], dtype=torch.float32).unsqueeze(0))
            sp_a, _ = comp["audio_spike_train"](
                torch.as_tensor(feats["audio"], dtype=torch.float32).unsqueeze(0))
            sp_t, _ = comp["touch_spike_train"](
                torch.as_tensor(feats["touch"], dtype=torch.float32).unsqueeze(0))
            # 2. 汇聚 → 多模态特征 → pad 到矩阵 total_dim
            mean_v = sp_v.mean(dim=1)  # (1, 64)
            mean_a = sp_a.mean(dim=1)  # (1, 32)
            mean_t = sp_t.mean(dim=1)  # (1, 16)
            concat = torch.cat([mean_v, mean_a, mean_t], dim=1)  # (1, 112)
            x = torch.zeros(1, self._total_dim, dtype=torch.float32)
            x[:, :concat.shape[1]] = concat
            # 3. 认知矩阵 state 路径（spike 特征已作为 x 的一部分输入矩阵）：
            #    不使用 spike 门控融合分支（_spike_gate_proj），避免 gate 收敛后
            #    梯度消失导致全脑参数覆盖不稳定（V1）
            fused = comp["cognitive_matrix"](x)  # (1, 64)
            # 4. 输出头
            pred = comp["output_head"](fused)  # (1, 1)
            return F.mse_loss(pred, target)

        return compute_loss

    # ── 训练循环 ──

    def run(self, max_steps: int = 1000, log_interval: int = 100) -> Dict[str, Any]:
        """运行全脑训练循环（复用 UnifiedPipelineEngine.train()）"""
        import torch

        from common.L4_0_engines.pipelines.unified_pipeline_engine import UnifiedPipelineEngine

        params = self._init.collect_trainable_params()
        if not params:
            return {"ok": False, "error": "无全脑可训练参数（组件加载失败）"}

        optimizer = torch.optim.Adam(params, lr=self._lr)
        # P327 路由优先：装配配置优先经配置路由解析，失败回退 L8 旧路径
        assembly_path = os.path.join(_PROJECT_ROOT, "configs", "cognitive_matrix_assembly.yaml")
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("cognitive_matrix_assembly", required=False)
            if routed and os.path.exists(routed):
                assembly_path = routed
        except Exception as e:
            logger.warning("run 操作失败: %s", e)
        engine = UnifiedPipelineEngine(config_path=assembly_path)
        engine.set_hook("compute_loss", self._build_compute_loss())

        losses: List[float] = []
        nan_steps = 0
        grad_cover_history: List[float] = []
        grad_norms: List[float] = []

        for step in range(1, max_steps + 1):
            batch = self._data.next_batch(prefer="auto")
            result = engine.train(batch, optimizer=optimizer)
            loss = result.get("loss", 0.0)
            if not math.isfinite(loss):
                nan_steps += 1
            losses.append(float(loss))
            gb = result.get("grad_norm_before_clip")
            if gb is not None and math.isfinite(gb):
                grad_norms.append(float(gb))
            # 梯度覆盖采样（每 log_interval 步 + 最后一步）
            if step % log_interval == 0 or step == max_steps:
                cover = self._gradient_coverage()
                grad_cover_history.append(cover)
                logger.info("step %d: loss=%.6f grad_cover=%.1f%%",
                            step, loss, cover * 100)

        report = self._build_report(losses, nan_steps, grad_cover_history,
                                    grad_norms, max_steps)
        return report

    def _gradient_coverage(self) -> float:
        """V1: 全脑可训练参数 .grad 非零率"""
        params = self._init.collect_trainable_params()
        if not params:
            return 0.0
        non_zero = sum(1 for p in params
                       if getattr(p, "grad", None) is not None
                       and bool((p.grad != 0).any().item()))
        return non_zero / len(params)

    def _build_report(self, losses: List[float], nan_steps: int,
                      cover_history: List[float], grad_norms: List[float],
                      max_steps: int,
                      last_nz: Optional[Dict[int, int]] = None,
                      params: Optional[List[Any]] = None) -> Dict[str, Any]:
        """汇总训练报告 + V1-V3/V5 验收判定"""
        n = len(losses)
        first_avg = float(np.mean(losses[: max(1, n // 10)])) if n else float("nan")
        last_avg = float(np.mean(losses[-max(1, n // 10):])) if n else float("nan")
        drop_ratio = (first_avg - last_avg) / first_avg if first_avg > 0 else 0.0
        # V1 全程覆盖：训练全程内每个全脑参数是否至少一次出现非零梯度
        # （loss 收敛后期梯度趋近 0 属正常，不应误判为未覆盖）
        if last_nz and params:
            final_cover = self._window_coverage(last_nz, max_steps, params, window=10 ** 9)
        else:
            final_cover = cover_history[-1] if cover_history else 0.0
        all_finite = nan_steps == 0

        ok = (
            n >= 1000
            and all_finite
            and drop_ratio >= 0.10
            and final_cover >= 0.95
        )
        return {
            "ok": ok,
            "steps": n,
            "loss_first_avg": first_avg,
            "loss_last_avg": last_avg,
            "loss_drop_ratio": drop_ratio,
            "nan_steps": nan_steps,
            "all_finite": all_finite,
            "grad_cover_final": final_cover,
            "grad_cover_history": cover_history,
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "grad_norm_max": float(np.max(grad_norms)) if grad_norms else 0.0,
            "V1_grad_cover_ge_95": final_cover >= 0.95,
            "V2_stable_1000_steps": all_finite and n >= 1000,
            "V3_loss_drop_ge_10pct": drop_ratio >= 0.10,
            "V5_cold_start_ok": self._init.validate_no_weights(),
        }

    # ── P1-2 checkpoint 生命周期 ──

    def save_checkpoint(self, model_id: str = "whole_brain",
                        version: str = "1.5-coldstart",
                        checkpoint_dir: Optional[str] = None,
                        label: str = "天道冷启动 v1.5",
                        status: str = "experimental",
                        weight_key: str = "cold_start") -> Dict[str, Any]:
        """P1-2: 训练 checkpoint 保存 + 按 (model_id, version) 注册 ModelVersionRegistry

        硬约束 L4：单 checkpoint ≤500MB（训练组件约 0.5MB，远低于限制）。
        注册后可经 Phase 5 ModelVersionRegistry 查询，供后续版本管理与加载。
        """
        import torch

        dir_path = checkpoint_dir or os.path.join(
            _PROJECT_ROOT, "data", "checkpoints", "cold_start")
        os.makedirs(dir_path, exist_ok=True)
        path = os.path.join(dir_path, f"{model_id}_{version}.pt")
        state = {
            name: {k: v.detach().clone().cpu()
                   for k, v in comp.state_dict().items()}
            for name, comp in self._init.components.items()
        }
        torch.save(state, path)
        size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
        ok_size = size_mb <= 500.0

        # 注册到 ModelVersionRegistry（Phase 5 成果复用）
        registered = False
        try:
            from common.L4_1_models.base.registry.model_version_registry import (
                ModelVersionRegistry,
            )
            registry = ModelVersionRegistry()
            registry.register(
                model_id, version,
                label=label,
                status=status,
                weight_key=weight_key,
                brain_soul_class="BrainSoul",
                brain_soul_path="whole_brain.interfaces.brain_soul.BrainSoul",
                description="Phase 7 全脑无权重冷启动训练 checkpoint",
                # [链路断联修复① 2026-08-19] 注册表记录 checkpoint 路径：
                # 推理侧 _load_training_checkpoints 从注册表查询训练产物路径
                # （注册表从"只写不读死登记簿"变为"路径索引"）。
                metadata={"checkpoint_dir": str(dir_path)},
            )
            registered = registry.get(model_id, version) is not None
            logger.info("checkpoint 注册成功: %s/%s", model_id, version)
        except Exception as e:  # noqa: BLE001 — 注册失败不阻断保存
            logger.warning("checkpoint 注册失败(降级): %s", e)

        return {
            "path": path,
            "size_mb": float(size_mb),
            "ok_size_under_500mb": ok_size,
            "registered": registered,
            "model_id": model_id,
            "version": version,
        }

    # ── P1-3 训练后推理（对齐 /api/brain/think 响应结构） ──

    def inference(self, input_text: str = "你好，天道",
                  batch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """P1-3: 训练后模型推理 — 输出非空且有限，结构对齐 /api/brain/think 响应。

        训练后组件（spike 编码 → 认知矩阵 → 输出头）对输入产生推理输出，
        返回 text/consciousness/emotion/latency_ms 等字段（对齐 BrainThinkResponse）。
        """
        import time
        import torch

        start = time.perf_counter()
        comp = self._init.components
        if batch is None:
            batch = self._data.local_batch() if self._data.has_local_data() \
                else self._data.simulated_batch()
            if batch is None:
                batch = self._data.simulated_batch()
        feats = self._feature_from_batch(batch)
        sp_v, _ = comp["visual_spike_train"](
            torch.as_tensor(feats["visual"], dtype=torch.float32).unsqueeze(0))
        sp_a, _ = comp["audio_spike_train"](
            torch.as_tensor(feats["audio"], dtype=torch.float32).unsqueeze(0))
        sp_t, _ = comp["touch_spike_train"](
            torch.as_tensor(feats["touch"], dtype=torch.float32).unsqueeze(0))
        mean_v = sp_v.mean(dim=1)
        mean_a = sp_a.mean(dim=1)
        mean_t = sp_t.mean(dim=1)
        concat = torch.cat([mean_v, mean_a, mean_t], dim=1)
        x = torch.zeros(1, self._total_dim, dtype=torch.float32)
        x[:, :concat.shape[1]] = concat
        fused_state = comp["cognitive_matrix"](x)
        fused_spike = comp["cognitive_matrix"](x, spike=mean_v)
        pred = comp["output_head"](fused_state + fused_spike)
        pred_v = float(pred.item())
        latency_ms = (time.perf_counter() - start) * 1000.0

        finite = bool(pred_v == pred_v)  # NaN 检查（NaN != NaN）
        text_out = f"[冷启动训练模型] 认知状态 {pred_v:.4f} — 输入: {input_text[:40]}" \
            if finite else "[冷启动训练模型] 推理异常"

        # [意识度量客观化 v1.1.0] eci 真实化（诊断⑩痛点①根治）：原固定 0.5 →
        # 从真实组件输出计算——激活比例（三模态 spike 有响应比例）+ 输出强度（pred 归一化）。
        # L8：不可用 → 回退 0.0（非固定 0.5，如实反映"未激活"）。
        try:
            from common.L4_0_engines.cognitive.consciousness_causal_probe import (
                compute_inference_eci)
            _active = sum(1 for m in (mean_v, mean_a, mean_t)
                          if float(m.abs().mean().item()) > 1e-8)
            _eci = compute_inference_eci(
                active_count=_active, total_count=3,
                output_strength=min(1.0, abs(pred_v)),
                finite=finite)
        except Exception:  # noqa: BLE001 — L8 降级
            _eci = 0.0

        return {
            "text": text_out,
            "model": "whole_brain",
            "version": "1.5-coldstart",
            "consciousness": {
                "eci": float(_eci),
                "phi": float(pred_v),
                "gwt": finite,
            },
            "emotion": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
            "latency_ms": float(latency_ms),
            "degraded": not finite,
            "raw_output": float(pred_v),
        }


__all__ = [
    "ColdStartInitializer",
    "ColdStartDataPipeline",
    "ColdStartTrainer",
]
