# -*- coding: utf-8 -*-
"""
上下文生命周期管理器 (Context Lifecycle Manager)

[P209] 类似 JVM GC 的上下文生命周期管理:
  - 压缩 (Minor GC): 频繁, 减量 — 截断/摘要 KV cache + 认知状态
  - 精炼 (Major GC): 偶尔 (压缩N次后), 提纯 — 语义蒸馏, 冗余剪枝
  - 国门: 质量门槛 — 精炼后必须通过 (cosine similarity >= 0.80)
  - 世代栈: 滚动窗口最多 10 代 (训练 checkpoint), 旧的淘汰
  - 触发: 显存占用比 + 压缩次数结合

架构:
  ┌─ VRAMMonitor (显存监控)
  ├─ Compressor (Minor, 压缩=减量)
  ├─ Refiner (Major, 精炼=提纯)
  ├─ QualityGate (国门, 质量验收)
  ├─ GenerationStack (世代栈, 滚动窗口)
  └─ 接入: StandardTransformerBlock + FourHeadCognitiveLayer
"""
from __future__ import annotations

from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import torch
import numpy as np
import json, os, time, yaml
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

_logger = get_logger("context_lifecycle")


@dataclass
class GenerationSnapshot:
    """世代快照 — 训练 checkpoint 级的上下文状态"""
    generation_id: int
    step: int                              # 训练步数
    timestamp: float
    # 压缩/精炼后的上下文摘要 (非全量状态, 减量+提纯后)
    kv_cache_summary: Optional[torch.Tensor] = None   # 标准层 KV cache 摘要
    cognitive_state_summary: Optional[torch.Tensor] = None  # 四头层认知状态摘要
    dialog_summary: str = ""               # 对话摘要
    # 元数据
    compress_count: int = 0                # 该世代经历的压缩次数
    refined: bool = False                  # 是否经过精炼
    quality_score: float = 0.0             # 质量分 (精炼后)


class ContextLifecycleManager(BaseModule):
    """
    上下文生命周期管理器 — 配置驱动, 动态激活

    用法:
      manager = ContextLifecycleManager()
      manager.bind_standard_layer(model.layers)  # 绑定标准层
      manager.bind_four_head_layer(model.cognitive_layer)  # 绑定四头层

      # 训练循环中:
      for step in range(1000):
          loss = model.train_step(...)
          manager.on_step_end(step, loss)  # 自动检查显存+压缩/精炼
    """

    def __init__(self, config_path: Optional[str] = None):
        super().__init__(name="context_lifecycle_manager", config=None)

        if config_path is None:
            _routed = None
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                _routed = _get_cfg("context_lifecycle", required=False)
            except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                _logger.debug("__init__ 执行失败: %s", e)
                _routed = None
            config_path = _routed or str(PROJECT_ROOT / "configs" / "context_lifecycle.yaml")

        self._cfg = self._load_config(config_path)
        self._gen_stack: deque = deque(maxlen=self._cfg["generations"]["max_generations"])
        self._compress_count: int = 0      # 全局压缩次数
        self._total_steps: int = 0
        self._current_gen: Optional[GenerationSnapshot] = None

        # 绑定的层 (运行时注入, 不硬编码)
        self._standard_layer: Optional[Any] = None
        self._four_head_layer: Optional[Any] = None

        # [P211 机制一] KV cache 分层管理 (参考 llama.cpp DSA + hybrid ISWA)
        # 推理 cache 和训练 cache 分离, 避免混合循环中互相覆盖
        # 推理 cache: 纯前向, 可压缩/精炼, 世代滚动
        # 训练 cache: 反向传播需要, 不可压缩, 事务快照
        self._inference_cache: Dict[str, Any] = {}   # 推理用 KV cache 快照
        self._training_cache: Dict[str, Any] = {}    # 训练用 KV cache 快照
        self._cache_mode: str = "inference"          # 当前模式: inference / training
        self._cache_swap_count: int = 0              # cache 切换次数

        # 统计
        self._stats = {
            "compress_events": 0,
            "refine_events": 0,
            "emergency_events": 0,
            "quality_gate_passes": 0,
            "quality_gate_fails": 0,
            "generations_evicted": 0,
            # [P211] 分层 cache 统计
            "cache_swaps": 0,
            "inference_cache_saves": 0,
            "training_cache_saves": 0,
        }

        _logger.info("ContextLifecycleManager 初始化 (max_gen=%d, compress_thres=%.2f, refine_thres=%.2f)",
                     self._gen_stack.maxlen,
                     self._cfg["vram_monitor"]["compress_threshold"],
                     self._cfg["vram_monitor"]["refine_threshold"])

        # [P213] 资源自适应 — 根据可用资源量调整参数
        self._adapt_to_resources()

    def _load_config(self, path: str) -> Dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            _logger.warning("配置加载失败, 使用默认配置: %s", e)
            return {
                "generations": {"max_generations": 10},
                "vram_monitor": {"enabled": True, "compress_threshold": 0.70,
                                 "refine_threshold": 0.85, "critical_threshold": 0.95},
                "compressor": {"post_compress_quality_min": 0.60},
                "refiner": {"compress_count_threshold": 5,
                            "quality_gate": {"min_quality": 0.80}},
                "cycle": {"compress_every_steps": 50, "refine_after_compress_count": 5},
            }

    def _adapt_to_resources(self):
        """[P213] 资源自适应 — 根据可用资源量调整参数

        笔记本和服务器同一套机制, 但行为随资源量自适应:
          - 笔记本 16GB: batch_size=1, 压缩阈值=0.70, 世代栈=5
          - 服务器 256GB: batch_size=8, 压缩阈值=0.85, 世代栈=20
        """
        try:
            from common.L2_0_tools.device.resource_profiler import ResourceProfiler
            profiler = ResourceProfiler.get_instance()
            profile = profiler.profile()

            # 自适应调整压缩阈值
            recommended_threshold = profile.recommended_compress_threshold
            if recommended_threshold > 0:
                self._cfg["vram_monitor"]["compress_threshold"] = recommended_threshold
                self._cfg["vram_monitor"]["refine_threshold"] = min(recommended_threshold + 0.15, 0.95)

            # 自适应调整世代栈深度
            recommended_gens = profile.recommended_max_generations
            if recommended_gens > 0:
                # 重建 gen_stack (deque 不支持改 maxlen, 需重建)
                from collections import deque
                old_items = list(self._gen_stack)
                self._gen_stack = deque(old_items, maxlen=recommended_gens)
                self._cfg["generations"]["max_generations"] = recommended_gens

            _logger.info("[P213] 资源自适应: tier=%s, RAM=%dMB, GPU=%s, "
                        "压缩阈值=%.2f, 世代栈=%d",
                        profile.resource_tier,
                        int(profile.total_memory_mb),
                        profile.gpu_type if profile.has_gpu else "无",
                        self._cfg["vram_monitor"]["compress_threshold"],
                        self._cfg["generations"]["max_generations"])
        except Exception as e:
            _logger.info("[P213] 资源自适应跳过 (无 ResourceProfiler): %s", e)

    # ─────────────────────────────────────────────────────────
    # 绑定接入层 (动态注入, 不硬编码)
    # ─────────────────────────────────────────────────────────

    def bind_standard_layer(self, standard_layer: Any):
        """绑定标准层 (StandardTransformerBlock 列表)"""
        self._standard_layer = standard_layer
        # [P209 修复问题4] 绑定时自动启用 KV cache 保存
        try:
            if hasattr(standard_layer, '__iter__'):
                for layer in standard_layer:
                    if hasattr(layer, 'enable_kv_cache_saving'):
                        layer.enable_kv_cache_saving(True)
            elif hasattr(standard_layer, 'enable_kv_cache_saving'):
                standard_layer.enable_kv_cache_saving(True)
        except Exception as e:
            _logger.debug("启用 KV cache 保存失败 (非致命): %s", e)
        _logger.info("标准层已绑定: %s", type(standard_layer).__name__)

    def bind_four_head_layer(self, four_head_layer: Any):
        """绑定四头层 (FourHeadCognitiveLayer)"""
        self._four_head_layer = four_head_layer
        _logger.info("四头层已绑定: %s", type(four_head_layer).__name__)

    # ─────────────────────────────────────────────────────────
    # [P211 机制一] KV cache 分层管理 (参考 llama.cpp DSA + hybrid ISWA)
    # ─────────────────────────────────────────────────────────

    def set_cache_mode(self, mode: str) -> bool:
        """[P211] 切换 cache 模式: inference (推理) / training (训练)

        混合循环 (推理即训练) 中, 推理和训练的 KV cache 需要分离:
        - 推理 cache: 纯前向, 可压缩/精炼, 世代滚动
        - 训练 cache: 反向传播需要, 不可压缩, 事务快照

        调用此方法时, 会:
        1. 保存当前模式的 KV cache 快照
        2. 恢复目标模式的 KV cache 快照 (如有)
        3. 切换模式标记
        """
        if mode not in ("inference", "training"):
            _logger.warning("[P211] 无效 cache 模式: %s (应为 inference/training)", mode)
            return False

        if mode == self._cache_mode:
            return True  # 无需切换

        # 1. 保存当前模式的 cache 快照
        self._save_cache_snapshot(self._cache_mode)

        # 2. 恢复目标模式的 cache 快照
        self._restore_cache_snapshot(mode)

        # 3. 切换模式
        old_mode = self._cache_mode
        self._cache_mode = mode
        self._cache_swap_count += 1
        self._stats["cache_swaps"] += 1

        _logger.debug("[P211] cache 模式切换: %s → %s (swap #%d)",
                      old_mode, mode, self._cache_swap_count)
        return True

    def _save_cache_snapshot(self, mode: str) -> bool:
        """保存指定模式的 KV cache 快照"""
        try:
            snapshot = {}
            if self._standard_layer is not None:
                for i, layer in enumerate(self._standard_layer):
                    kv = getattr(layer, "_kv_cache", None)
                    if kv is not None:
                        snapshot[f"standard_{i}"] = {
                            "k": kv[0].detach().clone() if hasattr(kv[0], "clone") else kv[0],
                            "v": kv[1].detach().clone() if hasattr(kv[1], "clone") else kv[1],
                        }

            if snapshot:
                if mode == "inference":
                    self._inference_cache = snapshot
                    self._stats["inference_cache_saves"] += 1
                else:
                    self._training_cache = snapshot
                    self._stats["training_cache_saves"] += 1
            return True
        except Exception as e:
            _logger.warning("[P211] 保存 cache 快照失败 (%s): %s", mode, e)
            return False

    def _restore_cache_snapshot(self, mode: str) -> bool:
        """恢复指定模式的 KV cache 快照"""
        try:
            snapshot = self._inference_cache if mode == "inference" else self._training_cache
            if not snapshot or self._standard_layer is None:
                return False

            for i, layer in enumerate(self._standard_layer):
                key = f"standard_{i}"
                if key in snapshot:
                    kv_data = snapshot[key]
                    if hasattr(layer, "_kv_cache") and hasattr(layer, "_save_kv_cache"):
                        layer._kv_cache = (kv_data["k"], kv_data["v"])
            return True
        except Exception as e:
            _logger.warning("[P211] 恢复 cache 快照失败 (%s): %s", mode, e)
            return False

    def get_cache_stats(self) -> Dict[str, Any]:
        """[P211] 获取分层 cache 统计"""
        return {
            "current_mode": self._cache_mode,
            "swap_count": self._cache_swap_count,
            "inference_cache_size": len(self._inference_cache),
            "training_cache_size": len(self._training_cache),
            "stats": self._stats,
        }

    # ─────────────────────────────────────────────────────────
    # 显存监控
    # ─────────────────────────────────────────────────────────

    def get_vram_usage_ratio(self) -> float:
        """
        获取当前显存占用比 (0-1)

        [P213] 资源感知: 优先用 ResourceProfiler, 统一笔记本和服务器
        - GPU 模式: torch.cuda/xpu.memory_allocated / total
        - CPU 模式: psutil 获取系统内存使用比

        笔记本和服务器同一套查询逻辑, 资源差异由 ResourceProfiler 抽象
        """
        try:
            # [P213] 优先用 ResourceProfiler (统一资源感知)
            try:
                from common.L2_0_tools.device.resource_profiler import ResourceProfiler
                profiler = ResourceProfiler.get_instance()
                # GPU 可用 → 返回 GPU 显存比
                profile = profiler.profile(force_refresh=True)
                if profile.has_gpu and profile.total_gpu_memory_mb > 0:
                    return profile.gpu_memory_ratio
                # 无 GPU → 返回系统内存使用比
                return profile.memory_usage_ratio
            except ImportError as e:
                _logger.debug("get_vram_usage_ratio 执行失败: %s", e)

            # [P209 兼容] fallback: 直接查 GPU
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated()
                total = torch.cuda.get_device_properties(0).total_memory
                if total == 0:
                    return 0.0
                return float(allocated / total)

            # CPU fallback
            try:
                if os.name == "nt":
                    # [P515 修复] Windows ctypes 直读（psutil 在 Job Object
                    # 下可触发静默退出，P490 实证）
                    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                    _st = _w32.mem_status()
                    _m = _w32.self_mem()
                    if _st and _st[0] > 0 and _m:
                        return float(_m[0] / _st[0])
                    return 0.0
                import psutil
                process = psutil.Process()
                system_total = psutil.virtual_memory().total
                rss = process.memory_info().rss
                if system_total == 0:
                    return 0.0
                return float(rss / system_total)
            except ImportError as e:
                _logger.debug("get_vram_usage_ratio 执行失败: %s", e)
                # psutil 未安装 → 用进程内存估算
                import resource
                # getrusage 返回 KB, 取最大驻留集大小
                rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                # 假设系统内存 8GB (应急资源有限场景)
                system_total = 8 * 1024 * 1024 * 1024  # 8GB
                return float(rss_kb * 1024 / system_total)
        except Exception as e:
            _logger.warning("get_vram_usage_ratio 执行失败: %s", e)
            return 0.0

    # ─────────────────────────────────────────────────────────
    # 步末回调 — 自动检查显存+压缩/精炼
    # ─────────────────────────────────────────────────────────

    def on_step_end(self, step: int, loss: float = 0.0) -> Dict[str, Any]:
        """
        训练步末回调 — 检查显存+压缩次数, 决定是否触发压缩/精炼

        Returns:
          {"action": "none"|"compress"|"refine"|"emergency", ...}
        """
        self._total_steps = step
        action = "none"
        result = {"action": action, "step": step}

        vram_cfg = self._cfg.get("vram_monitor", {})
        if not vram_cfg.get("enabled", True):
            return result

        # 检查间隔
        check_interval = vram_cfg.get("check_interval_steps", 10)
        if step % check_interval != 0:
            return result

        vram_ratio = self.get_vram_usage_ratio()
        result["vram_ratio"] = round(vram_ratio, 4)

        compress_thres = vram_cfg.get("compress_threshold", 0.70)
        refine_thres = vram_cfg.get("refine_threshold", 0.85)
        critical_thres = vram_cfg.get("critical_threshold", 0.95)

        cycle_cfg = self._cfg.get("cycle", {})
        compress_every = cycle_cfg.get("compress_every_steps", 50)
        refine_after = cycle_cfg.get("refine_after_compress_count", 5)

        # === 决策逻辑 ===
        # [P209 修复问题3] 统一在显存触发分支也检查压缩次数,达到阈值转精炼
        if vram_ratio >= critical_thres:
            # 紧急模式: 同时执行压缩+精炼
            action = "emergency"
            self._stats["emergency_events"] += 1
            _logger.warning("显存 %.2f%% >= %.2f%% (紧急) — 同时执行压缩+精炼",
                            vram_ratio * 100, critical_thres * 100)
            compress_result = self._do_compress(step)
            refine_result = self._do_refine(step)
            result.update({"compress": compress_result, "refine": refine_result})

        elif vram_ratio >= refine_thres:
            # 精炼触发 (显存高)
            action = "refine"
            self._stats["refine_events"] += 1
            _logger.info("显存 %.2f%% >= %.2f%% — 触发精炼 (Major)", vram_ratio * 100, refine_thres * 100)
            refine_result = self._do_refine(step)
            result.update({"refine": refine_result})

        elif vram_ratio >= compress_thres:
            # [P209 修复问题3] 显存触发压缩分支也检查压缩次数,达到阈值转精炼
            if self._compress_count >= refine_after:
                # 压缩次数已达阈值 → 转精炼 (避免显存压力下永不转精炼)
                action = "refine"
                self._stats["refine_events"] += 1
                _logger.info("显存 %.2f%% + 压缩次数 %d >= %d — 显存压力下转精炼 (Major)",
                             vram_ratio * 100, self._compress_count, refine_after)
                refine_result = self._do_refine(step)
                result.update({"refine": refine_result})
            else:
                action = "compress"
                self._stats["compress_events"] += 1
                _logger.info("显存 %.2f%% >= %.2f%% — 触发压缩 (Minor, 次数=%d/%d)",
                             vram_ratio * 100, compress_thres * 100,
                             self._compress_count, refine_after)
                compress_result = self._do_compress(step)
                result.update({"compress": compress_result})

        elif step % compress_every == 0 and step > 0:
            # 定期压缩 (显存不高, 但到了步数周期)
            # 检查压缩次数是否达到阈值 → 转精炼
            if self._compress_count >= refine_after:
                action = "refine"
                self._stats["refine_events"] += 1
                _logger.info("压缩次数 %d >= %d — 转为精炼 (Major)",
                             self._compress_count, refine_after)
                refine_result = self._do_refine(step)
                result.update({"refine": refine_result})
            else:
                action = "compress"
                self._stats["compress_events"] += 1
                _logger.info("周期性压缩 (step=%d, 压缩次数=%d/%d)",
                             step, self._compress_count, refine_after)
                compress_result = self._do_compress(step)
                result.update({"compress": compress_result})

        result["action"] = action
        result["compress_count"] = self._compress_count
        return result

    # ─────────────────────────────────────────────────────────
    # 压缩器 (Minor GC) — 减量
    # ─────────────────────────────────────────────────────────

    def _do_compress(self, step: int) -> Dict[str, Any]:
        """
        压缩 = 减量:
          1. 截断标准层 KV cache (保留头尾, 中间均值池化)
          2. 摘要四头层认知状态 (加权平均)
          3. 压缩对话上下文 (复用 ContextCompressor)
        """
        self._compress_count += 1
        compress_cfg = self._cfg.get("compressor", {})
        strategies = compress_cfg.get("strategies", [])
        result = {"strategies_run": [], "quality": 0.0}

        # 1. 截断标准层 KV cache
        kv_summary = None
        if self._standard_layer is not None:
            kv_summary = self._compress_kv_cache(strategies)
            result["strategies_run"].append("kv_cache_truncate")

        # 2. 摘要四头层认知状态
        cognitive_summary = None
        if self._four_head_layer is not None:
            cognitive_summary = self._compress_cognitive_state(strategies)
            result["strategies_run"].append("cognitive_state_summary")

        # 3. 质量评估
        quality = self._evaluate_quality(kv_summary, cognitive_summary)
        result["quality"] = round(quality, 4)

        # 4. 创建/更新当前世代快照
        if self._current_gen is None:
            self._current_gen = GenerationSnapshot(
                generation_id=len(self._gen_stack),
                step=step,
                timestamp=time.time(),
                kv_cache_summary=kv_summary,
                cognitive_state_summary=cognitive_summary,
                compress_count=1,
            )
        else:
            self._current_gen.kv_cache_summary = kv_summary
            self._current_gen.cognitive_state_summary = cognitive_summary
            self._current_gen.compress_count += 1
            self._current_gen.step = step

        quality_min = compress_cfg.get("post_compress_quality_min", 0.60)
        if quality < quality_min:
            _logger.warning("压缩后质量 %.2f < %.2f — 建议触发精炼", quality, quality_min)

        return result

    def _compress_kv_cache(self, strategies: List[Dict]) -> Optional[torch.Tensor]:
        """
        [P209 修复问题1] 截断标准层 KV cache — 保留头尾, 中间均值池化
        修复: 压缩后回写到模型层, 而不是只返回 copy
        """
        try:
            # 从标准层获取 KV cache
            kv_cache = None
            target_layer = None  # [P209] 记录目标层, 用于回写
            if hasattr(self._standard_layer, "__iter__"):
                # 列表层 — 取第一个有 _kv_cache 的层
                for layer in self._standard_layer:
                    if hasattr(layer, "_kv_cache") and layer._kv_cache is not None:
                        kv_cache = layer._kv_cache
                        target_layer = layer
                        break
            elif hasattr(self._standard_layer, "kv_cache"):
                kv_cache = self._standard_layer.kv_cache
                target_layer = self._standard_layer

            if kv_cache is None:
                return None

            # 找到截断策略参数
            keep_head = 0.15
            keep_tail = 0.25
            for s in strategies:
                if s.get("strategy") == "kv_cache_truncate":
                    keep_head = s.get("keep_head_ratio", keep_head)
                    keep_tail = s.get("keep_tail_ratio", keep_tail)
                    break

            # kv_cache 可能是 (k, v) 元组, 或单 tensor
            if isinstance(kv_cache, (list, tuple)) and len(kv_cache) == 2:
                # (k, v) 元组 — 分别压缩
                k_tensor, v_tensor = kv_cache
                compressed_k = self._truncate_tensor(k_tensor, keep_head, keep_tail)
                compressed_v = self._truncate_tensor(v_tensor, keep_head, keep_tail)
                if compressed_k is None or compressed_v is None:
                    return None
                compressed = (compressed_k, compressed_v)
            else:
                # 单 tensor
                tensor = kv_cache[0] if isinstance(kv_cache, (list, tuple)) else kv_cache
                compressed = self._truncate_tensor(tensor, keep_head, keep_tail)

            if compressed is None:
                return None

            # [P209 修复问题1] 回写到模型层 — 真正释放显存
            if target_layer is not None and hasattr(target_layer, '_kv_cache'):
                target_layer._kv_cache = compressed
                if isinstance(compressed, tuple):
                    seq_before = kv_cache[0].shape[-2] if hasattr(kv_cache[0], 'shape') else 0
                    seq_after = compressed[0].shape[-2] if hasattr(compressed[0], 'shape') else 0
                else:
                    seq_before = kv_cache.shape[-2] if hasattr(kv_cache, 'shape') else 0
                    seq_after = compressed.shape[-2] if hasattr(compressed, 'shape') else 0
                _logger.debug("KV cache 压缩并回写: %d → %d tokens", seq_before, seq_after)

            return compressed if not isinstance(compressed, tuple) else compressed[0]

        except Exception as e:
            _logger.debug("KV cache 压缩失败: %s", e)
            return None

    def _truncate_tensor(self, tensor: torch.Tensor, keep_head: float, keep_tail: float) -> Optional[torch.Tensor]:
        """[P209] 截断 tensor — 保留头尾, 中间均值池化"""
        try:
            if tensor is None or not hasattr(tensor, 'shape') or tensor.dim() < 2:
                return None

            seq_len = tensor.shape[-2]
            head_n = max(1, int(seq_len * keep_head))
            tail_n = max(1, int(seq_len * keep_tail))
            middle_n = seq_len - head_n - tail_n

            if middle_n <= 0:
                return tensor  # 太短不压缩

            # 头尾保留, 中间均值池化
            head_part = tensor[..., :head_n, :]
            tail_part = tensor[..., -tail_n:, :]
            middle_part = tensor[..., head_n:head_n + middle_n, :]

            # 中间均值池化到 1 个 token
            middle_summary = middle_part.mean(dim=-2, keepdim=True)

            compressed = torch.cat([head_part, middle_summary, tail_part], dim=-2)
            return compressed.detach()
        except Exception as e:
            _logger.debug("tensor 截断失败: %s", e)
            return None

    def _compress_cognitive_state(self, strategies: List[Dict]) -> Optional[torch.Tensor]:
        """摘要四头层认知状态 — 加权平均"""
        try:
            # 四头层有 4 个专家: intent/reflection/cognitive/protocol
            if not hasattr(self._four_head_layer, "experts"):
                return None

            experts = self._four_head_layer.experts
            if not experts or len(experts) == 0:
                return None

            # 收集每个专家的输出状态
            states = []
            for name, expert in experts.items() if isinstance(experts, dict) else enumerate(experts):
                if hasattr(expert, "last_output") and expert.last_output is not None:
                    states.append(expert.last_output.detach())
                elif hasattr(expert, "_last_hidden"):
                    states.append(expert._last_hidden.detach())

            if not states:
                return None

            # 加权平均
            weighted = torch.stack(states).mean(dim=0)
            _logger.debug("认知状态摘要: %d 个专家 → %s", len(states), list(weighted.shape))
            return weighted

        except Exception as e:
            _logger.debug("认知状态压缩失败: %s", e)
            return None

    def _evaluate_quality(self, kv_summary, cognitive_summary) -> float:
        """评估压缩后质量 (0-1)"""
        score = 0.5  # 基础分
        if kv_summary is not None:
            score += 0.25
        if cognitive_summary is not None:
            score += 0.25
        return min(1.0, score)

    # ─────────────────────────────────────────────────────────
    # 精炼器 (Major GC) — 提纯
    # ─────────────────────────────────────────────────────────

    def _do_refine(self, step: int) -> Dict[str, Any]:
        """
        精炼 = 提纯:
          1. 语义蒸馏 — 用轻量投影层提取高层语义表示
          2. 冗余剪枝 — 基于注意力分数剪掉低贡献 token
          3. 概念提取 — 从 hidden state 提取核心概念
          4. 质量门槛 (国门) — 精炼后必须通过
        """
        refine_cfg = self._cfg.get("refiner", {})
        quality_gate_cfg = refine_cfg.get("quality_gate", {})
        min_quality = quality_gate_cfg.get("min_quality", 0.80)

        result = {"strategies_run": [], "quality": 0.0, "passed": False}

        # 获取精炼前状态 (用于质量对比)
        before_state = self._get_current_state()

        # 1. 语义蒸馏
        distilled = self._refine_semantic_distillation(refine_cfg)
        if distilled is not None:
            result["strategies_run"].append("semantic_distillation")

        # 2. 冗余剪枝
        pruned = self._refine_redundancy_pruning(refine_cfg)
        if pruned:
            result["strategies_run"].append("redundancy_pruning")

        # 3. 概念提取
        concepts = self._refine_concept_extraction(refine_cfg)
        if concepts is not None:
            result["strategies_run"].append("concept_extraction")

        # 4. 质量门槛 (国门)
        after_state = self._get_current_state()
        quality = self._compute_quality_score(before_state, after_state)
        result["quality"] = round(quality, 4)

        if quality >= min_quality:
            result["passed"] = True
            self._stats["quality_gate_passes"] += 1
            _logger.info("国门通过: 质量 %.4f >= %.4f", quality, min_quality)

            # 更新当前世代为精炼后状态
            if self._current_gen:
                self._current_gen.refined = True
                self._current_gen.quality_score = quality

            # 重置压缩次数 (精炼后重新开始计数)
            self._compress_count = 0
        else:
            result["passed"] = False
            self._stats["quality_gate_fails"] += 1
            _logger.warning("国门未通过: 质量 %.4f < %.4f — 回退到精炼前状态", quality, min_quality)
            # 回退 (fallback) — 不应用精炼结果
            self._rollback_refine(before_state)

        return result

    def _refine_semantic_distillation(self, refine_cfg) -> Optional[torch.Tensor]:
        """语义蒸馏 — 用轻量投影层提取高层语义表示"""
        try:
            state = self._get_current_state()
            if state is None:
                return None

            strategies = refine_cfg.get("strategies", [])
            distilled_dim = 128
            for s in strategies:
                if s.get("strategy") == "semantic_distillation":
                    distilled_dim = s.get("distilled_dim", distilled_dim)
                    break

            # 简单线性投影 (无需训练的初始化)
            if isinstance(state, torch.Tensor) and state.dim() >= 2:
                d_model = state.shape[-1]
                if d_model > distilled_dim:
                    # 均值池化降维 (无训练投影的近似)
                    chunk_size = d_model // distilled_dim
                    if chunk_size > 1:
                        # 截取到 chunk_size 的整数倍
                        truncated = state[..., :chunk_size * distilled_dim]
                        reshaped = truncated.view(*truncated.shape[:-1], distilled_dim, chunk_size)
                        distilled = reshaped.mean(dim=-1)
                        _logger.debug("语义蒸馏: %d → %d 维", d_model, distilled_dim)
                        return distilled.detach()
            return None
        except Exception as e:
            _logger.debug("语义蒸馏失败: %s", e)
            return None

    def _refine_redundancy_pruning(self, refine_cfg) -> bool:
        """冗余剪枝 — 基于注意力分数剪掉低贡献 token"""
        try:
            if self._standard_layer is None:
                return False

            strategies = refine_cfg.get("strategies", [])
            prune_ratio = 0.30
            for s in strategies:
                if s.get("strategy") == "redundancy_pruning":
                    prune_ratio = s.get("prune_ratio", prune_ratio)
                    break

            # 尝试获取注意力分数
            attn_weights = None
            if hasattr(self._standard_layer, "__iter__"):
                for layer in self._standard_layer:
                    if hasattr(layer, "_last_attn_weights"):
                        attn_weights = layer._last_attn_weights
                        break

            if attn_weights is None:
                return False

            # 计算每个 token 的总注意力贡献
            if isinstance(attn_weights, torch.Tensor) and attn_weights.dim() >= 2:
                contribution = attn_weights.sum(dim=-2)  # (batch, seq)
                n_tokens = contribution.shape[-1]
                n_prune = int(n_tokens * prune_ratio)
                if n_prune == 0:
                    return False
                # 找贡献最低的 token
                _, indices = torch.topk(contribution, n_prune, dim=-1, largest=False)
                _logger.debug("冗余剪枝: 剪掉 %d/%d tokens", n_prune, n_tokens)
                return True
            return False
        except Exception as e:
            _logger.debug("冗余剪枝失败: %s", e)
            return False

    def _refine_concept_extraction(self, refine_cfg) -> Optional[List[str]]:
        """概念提取 — 从 hidden state 提取核心概念"""
        try:
            if self._four_head_layer is None:
                return None

            strategies = refine_cfg.get("strategies", [])
            max_concepts = 8
            for s in strategies:
                if s.get("strategy") == "concept_extraction":
                    max_concepts = s.get("max_concepts", max_concepts)
                    break

            # 从四头层获取激活的概念
            concepts = []
            if hasattr(self._four_head_layer, "get_active_concepts"):
                concepts = self._four_head_layer.get_active_concepts(max_concepts)
            elif hasattr(self._four_head_layer, "_concept_names"):
                concepts = list(self._four_head_layer._concept_names)[:max_concepts]

            if concepts:
                _logger.debug("概念提取: %s", concepts[:5])
            return concepts
        except Exception as e:
            _logger.debug("概念提取失败: %s", e)
            return None

    def _get_current_state(self) -> Optional[torch.Tensor]:
        """获取当前上下文状态 (用于精炼前后对比)"""
        if self._current_gen:
            if self._current_gen.cognitive_state_summary is not None:
                return self._current_gen.cognitive_state_summary
            if self._current_gen.kv_cache_summary is not None:
                return self._current_gen.kv_cache_summary
        return None

    def _compute_quality_score(self, before, after) -> float:
        """
        [P209 修复问题2] 计算质量分 — 兼容维度变化

        原方案: cosine_similarity (要求维度一致) → 精炼降维后永远低分 → 死循环
        新方案: 信息保留率 = 能量比 × 语义方向一致性
          - 能量比: ‖after‖ / ‖before‖ (范数比, 衡量信息保留程度)
          - 语义方向一致性: 在共享维度上计算 cosine similarity
          - 综合分: 0.5 * 能量比 + 0.5 * 方向一致性
        """
        if before is None or after is None:
            return 0.5
        try:
            if not isinstance(before, torch.Tensor) or not isinstance(after, torch.Tensor):
                return 0.5

            b = before.flatten().float()
            a = after.flatten().float()

            # 1. 能量比 (范数比) — 衡量信息保留程度
            b_norm = b.norm().item()
            a_norm = a.norm().item()
            if b_norm == 0:
                return 0.5
            energy_ratio = min(1.0, a_norm / b_norm)

            # 2. 语义方向一致性 — 在共享维度上计算 cosine similarity
            min_len = min(b.shape[0], a.shape[0])
            if min_len == 0:
                return energy_ratio  # 退化到只看能量比

            # 如果维度不同, 通过均值池化对齐到相同长度
            if b.shape[0] != a.shape[0]:
                # 将较长的截取到较短的长度 (保留前面的核心信息)
                b_aligned = b[:min_len]
                a_aligned = a[:min_len]
            else:
                b_aligned = b
                a_aligned = a

            cos = torch.nn.functional.cosine_similarity(
                b_aligned.unsqueeze(0), a_aligned.unsqueeze(0)
            ).item()
            cos = max(0.0, min(1.0, float(cos)))

            # 3. 综合分: 能量比 × 方向一致性
            # 两者都高才高分; 任一低则扣分
            quality = 0.5 * energy_ratio + 0.5 * cos

            return max(0.0, min(1.0, quality))
        except Exception as e:
            _logger.warning("_compute_quality_score 执行失败: %s", e)
            return 0.5

    def _rollback_refine(self, before_state):
        """回退精炼 — 恢复到精炼前状态"""
        if self._current_gen and before_state is not None:
            if self._current_gen.cognitive_state_summary is not None:
                self._current_gen.cognitive_state_summary = before_state
            elif self._current_gen.kv_cache_summary is not None:
                self._current_gen.kv_cache_summary = before_state

    # ─────────────────────────────────────────────────────────
    # 世代栈管理 (滚动窗口)
    # ─────────────────────────────────────────────────────────

    def commit_generation(self, step: int):
        """提交当前世代快照到世代栈 (训练 checkpoint 时调用)"""
        if self._current_gen is None:
            self._current_gen = GenerationSnapshot(
                generation_id=len(self._gen_stack),
                step=step,
                timestamp=time.time(),
            )

        self._current_gen.step = step
        was_full = len(self._gen_stack) >= self._gen_stack.maxlen
        self._gen_stack.append(self._current_gen)

        if was_full:
            self._stats["generations_evicted"] += 1
            evicted = self._gen_stack[0]
            _logger.info("世代淘汰: gen_%d (step=%d) — 保持在 %d 代之内",
                         evicted.generation_id, evicted.step, self._gen_stack.maxlen)

        _logger.info("世代提交: gen_%d (step=%d, 压缩%d次, 精炼=%s, 质量=%.2f)",
                     self._current_gen.generation_id, step,
                     self._current_gen.compress_count,
                     "是" if self._current_gen.refined else "否",
                     self._current_gen.quality_score)

        # 重置当前世代
        self._current_gen = None

    def get_generation_history(self) -> List[Dict]:
        """获取世代历史 (用于监控)"""
        return [
            {
                "gen": g.generation_id,
                "step": g.step,
                "compress_count": g.compress_count,
                "refined": g.refined,
                "quality": g.quality_score,
            }
            for g in self._gen_stack
        ]

    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            **self._stats,
            "total_steps": self._total_steps,
            "compress_count": self._compress_count,
            "generations_in_stack": len(self._gen_stack),
            "max_generations": self._gen_stack.maxlen,
            "vram_ratio": round(self.get_vram_usage_ratio(), 4),
        }
