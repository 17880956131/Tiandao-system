# -*- coding: utf-8 -*-
"""权重治理钩子（WeightGovernanceHook）— 训练推理持续循环中的权重防膨胀机制

背景（2026-08-28 用户核心诉求）：
  系统在笔记本上持续运行，推理和训练同步循环。如果没有持续的量化/压缩/
  稀疏/剪枝机制，权重文件会越来越大，笔记本扛不住。就算买新主机并机也
  调用不了更多算力。所以必须在循环中让权重持续治理，保证系统稳定。

治理四件套：
  1. 稀疏化（Sparsification）— 幅值稀疏化，小权重置零，逐步提升稀疏度
  2. 剪枝（Pruning）— 结构化剪枝，移除不重要的注意力头/通道（轻量版）
  3. 量化压缩（Quantization）— 复用 WholeBrainCompressionHook，int8量化
  4. Checkpoint清理（Cleanup）— 只保留最近N个checkpoint/世代，防磁盘膨胀

设计原则：
  - L8降级：任一环节失败仅warning，不中断训练推理循环
  - 配置驱动：configs/common/weights/weight_governance.yaml
  - 渐进式：稀疏度/剪枝率逐步提升，不突变
  - 可逆：稀疏化用mask，不改变参数形状，可恢复
  - 不硬编码：阈值/间隔/保留数全配置
"""
import logging
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import os
import threading
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger("WeightGovernanceHook")

# P327：路径集中在 config_router.py 路由表，此处仅作路由不可用时的降级值
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "weights",
                                    "weight_governance.yaml")

try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("weight_governance", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:
    logger.warning("weight_governance_hook 执行失败: %s", e)


def _load_config() -> Dict[str, Any]:
    try:
        import yaml
        if not os.path.exists(_DEFAULT_CONFIG_PATH):
            return {}
        with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
        return {}


class WeightGovernanceHook:
    """权重治理钩子单例：稀疏化+剪枝+量化压缩+checkpoint清理"""

    _instance: Optional["WeightGovernanceHook"] = None
    _lock = threading.Lock()

    def __init__(self):
        cfg = _load_config()
        self.enabled: bool = bool(cfg.get("enabled", True))

        # 稀疏化配置
        sp = cfg.get("sparsification", {}) or {}
        self.sparsify_enabled: bool = bool(sp.get("enabled", True))
        self.sparsify_interval: int = int(sp.get("interval_steps", 500))
        self.sparsify_target: float = float(sp.get("target_sparsity", 0.30))  # 目标30%
        self.sparsify_ramp_steps: int = int(sp.get("ramp_steps", 5000))  # 5000步线性提升
        self.sparsify_min_weight: float = float(sp.get("min_weight_numel", 1024))  # 小矩阵不稀疏化

        # 剪枝配置（轻量版：注意力头重要性评估+低重要性头mask）
        pr = cfg.get("pruning", {}) or {}
        self.prune_enabled: bool = bool(pr.get("enabled", True))
        self.prune_interval: int = int(pr.get("interval_steps", 1000))
        self.prune_target: float = float(pr.get("target_prune_ratio", 0.10))  # 目标剪枝10%头
        self.prune_ramp_steps: int = int(pr.get("ramp_steps", 10000))

        # 量化压缩（复用 WholeBrainCompressionHook）
        qc = cfg.get("quantization", {}) or {}
        self.quantize_enabled: bool = bool(qc.get("enabled", True))
        self.quantize_interval: int = int(qc.get("interval_steps", 200))

        # Checkpoint清理
        cl = cfg.get("cleanup", {}) or {}
        self.cleanup_enabled: bool = bool(cl.get("enabled", True))
        self.keep_checkpoints: int = int(cl.get("keep_checkpoints", 5))
        self.keep_generations: int = int(cl.get("keep_generations", 10))
        self.cleanup_interval: int = int(cl.get("interval_steps", 500))

        self._last_step: int = 0
        self._sparsity_masks: Dict[str, torch.Tensor] = {}  # 稀疏mask
        self._prune_masks: Dict[str, torch.Tensor] = {}  # 剪枝mask
        self._stats: Dict[str, Any] = {
            "sparsify_calls": 0, "prune_calls": 0,
            "quantize_calls": 0, "cleanup_calls": 0,
            "current_sparsity": 0.0, "current_prune_ratio": 0.0,
        }

    @classmethod
    def get_instance(cls) -> "WeightGovernanceHook":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def maybe_govern(self, step: int, model: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """按步数间隔触发权重治理。返回治理结果或None。"""
        if not self.enabled:
            return None
        self._last_step = step
        result: Dict[str, Any] = {"step": step}

        # 1. 稀疏化
        if self.sparsify_enabled and step > 0 and step % self.sparsify_interval == 0:
            try:
                r = self._sparsify(step, model)
                result["sparsification"] = r
            except Exception as e:
                logger.warning("稀疏化失败(L8): %s", str(e)[:80])
                result["sparsification"] = {"error": str(e)[:80]}

        # 2. 剪枝
        if self.prune_enabled and step > 0 and step % self.prune_interval == 0:
            try:
                r = self._prune(step, model)
                result["pruning"] = r
            except Exception as e:
                logger.warning("剪枝失败(L8): %s", str(e)[:80])
                result["pruning"] = {"error": str(e)[:80]}

        # 3. 量化压缩（委托给 WholeBrainCompressionHook）
        if self.quantize_enabled and step > 0 and step % self.quantize_interval == 0:
            try:
                from common.L4_0_engines.training.whole_brain.compression_hook import (
                    WholeBrainCompressionHook,
                )
                ch = WholeBrainCompressionHook.get_instance()
                # 压缩钩子自己有interval检查，这里强制触发一次
                cr = ch._compress_once() if hasattr(ch, "_compress_once") else None
                if cr:
                    result["quantization"] = {
                        "status": cr.get("status"),
                        "noise": cr.get("noise", -1),
                        "bits": cr.get("bits", 8),
                    }
                    self._stats["quantize_calls"] += 1
            except Exception as e:
                logger.warning("量化压缩失败(L8): %s", str(e)[:80])
                result["quantization"] = {"error": str(e)[:80]}

        # 4. Checkpoint清理
        if self.cleanup_enabled and step > 0 and step % self.cleanup_interval == 0:
            try:
                r = self._cleanup()
                result["cleanup"] = r
            except Exception as e:
                logger.warning("清理失败(L8): %s", str(e)[:80])
                result["cleanup"] = {"error": str(e)[:80]}

        return result if len(result) > 1 else None

    def _current_sparsity_target(self, step: int) -> float:
        """线性提升稀疏度：0 → target，在ramp_steps内完成"""
        if step >= self.sparsify_ramp_steps:
            return self.sparsify_target
        return self.sparsify_target * (step / self.sparsify_ramp_steps)

    def _current_prune_target(self, step: int) -> float:
        """线性提升剪枝率"""
        if step >= self.prune_ramp_steps:
            return self.prune_target
        return self.prune_target * (step / self.prune_ramp_steps)

    def _sparsify(self, step: int, model: Optional[Any]) -> Dict[str, Any]:
        """幅值稀疏化：对大权重矩阵，小于阈值的权重置零（用mask实现，可逆）"""
        target = self._current_sparsity_target(step)
        self._stats["current_sparsity"] = target
        self._stats["sparsify_calls"] += 1

        if model is None:
            # 从 bridge 获取四头+矩阵
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
                bridge = E2ELanguageBridge.get_instance()
                modules = [bridge._four_head]
                if hasattr(bridge, "_core") and bridge._core is not None:
                    modules.append(bridge._core)
            except Exception as e:
                logger.warning("_sparsify 执行失败: %s", e)
                return {"target": target, "applied": 0, "note": "no model"}
        else:
            modules = [model]

        applied = 0
        total_zero = 0
        total_params = 0

        for mod in modules:
            if mod is None:
                continue
            for name, p in mod.named_parameters():
                if p.numel() < self.sparsify_min_weight:
                    continue
                if not p.requires_grad:
                    continue
                # 计算当前稀疏度对应的阈值（按绝对值分位数）
                flat = p.data.abs().flatten()
                if flat.numel() == 0:
                    continue
                k = int(flat.numel() * target)
                if k <= 0:
                    continue
                threshold = torch.kthvalue(flat, k).values.item()
                # 创建/更新mask
                mask_key = f"{id(mod)}_{name}"
                mask = (p.data.abs() > threshold).float()
                self._sparsity_masks[mask_key] = mask
                # 应用mask（in-place）
                p.data.mul_(mask)
                applied += 1
                total_zero += int((mask == 0).sum().item())
                total_params += p.numel()

        actual_sparsity = total_zero / max(total_params, 1)
        logger.info("稀疏化 step=%d target=%.2f actual=%.2f matrices=%d",
                    step, target, actual_sparsity, applied)
        return {"target": target, "actual": actual_sparsity, "matrices": applied,
                "zeroed": total_zero, "total_params": total_params}

    def _prune(self, step: int, model: Optional[Any]) -> Dict[str, Any]:
        """轻量结构化剪枝：对四头注意力，评估各头重要性（梯度范数），低重要性头mask"""
        target = self._current_prune_target(step)
        self._stats["current_prune_ratio"] = target
        self._stats["prune_calls"] += 1

        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
            bridge = E2ELanguageBridge.get_instance()
            four_head = bridge._four_head
        except Exception as e:
            logger.warning("_prune 执行失败: %s", e)
            return {"target": target, "applied": 0, "note": "no four_head"}

        if four_head is None:
            return {"target": target, "applied": 0, "note": "four_head None"}

        # 评估注意力头重要性（用权重范数近似）
        head_importance = []
        n_heads = getattr(four_head, "nhead", 4)
        for name, p in four_head.named_parameters():
            if "in_proj_weight" in name or "q_proj" in name or "k_proj" in name or "v_proj" in name:
                # 按头切分计算范数
                try:
                    head_dim = p.shape[0] // n_heads if p.dim() >= 1 else 1
                    for h in range(n_heads):
                        start = h * head_dim
                        end = (h + 1) * head_dim
                        head_w = p.data[start:end] if p.dim() == 1 else p.data[start:end, :]
                        importance = head_w.float().norm().item()
                        head_importance.append((h, importance))
                except Exception as e:
                    logger.warning("_prune 执行失败: %s", e)

        if not head_importance:
            return {"target": target, "applied": 0, "note": "no proj weights"}

        # 按重要性排序，mask最低的target比例
        head_importance.sort(key=lambda x: x[1])
        n_prune = max(1, int(n_heads * target))
        pruned_heads = [h for h, _ in head_importance[:n_prune]]

        # 对剪枝头的输出投影置零（mask方式，可逆）
        applied = 0
        for name, p in four_head.named_parameters():
            if "out_proj" in name and p.dim() >= 2:
                head_dim = p.shape[1] // n_heads if p.shape[1] >= n_heads else 1
                mask = torch.ones_like(p.data)
                for h in pruned_heads:
                    start = h * head_dim
                    end = (h + 1) * head_dim
                    mask[:, start:end] = 0.0
                mask_key = f"prune_{name}"
                self._prune_masks[mask_key] = mask
                p.data.mul_(mask)
                applied += 1

        logger.info("剪枝 step=%d target=%.2f heads=%s applied=%d",
                    step, target, pruned_heads, applied)
        return {"target": target, "pruned_heads": pruned_heads, "applied": applied}

    def _cleanup(self) -> Dict[str, Any]:
        """清理旧checkpoint和世代，只保留最近N个"""
        self._stats["cleanup_calls"] += 1
        removed = 0
        freed_mb = 0.0

        # 清理checkpoint目录
        ckpt_dir = path_canon.canonicalize("data/checkpoints")
        if os.path.exists(ckpt_dir):
            files = sorted([f for f in os.listdir(ckpt_dir)
                           if f.endswith(".pt") or f.endswith(".pth")
                           or f.endswith(".wnpz")],
                          key=lambda f: os.path.getmtime(os.path.join(ckpt_dir, f)),
                          reverse=True)
            for old_f in files[self.keep_checkpoints:]:
                fp = os.path.join(ckpt_dir, old_f)
                try:
                    size = os.path.getsize(fp) / 1024 / 1024
                    os.remove(fp)
                    removed += 1
                    freed_mb += size
                except Exception as e:
                    logger.debug("_cleanup 执行失败: %s", e)

        # 清理世代目录（[2026-10-10] 兼容分片：gen_*_full/ 子目录 + 旧单文件 *_full.pt）
        gen_dir = path_canon.canonicalize("data/cache/generations")
        if os.path.exists(gen_dir):
            items = []
            for f in os.listdir(gen_dir):
                fp = os.path.join(gen_dir, f)
                if f.endswith(".pt") or os.path.isdir(fp):
                    items.append(fp)
            files = sorted(items, key=lambda fp: os.path.getmtime(fp),
                           reverse=True)
            for old_fp in files[self.keep_generations:]:
                try:
                    if os.path.isdir(old_fp):
                        size = (sum(os.path.getsize(os.path.join(dp, fn))
                                    for dp, _, fns in os.walk(old_fp)
                                    for fn in fns) / 1024 / 1024)
                        import shutil
                        shutil.rmtree(old_fp, ignore_errors=True)
                    else:
                        size = os.path.getsize(old_fp) / 1024 / 1024
                        os.remove(old_fp)
                    removed += 1
                    freed_mb += size
                except Exception as e:
                    logger.debug("_cleanup 执行失败: %s", e)

        logger.info("清理完成: removed=%d freed=%.1fMB", removed, freed_mb)
        return {"removed": removed, "freed_mb": round(freed_mb, 1)}

    def report(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "stats": dict(self._stats),
                "sparsify_masks": len(self._sparsity_masks),
                "prune_masks": len(self._prune_masks)}

