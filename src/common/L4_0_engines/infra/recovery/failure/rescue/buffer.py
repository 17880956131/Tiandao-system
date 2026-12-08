# -*- coding: utf-8 -*-
"""
失败样本救援缓冲 — 对标 MusaCoder BDR (Buffered Dynamic Retry)
===============================================================

从 MusaCoder BDR 吸收:
  - 失败样本不丢弃 → 包装成"修复任务" → 低概率重新学习
  - 动态缓冲池: 任务描述 + 错误诊断 + 失败代码 → 新任务
  - 从完全失败中恢复学习信号

对标 MusaCoder 论文:
  "BDR 将任务描述、失败的代码和报错信息打包成一个新任务，
   放入一个动态缓存池。模型会以较低概率从中学习如何修复自己的错误，
   从而挽救原本无学习价值的失败样本。"

Tiandao 实现:
  - RescueEntry: 记录失败个体 + 诊断 + 重试计数
  - FailureRescueBuffer: 动态池 + 重试调度 + 过期清理
  - rescue_and_retry(): 以概率 p_retry 重新变异失败的架构配置
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import copy
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class RescueEntry:
    """一条失败救援记录 — 对标 BDR 缓冲池条目"""
    config_snapshot: Dict[str, Any]
    fingerprint: str
    original_score: float = 0.0
    failure_reason: str = ""
    failure_diagnosis: str = ""
    rescue_count: int = 0
    max_rescue_attempts: int = 3
    created_at: float = field(default_factory=time.time)
    last_retry_at: float = 0.0
    rescue_history: List[Dict] = field(default_factory=list)

    def can_retry(self) -> bool:
        return self.rescue_count < self.max_rescue_attempts

    def mark_rescue_attempt(self, new_score: float, new_diagnosis: str,
                             new_modules: int, result: str):
        self.rescue_count += 1
        self.last_retry_at = time.time()
        self.rescue_history.append({
            "attempt": self.rescue_count,
            "score": new_score,
            "modules": new_modules,
            "diagnosis": new_diagnosis[:100],
            "result": result,  # "rescued" / "failed_again" / "improved"
            "timestamp": time.time(),
        })


class FailureRescueBuffer(BaseModule):
    """失败样本救援缓冲 — 对标 MusaCoder BDR

    核心算法:
      1. 验证失败 → 包装为 RescueEntry → 加入缓冲池
      2. 低概率 (p_retry=0.15) 从池中取出 → 重新变异 + 重新验证
      3. 如果修复成功 → 从池中移除 + 提升到主种群
      4. 重试超过 max_attempts → 从池中移除 (放弃)
      5. 缓冲池定期清理过期条目 (TTL)

    用法:
      buffer = FailureRescueBuffer(max_size=50, p_retry=0.15)
      buffer.add_failure(failed_config, score=0.1, reason="NaN output")
      rescued = buffer.retry_and_rescue(evolver, validator)
    """

    def __init__(self, max_size: int = 50, p_retry: float = 0.15,
                 max_attempts: int = 3, entry_ttl_s: float = 3600.0):
        self._pool: List[RescueEntry] = []
        self._max_size = max_size
        self._p_retry = p_retry
        self._max_attempts = max_attempts
        self._entry_ttl_s = entry_ttl_s

        self._total_added = 0
        self._total_rescued = 0
        self._total_failed = 0

    def add_failure(self, config: Dict[str, Any],
                     score: float = 0.0,
                     reason: str = "",
                     diagnosis: str = "") -> Optional[str]:
        """添加失败样本到缓冲池

        Args:
            config: 失败的架构配置
            score: 失败分数
            reason: 简短失败原因
            diagnosis: 详细诊断 (对标 MooreEval 的结构化诊断)

        Returns:
            fingerprint 或 None (池满不入)
        """
        fp = self._fingerprint(config)

        # 去重检查
        for entry in self._pool:
            if entry.fingerprint == fp:
                return None

        # 池满替换
        if len(self._pool) >= self._max_size:
            # 替换最旧的条目
            oldest = min(self._pool, key=lambda e: e.created_at)
            self._pool.remove(oldest)

        entry = RescueEntry(
            config_snapshot=copy.deepcopy(config),
            fingerprint=fp,
            original_score=score,
            failure_reason=reason,
            failure_diagnosis=diagnosis,
            max_rescue_attempts=self._max_attempts,
        )
        self._pool.append(entry)
        self._total_added += 1
        return fp

    def retry_and_rescue(self, evolver, validator,
                          consciousness_state: Dict = None
                          ) -> List[Tuple[Dict[str, Any], float]]:
        """从缓冲池取样本重试救援 — 对标 BDR 动态重试

        Args:
            evolver: ArchitectureEvolver 实例
            validator: SandboxModuleValidator 或 MooreEvalPipeline 实例
            consciousness_state: 可选意识状态 (用于引导变异方向)

        Returns:
            [(rescued_config, new_score), ...] — 成功救援的列表
        """
        # 清理过期
        self._clean_expired()

        if not self._pool:
            return []

        rescued_list = []

        for entry in self._pool[:]:  # 遍历副本
            if not entry.can_retry():
                self._total_failed += 1
                self._pool.remove(entry)
                continue

            # 以概率 p_retry 决定是否救援
            r = hash(entry.fingerprint + str(time.time_ns())) % 1000 / 1000.0
            if r >= self._p_retry:
                continue

            # 基于失败原因引导变异方向
            mutated_config = self._guided_mutate(
                entry.config_snapshot, entry.failure_reason, evolver,
            )

            # 重新验证
            new_score = self._re_validate(mutated_config, validator)

            # 记录
            if new_score > entry.original_score + 0.01:
                # 修复成功
                entry.mark_rescue_attempt(new_score, "rescued",
                                          self._count_modules(mutated_config),
                                          "rescued")
                rescued_list.append((mutated_config, new_score))
                self._total_rescued += 1
                self._pool.remove(entry)

                logger.info(
                    "[BDR] 成功救援: %s score %.3f→%.3f attempts=%d",
                    entry.fingerprint[:8],
                    entry.original_score, new_score,
                    entry.rescue_count,
                )
            else:
                # 继续留在池中
                entry.mark_rescue_attempt(new_score, "no_improvement",
                                          self._count_modules(mutated_config),
                                          "failed_again")

        return rescued_list

    def _guided_mutate(self, config: Dict, failure_reason: str,
                        evolver) -> Dict:
        """基于失败原因的引导变异

        对标 BDR 的核心思想: 不是随机变异，而是根据失败原因有针对性地修改。

        失败原因 → 引导方向:
          import_failed    → 替换模块 python_path
          NaN              → 降低 lr_scale / 添加归一化
          degenerate       → 增加层 / 调整 args
          timeout          → 减少模块复杂度
          anti_cheat       → 清理代码 (此处通过变异自然筛选)
          zero_variance    → 增加 trainable 概率
        """
        mutated = copy.deepcopy(config)
        layers = self._get_layers(mutated)

        if not layers:
            # fallback: 用 evolver 随机变异
            return evolver._mutate(mutated)

        failure_lower = failure_reason.lower()

        for layer_def in layers:
            modules = layer_def.get("modules", [])
            for mod in modules:
                if "nan" in failure_lower or "zero" in failure_lower:
                    # NaN: 降低学习率尺度
                    if mod.get("lr_scale", 0) > 0:
                        mod["lr_scale"] = round(mod["lr_scale"] * 0.5, 3)
                    # 增加 args 中的归一化参数
                    if "args" in mod and isinstance(mod["args"], dict):
                        mod["args"]["norm_type"] = "layer"

                if "degenerate" in failure_lower:
                    # 退化: 增加 args 维度
                    if "args" in mod and isinstance(mod["args"], dict):
                        for key in ["d_model", "hidden_dim", "dim"]:
                            if key in mod["args"]:
                                mod["args"][key] = int(mod["args"][key] * 1.5)

                if "timeout" in failure_lower or "slow" in failure_lower:
                    # 超时: 减少 args 维度
                    if "args" in mod and isinstance(mod["args"], dict):
                        for key in ["d_model", "hidden_dim", "dim"]:
                            if key in mod["args"]:
                                mod["args"][key] = max(
                                    8, int(mod["args"][key] * 0.5)
                                )

                if "import" in failure_lower or "not found" in failure_lower:
                    # 导入失败: 随机选择一个同层的活跃模块替换
                    all_mods = self._get_all_known_modules(layer_def.get("id"))
                    if all_mods and len(all_mods) > 1:
                        import random
                        replacement = random.choice(all_mods)
                        mod["python_path"] = replacement.get("python_path", mod.get("python_path"))
                        mod["class_name"] = replacement.get("class_name", mod.get("class_name"))

        return mutated

    def _re_validate(self, config: Dict, validator) -> float:
        """重新验证修复后的配置"""
        try:
            # 使用 MooreEval 风格验证
            if hasattr(validator, "evaluate_architecture"):
                result = validator.evaluate_architecture(config)
                return float(result.get("total_score", 0))
            # 使用旧版 SandboxModuleValidator
            elif hasattr(validator, "test_full_architecture"):
                result = validator.test_full_architecture(config)
                return float(result.get("overall_score", 0))
        except Exception as e:
            logger.debug("[BDR] re-validate: %s", e)
        return 0.0

    def _clean_expired(self):
        now = time.time()
        self._pool = [
            e for e in self._pool
            if now - e.created_at < self._entry_ttl_s
        ]

    def _guided_mutate_config(self, entry: RescueEntry, evolver) -> Dict:
        """基于失败诊断的引导变异 — 复用 _guided_mutate"""
        return self._guided_mutate(
            entry.config_snapshot, entry.failure_diagnosis, evolver
        )

    def _fingerprint(self, config: Dict) -> str:
        import json
        return hashlib.sha256(
            json.dumps(config, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]

    def _get_layers(self, config: Dict) -> List[Dict]:
        model = config.get("model", config)
        return model.get("layers", [])

    def _count_modules(self, config: Dict) -> int:
        layers = self._get_layers(config)
        return sum(len(l.get("modules", [])) for l in layers)

    def _get_all_known_modules(self, layer_id: str) -> List[Dict]:
        """获取已知模块列表 — 用于替换失败模块"""
        try:
            import yaml
            try:
                from common.L3_0_base.config.config_router import get_config_path
                from common.L1_0_definitions.constants.path_constants import CONFIG_DIR
                _cfg_path = get_config_path("layer5_engines", required=False)
                if not _cfg_path:
                    _cfg_path = str(CONFIG_DIR / "model" / "layers" / "layer5_engines.yaml")
            except Exception as e:
                logger.warning("_get_all_known_modules 执行失败: %s", e)
                _cfg_path = None
            with open(_cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            model = cfg.get("model", cfg)
            layers = model.get("layers", [])
            for layer_def in layers:
                if layer_def.get("id") == layer_id:
                    return layer_def.get("modules", [])
        except Exception as e:
            logger.warning("_get_all_known_modules 执行失败: %s", e)
        return []

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "pool_size": len(self._pool),
            "max_size": self._max_size,
            "total_added": self._total_added,
            "total_rescued": self._total_rescued,
            "total_failed": self._total_failed,
            "rescue_rate": (
                self._total_rescued / max(self._total_added, 1)
            ),
            "avg_rescue_attempts": (
                sum(e.rescue_count for e in self._pool) / max(len(self._pool), 1)
            ),
        }


__all__ = ["FailureRescueBuffer", "RescueEntry"]
