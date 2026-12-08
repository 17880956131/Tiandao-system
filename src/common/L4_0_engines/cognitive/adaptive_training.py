# -*- coding: utf-8 -*-
"""自适应训练调节器（AdaptiveTrainingRegulator）— 系统论诊断⑥落地

问题（实锤）：训练→评估→再训练自适应调节缺失——评估是"事后体检"
（三重验收脚本手动跑），不达标不会自动触发增训，能力增长无自组织。

方案（复用不重造）：
  - 复用 WholeBrainTrainingEngine.evaluate（补丁34 内建质量评估：
    LQ8 覆盖率/平均长度/KL）+ TFT-01 desc 口径（样本生成可描述率）
  - 复用 LanguageCheckpoint 续训模式（P88/P91 先例：不 reset 续训）
  - 闭环：训练 N 步 → 间隔评估 → desc < 达标线 → 自动续训 M 步 → 再评估
    → 达标停止 / 达最大轮次停止
  - 配置驱动（unified_training.yaml adaptive_training 段，默认关零回归）
  - L8：评估/续训不可用 → 记录降级跳过，不阻塞主训练

接线：WholeBrainTrainingEngine.run_unified_step 按间隔调用 maybe_check(step, engine)。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger("adaptive_training")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


class AdaptiveTrainingRegulator:
    """训练→评估→再训练自适应调节器（单例，懒加载）。

    与 MemoryToCorpusHook 同层（认知引擎），复用引擎内建评估与续训；
    不新建训练框架/评估框架（L16 复用不重造）。
    """

    _instance: Optional["AdaptiveTrainingRegulator"] = None

    @classmethod
    def get_instance(cls) -> "AdaptiveTrainingRegulator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试隔离：重置单例（下次 get_instance 重新加载配置）"""
        cls._instance = None

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._stats: Dict[str, Any] = {
            "calls": 0, "evaluations": 0, "retrain_rounds": 0,
            "pass": 0, "fail": 0, "degraded": 0,
            "last_desc": None, "last_status": None, "last_error": None,
        }
        self._cfg: Dict[str, Any] = (config if config is not None
                                     else self._load_config())

    def _load_config(self) -> Dict[str, Any]:
        """adaptive_training 配置段（unified_training.yaml，L8 缺失→空默认关）

        [P892] P327/P363：改走 config_router 统一路由（真实文件位于
        configs/services/training/unified/unified_training.yaml）；旧硬编码
        configs/unified_training.yaml 相对路径在仓库不存在，导致翻 enabled 不生效。
        路由不可用时降级旧路径，仍失败返回空（默认关，零回归）。
        """
        try:
            from common.L3_0_base.config.config_router import (
                load_yaml_config,
            )
            c = load_yaml_config("unified_training", required=False) or {}
            return c.get("adaptive_training") or {}
        except Exception as e:  # noqa: BLE001 — 路由不可走降级旧路径
            logger.debug("_load_config 执行失败: %s", e)
        try:
            import yaml
            with open(os.path.join(_ROOT, "configs", "unified_training.yaml"),
                      "r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            return c.get("adaptive_training") or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("adaptive_training 配置加载失败(默认关): %s", str(e)[:80])
            return {}

    # ── 配置访问 ──

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.get("enabled", False))

    def _interval(self) -> int:
        return max(1, int(self._cfg.get("eval_interval_steps", 50)))

    def _desc_floor(self) -> float:
        return float(self._cfg.get("desc_floor", 0.5))

    def _retrain_steps(self) -> int:
        return max(1, int(self._cfg.get("retrain_steps", 20)))

    def _max_rounds(self) -> int:
        return max(1, int(self._cfg.get("max_retrain_rounds", 2)))

    def _n_samples(self) -> int:
        return max(1, int(self._cfg.get("n_samples", 8)))

    # ── 核心闭环 ──

    def maybe_check(self, step: int, engine: Any) -> Dict[str, Any]:
        """间隔步触发：评估 → 不达标自动续训 → 再评估（闭环）。

        调用方：WholeBrainTrainingEngine.run_unified_step（L8 包裹）。
        配置关闭（enabled=false）→ 立即返回零回归。
        step 未到间隔 → 不评估（返回 not_interval）。
        desc ≥ 达标线 → 记录 pass（needs_retrain=False）。
        desc < 达标线 且 rounds < max → 自动续训 retrain_steps 步 → 再评估。
        L8：引擎不可用/评估失败 → 记录降级，不 crash 不阻塞。
        """
        self._stats["calls"] += 1
        if not self.enabled:
            return {"ok": False, "reason": "disabled"}
        interval = self._interval()
        if step % interval != 0:
            return {"ok": False, "reason": "not_interval"}
        try:
            desc = self.evaluate_desc(engine)
            self._stats["evaluations"] += 1
            if desc is None:
                self._stats["degraded"] += 1
                self._stats["last_status"] = "eval_failed"
                self._stats["last_error"] = "desc 评估不可用（L8 降级）"
                return {"ok": False, "reason": "eval_failed"}
            self._stats["last_desc"] = round(float(desc), 4)
            if desc >= self._desc_floor():
                self._stats["pass"] += 1
                self._stats["last_status"] = "pass"
                return {"ok": True, "desc": round(float(desc), 4),
                        "status": "pass", "retrain": False}
            # 不达标 → 自动续训（达最大轮次则停止）
            if self._stats["retrain_rounds"] >= self._max_rounds():
                self._stats["fail"] += 1
                self._stats["last_status"] = "max_rounds"
                return {"ok": True, "desc": round(float(desc), 4),
                        "status": "max_rounds", "retrain": False,
                        "retrain_rounds": self._stats["retrain_rounds"]}
            self._stats["retrain_rounds"] += 1
            retrained = self._retrain(engine)
            if not retrained:
                self._stats["degraded"] += 1
                self._stats["last_status"] = "retrain_failed"
                self._stats["last_error"] = "续训失败（L8 降级）"
                return {"ok": False, "reason": "retrain_failed"}
            # 续训后再评估
            desc2 = self.evaluate_desc(engine)
            self._stats["evaluations"] += 1
            if desc2 is None:
                self._stats["degraded"] += 1
                self._stats["last_status"] = "reeval_failed"
                self._stats["last_error"] = "续训后评估不可用（L8 降级）"
                return {"ok": False, "reason": "reeval_failed"}
            self._stats["last_desc"] = round(float(desc2), 4)
            passed2 = desc2 >= self._desc_floor()
            self._stats["pass" if passed2 else "fail"] += 1
            self._stats["last_status"] = "pass_after_retrain" if passed2 \
                else "still_below"
            return {"ok": True, "desc": round(float(desc2), 4),
                    "status": self._stats["last_status"],
                    "retrain": True,
                    "retrain_rounds": self._stats["retrain_rounds"]}
        except Exception as e:  # noqa: BLE001 — L8 优雅降级
            self._stats["degraded"] += 1
            self._stats["last_status"] = "exception"
            self._stats["last_error"] = repr(e)[:120]
            logger.debug("自适应训练调节降级: %s", repr(e)[:120])
            return {"ok": False, "reason": f"exception: {repr(e)[:80]}"}

    # ── 评估 ──

    def evaluate_desc(self, engine: Any) -> Optional[float]:
        """desc 评估：复用 engine.evaluate 生成采样 → TFT-01 口径可描述率。

        TFT-01 口径：样本 len≥6 且 CJK 占比≥0.4 且非复读 → describable；
        desc = describable / n。L8：评估不可用 → None（调用方降级）。
        """
        try:
            ev = engine.evaluate(n_samples=self._n_samples(),
                                 max_len=48, temperature=0.8, top_k=20)
            if not ev or not ev.get("ok"):
                return None
            samples = ev.get("samples") or []
            if not samples:
                return None
            def _diag(t: str) -> bool:
                if not t:
                    return False
                n = len(t)
                if n < 6:
                    return False
                cjk = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
                if cjk / n < 0.4:
                    return False
                return not any(t.count(t[i:i + 2]) >= 3
                               for i in range(n - 1))
            ds = [1 if _diag(t) else 0 for t in samples]
            return float(sum(ds) / max(1, len(ds)))
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("desc 评估降级: %s", repr(e)[:120])
            return None

    # ── 续训 ──

    def _retrain(self, engine: Any) -> bool:
        """不达标自动续训：循环 run_unified_step retrain_steps 步。

        复用引擎统一单步（补丁8-4 专用优化器），不复制训练逻辑；
        L8：单步返回 None（e2e 不可用）连续失败 → 返回 False 由调用方降级。
        """
        steps = self._retrain_steps()
        fails = 0
        try:
            for _ in range(steps):
                r = engine.run_unified_step("")
                if r is None:
                    fails += 1
                    if fails >= 3:
                        return False
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("自动续训降级: %s", repr(e)[:120])
            return False
        return True

    # ── 状态 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：配置 + 统计（供健康面板/审计消费）"""
        return {
            "enabled": self.enabled,
            "config": dict(self._cfg),
            "stats": dict(self._stats),
        }
