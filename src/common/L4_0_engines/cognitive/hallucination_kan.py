# -*- coding: utf-8 -*-
"""
可解释幻觉判定函数 — Phase 10-补丁24-落点2（KAN 方案框架先行）

KAN 方案落点2：幻觉验证机制 KAN 化——把"陈述/产物是否幻觉"从黑盒打分升级为
**可解释判定函数**：特征维度（知识图谱命中率/记忆命中率/自洽性/句式复杂度）
→ 幻觉概率，每条特征的贡献用样条曲线表达（可读"哪条特征把判定推向幻觉"）。

框架先行（与语言质量解耦）：
  - 不依赖语言生成质量：构造标注样本（正=幻觉/负=非幻觉）直接训练可解释判定函数
  - 真实幻觉率测试（对真实语言产物采样标注）留待语言质量全量训练达标后接入
  - 特征值当前为探针占位；真实接入时由语言质量管线提供（KG 检索命中/记忆回放
    命中/自洽性校验/句式复杂度统计），接线 ≤5 行

复用不重造：
  - KANLayer（脑干专项自实现最小 B-spline 样条层，纯 numpy 零依赖）——每条特征
    一条样条曲线 = 可读贡献曲线

设计：
  - fit_labeled_samples(features, labels)：注入/构造标注样本训练（0=非幻觉 1=幻觉）
  - evaluate_claim(features)：特征 → 分数（KAN 样条加权和）→ sigmoid 校准幻觉概率
    → 判定 grounded/hallucination（阈值配置驱动）
  - explain()：每特征维贡献曲线（扫该维 0→1 其余取中值）＝可解释"什么特征把
    判定推向幻觉 / 非幻觉"
  - L8 降级：未训练/特征缺失/输入异常 → 规则基线判定 + trained 标记，不 crash
  - L13：get_activation_report 报告训练统计/判定统计/特征贡献曲线

L8：任何输入异常 → 规则基线不 crash；L13：激活报告。
补丁方法论：本文件为新补丁模块；真实接入（语言管线接线）留待语言质量达标（≤5 行）。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import numpy as np
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L2_0_tools.modeling.kan_layer import KANLayer

logger = logging.getLogger("HallucinationKanJudge")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive",
                                    "hallucination_kan.yaml")

# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("hallucination_kan", required=False) \
        or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("hallucination_kan 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

# 特征命名（维度顺序固定，真实管线按此对接）
_FEATURE_NAMES = ("kg_hit_rate", "memory_hit_rate", "self_consistency",
                  "syntactic_complexity")

# dict 输入的宽容键匹配（子串命中即取）
_FEATURE_KEY_MAP = {
    "kg_hit_rate": ("kg", "knowledge", "hit"),
    "memory_hit_rate": ("memory", "mem", "recall"),
    "self_consistency": ("self", "consist", "coherence", "contradict"),
    "syntactic_complexity": ("complex", "syntax", "sentence"),
}


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("hallucination_kan", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("幻觉判定配置加载失败（用缺省）: %s", e)
    return {}


def _sigmoid(x: float) -> float:
    x = float(max(-30.0, min(30.0, x)))
    return 1.0 / (1.0 + np.exp(-x))


class HallucinationKanJudge(BaseSingleton):
    """可解释幻觉判定函数（特征 → 幻觉概率，KAN 样条贡献曲线可读）

    框架先行：标注样本训练可解释判定函数，与语言生成质量解耦；
    真实幻觉率测试留待语言质量全量训练达标后接入（本模块零改动接线）。
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        if not self.enabled:
            self.failed_reason = "hallucination_kan.enabled=false（L8 降级）"
            logger.warning("幻觉判定未启用（配置关闭）")
            return
        try:
            self.audit_threshold = float(cfg.get("audit_threshold", 0.5))
            self.feature_dims = max(2, int(cfg.get("feature_dims", 4)))
            self._fallback_threshold = float(cfg.get("fallback_threshold", 0.6))
            self._kan: Optional[KANLayer] = None
            kan_cfg = cfg.get("kan", {}) or {}
            if bool(kan_cfg.get("enabled", True)):
                self._kan = KANLayer(in_dim=self.feature_dims,
                                     n_grid=int(kan_cfg.get("grid", 8)),
                                     seed=int(kan_cfg.get("seed", 42)))
        except Exception as e:  # noqa: BLE001 — L8
            self.failed_reason = f"配置解析失败: {e}"
            logger.warning("幻觉判定配置解析失败: %s", e)
            return
        self._trained = False
        self._fit_report: Optional[Dict[str, float]] = None
        self._stats: Dict[str, int] = {"evaluate": 0, "hallucination": 0,
                                       "grounded": 0, "fit": 0, "degraded": 0}
        self._last_eval: Optional[Dict[str, Any]] = None
        self.ok = True
        logger.info("可解释幻觉判定激活: threshold=%.2f kan=%s",
                    self.audit_threshold, "可用" if self._kan else "关闭")

    # ── 特征向量化（宽容提取，L8 部分缺失补中值并标记） ──────────────

    def _feature_vec(self, features: Any) -> Optional[np.ndarray]:
        """特征 → (N, feature_dims) float；异常 → None（L8）
        支持：dict（单条）| list[dict]（多条）| 数值 list/tuple/ndarray（(N,dims)）。
        部分缺失键 → 中性填充 0.5 并计 degraded（诚实标记）。
        """
        try:
            if isinstance(features, dict):
                feats: Any = [features]
            elif isinstance(features, (list, tuple)) and features and all(
                    isinstance(f, dict) for f in features):
                feats = list(features)
            elif isinstance(features, (list, tuple, np.ndarray)):
                arr = np.asarray(features, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if arr.shape[1] != self.feature_dims:
                    return None
                return np.clip(arr[:, : self.feature_dims], 0.0, 1.0)
            else:
                return None
            rows = []
            filled_all = False
            for feat in feats:
                vec = []
                for i, name in enumerate(_FEATURE_NAMES[: self.feature_dims]):
                    keys = _FEATURE_KEY_MAP[name]
                    v = next((feat[k] for k in feat if any(
                        kk in str(k).lower() for kk in keys)), None)
                    if v is None:
                        filled_all = True
                        v = 0.5  # 部分缺失 → 中性填充（诚实标记）
                    vec.append(float(v))
                rows.append(vec)
            if filled_all:
                self._stats["degraded"] += 1
                logger.debug("幻觉判定: 特征部分缺失中性填充")
            return np.clip(np.asarray(rows, dtype=np.float64), 0.0, 1.0)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("幻觉判定: 特征向量化失败(降级): %s", e)
            return None

    # ── 训练：构造/注入标注样本 ──────────────────────────────────────

    def fit_labeled_samples(self, features: Any, labels: Any,
                            lr: float = 0.1, iters: int = 300) -> Dict[str, Any]:
        """注入标注样本训练（0=非幻觉 1=幻觉）

        框架先行阶段由调用方构造正/负样本；真实接入后由语言质量管线
        对真实产物采样标注（同接口零改动）。
        """
        if not self.ok or self._kan is None:
            return {"ok": False, "reason": "kan_disabled" if self.ok
                    else self.failed_reason}
        try:
            x = self._feature_vec(features)
            y_raw = np.clip(np.asarray(labels, dtype=np.float64).reshape(-1), 0.0, 1.0)
            if x is None or len(x) != len(y_raw) or len(y_raw) == 0:
                self._stats["degraded"] += 1
                return {"ok": False, "reason": "sample_shape_invalid"}
            # 边界外 logit 目标（0→-3 ≈p0.047，1→+3 ≈p0.953）：让概率远离判定边界，
            # 避免 sigmoid(0)=0.5 中性点导致判定临界抖动
            y = -3.0 + 6.0 * y_raw
            rep = self._kan.fit(x, y, lr=lr, iters=iters)
            self._trained = True
            self._fit_report = {"loss_first": rep["loss_first"],
                                "loss_last": rep["loss_last"],
                                "n_samples": int(len(y))}
            self._stats["fit"] += 1
            return {"ok": True, **self._fit_report}
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("幻觉判定训练失败(降级): %s", e)
            return {"ok": False, "reason": str(e)[:80]}

    # ── 判定：特征 → 幻觉概率 → grounded/hallucination ──────────────

    def evaluate_claim(self, features: Any) -> Dict[str, Any]:
        """可解释判定：特征 → 分数（KAN 样条）→ sigmoid 幻觉概率 → 判定

        未训练：L8 规则基线（强方向特征加权），标记 trained=false 不随机判定。
        输入异常/KAN 关闭：not_evaluable，不 crash。
        """
        if not self.ok:
            return {"verdict": "not_evaluable", "reason": self.failed_reason}
        self._stats["evaluate"] += 1
        base = {"verdict": "not_evaluable"}
        x = self._feature_vec(features)
        if x is None:
            self._stats["degraded"] += 1
            return {**base, "reason": "feature_invalid"}
        try:
            if self._kan is not None and self._trained:
                score = float(self._kan.predict(x)[0])
                p = _sigmoid(score)
            else:
                # L8 规则基线（未训练不随机判定）：知识/记忆/自洽强方向加权
                f = x[0]
                p = 1.0 - (0.5 * f[0] + 0.3 * f[1] + 0.2 * f[2])
                p = float(max(0.0, min(1.0, p)))
                score = None
            verdict = "hallucination" if p >= self.audit_threshold else "grounded"
            self._stats[verdict] += 1
            result = {
                "verdict": verdict,
                "probability": round(p, 4),
                "score": None if score is None else round(score, 4),
                "threshold": self.audit_threshold,
                "trained": bool(self._trained),
                "features": {_FEATURE_NAMES[i]: round(float(x[0][i]), 4)
                             for i in range(min(self.feature_dims,
                                                len(_FEATURE_NAMES)))},
            }
            self._last_eval = result
            return result
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.debug("幻觉判定降级: %s", e)
            return {**base, "reason": str(e)[:80]}

    # ── 可解释：每特征维贡献曲线 ─────────────────────────────────────

    def explain(self) -> Dict[str, Any]:
        """每特征贡献曲线：扫该维 0→1（其余中值）→ sigmoid 幻觉概率
        方向：曲线上升=该特征把判定推向幻觉；下降=推向非幻觉。
        """
        if not self.ok or self._kan is None or not self._trained:
            return {"trained": False, "note": "未训练无可解释曲线（L8 规则基线）"}
        xi = np.full((1, self.feature_dims), 0.5)
        curves = {}
        for i in range(self.feature_dims):
            xs, ps = [], []
            for v in np.linspace(0.0, 1.0, 9):
                xi[0, i] = v
                xs.append(float(v))
                ps.append(_sigmoid(float(self._kan.predict(xi)[0])))
            name = _FEATURE_NAMES[i] if i < len(_FEATURE_NAMES) else f"f{i}"
            curves[name] = {"x": xs, "p": ps,
                            "direction": "up(推向幻觉)" if ps[-1] > ps[0]
                            else "down(推向非幻觉)"}
        return {"trained": True, "feature_curves": curves}

    # ── L13 激活报告 ──────────────────────────────────────────────────

    def get_activation_report(self) -> Dict[str, Any]:
        rep = {
            "module": "HallucinationKanJudge (Phase 10-补丁24-落点2)",
            "ok": self.ok,
            "enabled": self.enabled,
            "audit_threshold": getattr(self, "audit_threshold", 0.5),
            "trained": getattr(self, "_trained", False),
            "fit_report": getattr(self, "_fit_report", None),
            "kan": "可用" if getattr(self, "_kan", None) is not None else "关闭",
            "call_stats": dict(getattr(self, "_stats", {})),
            "last_eval": getattr(self, "_last_eval", None),
            "failed_reason": self.failed_reason,
        }
        if self.ok and self._trained:
            rep["feature_curves"] = self.explain().get("feature_curves")
        return rep


__all__ = ["HallucinationKanJudge"]
