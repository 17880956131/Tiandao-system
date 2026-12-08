# -*- coding: utf-8 -*-
"""[ss_fix2 阻塞1] verified 标签桥接接入统一训练批次装配/消费路径 Mixin。

规则A/P145：不另起独立训练器/优化器/训练循环；本 Mixin 只是把既有
``verified_reader`` 桥接（抽检闸门 + holdout 切分）接到统一 ``unified_train_step``
的真实缓冲写入与批次定稿环节，训练仍走既有 train_joint_step。

职责：
  1. 每个训练步把 verified 目录经两道闸门切分出的 **train 子集** 写入共享数据缓冲；
     **holdout 子集不进训练缓冲**（固定留存，禁止污染训练批）。
  2. 把 train 子集标签元信息挂到当前真实 batch 的 ``verified_labels`` 键，供下游监督消费；
     空目录 → 空列表，不报错、不注入伪标签、不改动既有批次契约键。
  3. 开关/目录/闸门口径全部走 ``verified_label_bridge.yaml`` 配置路由；代码不硬编码目录。

区分口径：
  - 已接通：桥接读取 → 闸门切分 → 写缓冲 → 挂 batch 这条链路在真实 train_step 被调用。
  - 已验证有效：下游监督组件是否真正消费 ``verified_labels`` 并产生梯度，本轮未覆盖。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

_logger = logging.getLogger(__name__)


class VerifiedLabelBridgeP72Mixin:
    """verified 标签桥接 → 统一训练缓冲/批次（引擎 Mixin 扩展点）。"""

    # 桥接结果按进程懒缓存一次（verified 目录在单次 boot 内视为静态；
    # 刷新周期留待后续按步配置化，本轮不做跨步重读以避免每步扫盘）。
    _p72_bridge: Dict[str, Any] | None = None

    def _p72_bridge_cfg(self) -> Dict[str, Any]:
        """读 verified_label_bridge 段；缺失/异常返回空 dict（L8 降级）。"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config

            cfg = load_yaml_config("verified_label_bridge", required=False) or {}
            return cfg.get("verified_label_bridge", {}) or {}
        except Exception as e:  # noqa: BLE001
            _logger.debug("[P72] 桥接配置读取失败: %s", e)
            return {}

    def _p72_load_bridge(self) -> Dict[str, Any]:
        """懒缓存加载桥接结果（抽检标记 + holdout 切分 + 计数）。"""
        if self._p72_bridge is not None:
            return self._p72_bridge
        from common.L5_0_core.annotation.verified_reader import (
            load_verified_training_samples,
        )

        result = load_verified_training_samples() or {}
        self._p72_bridge = result
        self._p72_push_count = 0
        return result

    def _p72_verified_labels_to_buffer(self, data_buffer: Any) -> None:
        """把 train 子集写入共享缓冲；holdout 不写入。空目录静默空转。"""
        cfg = self._p72_bridge_cfg()
        if not bool(cfg.get("enabled", True)):
            return
        if data_buffer is None:
            return
        try:
            result = self._p72_load_bridge()
            train: List[Dict[str, Any]] = result.get("train", []) or []
            if not train:
                return
            from common.L5_0_core.annotation.verified_reader import push_to_buffer

            written = push_to_buffer(data_buffer, train)
            self._p72_push_count = written
            result["_buffer_written"] = written
        except Exception as e:  # noqa: BLE001
            _logger.debug("[P72] verified 标签写缓冲失败(降级): %s", str(e)[:100])

    def _p72_attach_verified_labels(self, batch: Dict[str, Any]) -> None:
        """把 train 子集标签挂到当前 batch；空目录 → 空列表，不污染既有键。"""
        cfg = self._p72_bridge_cfg()
        if not bool(cfg.get("enabled", True)):
            return
        try:
            result = self._p72_load_bridge()
            train: List[Dict[str, Any]] = result.get("train", []) or []
            # 仅挂标签元信息（dict 列表）；holdout 隔离在本键之外，不进训练批。
            batch["verified_labels"] = [dict(s) for s in train]
            batch["_verified_stats"] = result.get("stats", {})
            batch["_verified_holdout_ids"] = (
                result.get("holdout_report", {}) or {}
            ).get("holdout_ids", [])
        except Exception as e:  # noqa: BLE001
            _logger.debug("[P72] verified 标签挂批失败(降级): %s", str(e)[:100])

    def _p72_holdout_judge(self, batch: Dict[str, Any],
                           candidate_metric: Any = None,
                           baseline_metric: Any = None) -> Dict[str, Any]:
        """[ss_fix3] HoldoutGate.judge 真实调用点（训练消费路径）。

        一轮回训后在 holdout 留存集上得到候选指标，传入本方法对比基线并判定
        采纳/拒绝；候选指标缺失（评估模型尚未接入）时记 skipped，不伪造指标、
        不默认通过。判定报告挂到 ``batch["_verified_holdout_report"]``。

        口径：已接通（train_step 调用本判定点）；候选指标来自真实 holdout 评估
        前，不宣称「已验证有效」。
        """
        cfg = self._p72_bridge_cfg()
        hg_cfg = cfg.get("holdout_gate", {}) or {}
        report: Dict[str, Any] = {
            "enabled": bool(hg_cfg.get("enabled", True)),
            "passed": None,
            "reason": "skipped: 无 holdout 候选指标（评估模型未接）",
            "metric": hg_cfg.get("metric", "accuracy"),
            "baseline": None,
            "candidate": None,
            "delta": None,
        }
        if not bool(cfg.get("enabled", True)) or not report["enabled"]:
            batch["_verified_holdout_report"] = report
            return report
        try:
            from common.L5_0_core.annotation.verified_reader import HoldoutGate

            if candidate_metric is None:
                batch["_verified_holdout_report"] = report
                return report
            gate = HoldoutGate(
                ratio=hg_cfg.get("holdout_ratio", 0.20),
                seed=hg_cfg.get("seed", 42),
                metric=hg_cfg.get("metric", "accuracy"),
                min_improvement=hg_cfg.get("min_improvement", 0.0),
                reject_on_regression=hg_cfg.get("reject_on_regression", True),
                enabled=True,
            )
            baseline = (float(baseline_metric)
                        if baseline_metric is not None else 0.0)
            report = gate.judge(baseline, float(candidate_metric))
        except Exception as e:  # noqa: BLE001
            report["reason"] = f"judge 调用失败(降级): {str(e)[:100]}"
        batch["_verified_holdout_report"] = report
        return report
