# -*- coding: utf-8 -*-
"""
WeightSafetyMixin — 权重安全隔离 + 自动回滚
============================================

[P356] C1/C2 权重安全闭环
复用已有 CognitiveWeightStack 世代分片机制，增加：
  1. 定期自动快照（每 N 步保存 state_dict 到缓冲区）
  2. Loss 退化监控（连续 N 次 loss 超过基线阈值 → 自动回滚）
  3. Promote 决策（loss 持续下降 → 确认快照为新基线）

不新建独立快照系统，纯 Mixin 扩展 WholeBrainTrainingEngine。

创建时间：2026-09-20
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

import torch

_logger = logging.getLogger("WeightSafety")


class WeightSafetyMixin:
    """权重安全 Mixin：自动快照 + 退化检测 + 回滚

    用法：WholeBrainTrainingEngine 继承本 Mixin。
    依赖主类持有：_global_step, _load_yaml_config()

    配置项（unified_training.yaml: weight_safety）：
      enabled: true
      snapshot_interval: 50      # 每 N 步快照一次
      degradation_threshold: 1.5  # loss 超过基线多少倍算退化
      max_consecutive_bad: 3     # 连续多少次退化触发回滚
      keep_snapshots: 3          # 保留多少个快照
      baseline_ema_alpha: 0.1    # [P793] 基线 EMA 跟踪系数（基线=近期 loss 指数滑动平均，
                                 #   而非钉死首个样本——防组件间 loss 量级差异误判）
      warmup_ticks: 10           # [P793] 基线建立/回滚后的宽容 tick 数（只积累 EMA 不判退化，
                                 #   让基线收敛到 loss 自然量级后再开始判据）
    """
    # ── 初始化 ──────────────────────────────────────────

    def _init_weight_safety(self):
        """初始化权重安全机制（在 build_optimizer 后调用）"""
        cfg = (self._load_yaml_config() or {}).get("weight_safety", {})
        self._ws_enabled: bool = bool(cfg.get("enabled", True))
        self._ws_snapshot_interval: int = int(cfg.get("snapshot_interval", 50))
        self._ws_degradation_threshold: float = float(cfg.get("degradation_threshold", 1.5))
        self._ws_max_bad: int = int(cfg.get("max_consecutive_bad", 3))
        self._ws_keep: int = int(cfg.get("keep_snapshots", 3))
        # [P793] EMA 基线 + warmup（配置化 P363）：
        # 根因（WeightSafety_57972.log 铁证）：基线被首个 tick 的小 loss 组件钉死在 0.0279，
        # 后续 76 组件 loss 量级差异巨大（0.05~65.9）全部 > 0.0279×1.5 误判"退化"，
        # 23:29~00:48 连续 7 次回滚 76 组件到 step=0，step 连续性被反复打断。
        # 修复：基线改为近期 loss 的 EMA（跟踪自然量级），warmup 内只积累不判退化；
        # 真 blow-up（loss 持续 > EMA×1.5，连续 max_bad 次）仍回滚——判据未削弱，
        # 只是把"首个样本"换成"近期滑动平均"，消除组件间量纲误判。
        self._ws_baseline_ema_alpha: float = float(cfg.get("baseline_ema_alpha", 0.1))
        self._ws_warmup_ticks: int = int(cfg.get("warmup_ticks", 10))
        self._ws_warmup_remaining: int = 0

        self._ws_snapshots: List[Dict[str, Any]] = []  # 内存快照环形缓冲
        self._ws_baseline_loss: Optional[float] = None
        self._ws_bad_count: int = 0
        self._ws_rollback_count: int = 0

        if self._ws_enabled:
            _logger.info(
                "[P356] 权重安全已启用: interval=%d, threshold=%.2f, max_bad=%d, ema_alpha=%.2f, warmup=%d",
                self._ws_snapshot_interval, self._ws_degradation_threshold, self._ws_max_bad,
                self._ws_baseline_ema_alpha, self._ws_warmup_ticks,
            )

    # ── 快照 ──────────────────────────────────────────

    def _ws_collect_state_dict(self) -> Optional[Dict[str, Any]]:
        """收集所有可训练组件的 state_dict（浅拷贝到 CPU）"""
        try:
            state = {}
            components = getattr(self, '_trainable_components', {})
            for name, comp in components.items():
                if hasattr(comp, 'state_dict'):
                    try:
                        sd = comp.state_dict()
                        state[name] = {k: v.detach().cpu().clone() for k, v in sd.items()}
                    except Exception as e:
                        # P543-包4b: 原裸吞 pass —— 快照缺失该组件，回滚时该组件权重不恢复。
                        _logger.warning(
                            "[P543] 快照收集组件 state_dict 失败，回滚将不含该组件权重: name=%s err=%s",
                            name, str(e)[:120],
                        )
            return state if state else None
        except Exception as e:
            _logger.debug("[P356] 快照收集失败: %s", e)
            return None

    def _ws_restore_state_dict(self, state: Dict[str, Any]) -> bool:
        """从快照恢复权重"""
        try:
            components = getattr(self, '_trainable_components', {})
            restored = 0
            for name, comp_sd in state.items():
                comp = components.get(name)
                if comp is not None and hasattr(comp, 'load_state_dict'):
                    try:
                        # 移到设备后加载
                        device = next(comp.parameters(), None)
                        if device is not None:
                            device = device.device
                        moved = {k: v.to(device) for k, v in comp_sd.items()}
                        comp.load_state_dict(moved, strict=False)
                        restored += 1
                    except Exception as e:
                        _logger.warning("[P356] 恢复组件 %s 失败: %s", name, e)
            if restored > 0:
                _logger.info("[P356] 权重回滚完成: 恢复 %d 个组件", restored)
            return restored > 0
        except Exception as e:
            _logger.error("[P356] 回滚失败: %s", e)
            return False

    # ── 主接口：训练步后调用 ──────────────────────────

    def weight_safety_tick(self, current_loss: float) -> Dict[str, Any]:
        """每个训练步后调用：检查是否需要快照或回滚

        Args:
            current_loss: 本步 loss 值

        Returns:
            {"action": "none"|"snapshot"|"rollback"|"promote", ...}
        """
        if not self._ws_enabled:
            return {"action": "none"}

        step = getattr(self, '_global_step', 0)

        # [P790] 基线有效性闸门：拒绝把非正/非有限 loss 当基线，也不据此判退化。
        # 根因（P789 生产日志铁证）：首个 tick 拿到 total_loss=0.0000（零梯度组件/
        # backward 前总 loss 求和为 0），被 L123 设为基线 → 此后任何正 loss >
        # 基线0.0×1.5=0 即判"退化"（日志 16:19:02 "0.0278>基线0.0000×1.50 (1/3)"）
        # → 连续 max_bad(3) 次 → 回滚到 step=0 快照 → 基线又=快照 loss=0.0 →
        # 死循环回滚（生产 16:29/16:57/17:26 三次，恢复 75 组件到 step=0，
        # step 推进被反复重置阻断）。修复：loss 非正/非有限时既不建基线也不判退化——
        # 乘性阈值 1.5× 对 0 基线在数学上无意义（任何正数都 >0）。判据 1.5× 本身合理，
        # 缺陷在基线选取接受了 0.0，故只修基线有效性，不动阈值。
        try:
            cur = float(current_loss)
        except Exception as e:
            _logger.warning("weight_safety_tick 执行失败: %s", e)
            return {"action": "none", "reason": "bad_loss"}
        if (not math.isfinite(cur)) or cur <= 0.0:
            return {"action": "none", "reason": "invalid_loss_skip", "loss": cur}

        # 1. 基线初始化（仅有效正 loss 才建基线）
        if self._ws_baseline_loss is None:
            self._ws_baseline_loss = cur
            # [P793] 建基线后进入 warmup：只积累 EMA 不判退化，让基线收敛到 loss 自然量级
            self._ws_warmup_remaining = self._ws_warmup_ticks
            self._ws_bad_count = 0
            self._ws_snapshot()
            return {"action": "snapshot", "reason": "baseline"}

        # 1.5 [P790] 存量无效基线自愈：若基线曾被 0.0/nan 污染（旧进程/热加载残留），
        # 用当前有效正 loss 重建基线并清零 bad 计数，不判退化、不回滚。
        base = self._ws_baseline_loss
        if (not isinstance(base, (int, float))) or (not math.isfinite(base)) or base <= 0.0:
            _logger.warning(
                "[P356] 基线无效(%.4g)被当前有效loss %.4g 重建，不判退化", base, cur)
            self._ws_baseline_loss = cur
            self._ws_bad_count = 0
            self._ws_warmup_remaining = self._ws_warmup_ticks  # [P793] 重建后重新 warmup
            self._ws_snapshot()
            return {"action": "snapshot", "reason": "rebaseline", "loss": cur}

        # 1.6 [P793] warmup 阶段：只 EMA 积累近期 loss，不判退化、不回滚。
        # 根因：基线首值=首个 tick 的 loss（小 loss 组件 0.0279），后续组件 loss 量级差异
        # 巨大（0.05~65.9）。warmup 内用 EMA 把基线拉到 loss 的自然量级（跨组件/跨步滑动平均），
        # 避免"首样本 vs 后续组件"的量级错位被误判为退化。
        if self._ws_warmup_remaining > 0:
            alpha = self._ws_baseline_ema_alpha
            self._ws_baseline_loss = (1.0 - alpha) * base + alpha * cur
            self._ws_warmup_remaining -= 1
            self._ws_bad_count = 0
            return {"action": "warmup", "baseline": self._ws_baseline_loss,
                    "remaining": self._ws_warmup_remaining}

        # 2. 定期快照
        if step > 0 and step % self._ws_snapshot_interval == 0:
            # loss 在合理范围内 → 保存快照（基线由 EMA 持续跟踪，此处不再 min 覆盖）
            if cur < base * self._ws_degradation_threshold:
                self._ws_snapshot()
                return {"action": "snapshot", "reason": "periodic", "step": step}

        # 3. 退化检测（相对 EMA 基线）
        if cur > base * self._ws_degradation_threshold:
            self._ws_bad_count += 1
            _logger.warning(
                "[P356] Loss 退化: %.4f > 基线 %.4f × %.2f (连续 %d/%d)",
                cur, base, self._ws_degradation_threshold,
                self._ws_bad_count, self._ws_max_bad,
            )
            if self._ws_bad_count >= self._ws_max_bad:
                # 触发回滚
                result = self._ws_rollback()
                self._ws_bad_count = 0
                # [P793] 回滚后重新 warmup：EMA 从恢复后的 loss 重新收敛，
                # 避免"回滚→基线钉死→立即再误判"的回滚死循环（生产 7 连回滚根因之一）。
                self._ws_warmup_remaining = self._ws_warmup_ticks
                return result
        else:
            # loss 正常：EMA 跟踪近期水平（基线自适应 loss 自然漂移），衰减 bad 计数
            alpha = self._ws_baseline_ema_alpha
            self._ws_baseline_loss = (1.0 - alpha) * base + alpha * cur
            if self._ws_bad_count > 0:
                self._ws_bad_count = max(0, self._ws_bad_count - 1)

        return {"action": "none"}

    # ── [P430 A9] 组件级行为哨兵（HAL 教训：异常早期捕获） ──

    def behavior_safety_tick(self, metrics: dict, grad_norm: float = None,
                             name: str = None) -> Dict[str, Any]:
        """组件级行为异常检测：分项 loss 漂移 / 梯度范数失控。

        与 weight_safety_tick（全局总 loss 退化→回滚）互补：
        weight_safety 管「权重安全」，本哨兵管「行为健康」——
          1) 分项 loss EWMA 漂移：metrics 中 loss 类数值项偏离自身 EWMA 基线
             （连续 max_consecutive_bad 次超 degradation_threshold 阈值 → 告警）
          2) 梯度范数失控：grad_norm 相对 EWMA 基线超 10× → 告警（梯度爆炸早期信号）

        [P1004] grad_norm 改按组件分桶（grad_baselines: dict[name]=EWMA），不再全组件共享
        单条基线——避免 A 组件梯度尺度天然 10× 于 B 组件被互判尖峰；name 缺省归入
        "_default" 桶（向后兼容调用方不传名）。异常日志同时落盘 pre-clip grad_norm 数值
        （3 位小数），事后可复盘"尖峰到底多大"，区分真梯度爆 vs 同一步重复 backward 撑大范数。
        当前动作=告警日志 + 返回 anomalies（供上层处置）；回滚仍由 weight_safety 负责。
        """
        if not getattr(self, "_ws_enabled", False):
            return {"action": "none"}
        if not hasattr(self, "_bs_state"):
            self._bs_state = {"loss_ewma": {}, "grad_baselines": {}, "bad": {}}
        elif "grad_baselines" not in self._bs_state:
            # 旧状态迁移：单条基线 → 字典（幂等）
            _old = self._bs_state.get("grad_baseline")
            self._bs_state["grad_baselines"] = {"_default": _old} if _old else {}
        st = self._bs_state
        anomalies = []
        _gnorm_val = None

        # 1) 分项 loss 哨兵（EWMA 基线）
        for k, v in (metrics or {}).items():
            if not isinstance(v, (int, float)) or "loss" not in k:
                continue
            prev = st["loss_ewma"].get(k)
            if prev is None:
                st["loss_ewma"][k] = float(v)
                continue
            ewma = 0.9 * prev + 0.1 * float(v)
            st["loss_ewma"][k] = ewma
            if ewma > 0 and float(v) > ewma * self._ws_degradation_threshold:
                st["bad"][k] = st["bad"].get(k, 0) + 1
                if st["bad"][k] >= self._ws_max_bad:
                    anomalies.append(k)
                    st["bad"][k] = 0
            else:
                st["bad"][k] = max(0, st["bad"].get(k, 0) - 1)

        # 2) 梯度范数哨兵（按组件分桶 EWMA 基线 × 10 视为失控；基线只在非尖峰步更新）
        if grad_norm is not None:
            _gnorm_val = float(grad_norm)
            _bucket = name or "_default"
            _base = st["grad_baselines"].get(_bucket)
            if _base is None:
                st["grad_baselines"][_bucket] = _gnorm_val
            elif _base > 0 and _gnorm_val > _base * 10.0:
                anomalies.append("grad_norm_spike")
            else:
                st["grad_baselines"][_bucket] = 0.9 * _base + 0.1 * _gnorm_val

        if anomalies:
            # [P1004] 落盘 pre-clip grad_norm 数值（3 位小数）+ 桶名，供事后复盘
            _gnorm_log = f" grad_norm={_gnorm_val:.3f}" if _gnorm_val is not None else ""
            _bucket_log = f" bucket={name or '_default'}" if "grad_norm_spike" in anomalies else ""
            _logger.warning("[P430 A9] 行为异常检测: %s (连续 %d 次阈值判定)%s%s",
                            anomalies, self._ws_max_bad, _gnorm_log, _bucket_log)
            return {"action": "warn", "anomalies": anomalies}
        return {"action": "none"}

    # ── 内部 ──────────────────────────────────────────

    def _ws_snapshot(self):
        """保存当前权重到快照环形缓冲"""
        state = self._ws_collect_state_dict()
        if state is None:
            return
        snapshot = {
            "step": getattr(self, '_global_step', 0),
            "loss": self._ws_baseline_loss,
            "state": state,
        }
        self._ws_snapshots.append(snapshot)
        while len(self._ws_snapshots) > self._ws_keep:
            self._ws_snapshots.pop(0)  # 丢弃最老的
        _logger.info(
            "[P356] 快照已保存 (step=%d, 共 %d 个)",
            snapshot["step"], len(self._ws_snapshots),
        )

    def _ws_rollback(self) -> Dict[str, Any]:
        """回滚到最近的好快照"""
        if not self._ws_snapshots:
            _logger.warning("[P356] 无可用快照，跳过回滚")
            return {"action": "none", "reason": "no_snapshot"}

        snapshot = self._ws_snapshots[-1]  # 最近的好快照
        ok = self._ws_restore_state_dict(snapshot["state"])
        if ok:
            self._ws_rollback_count += 1
            self._ws_baseline_loss = snapshot["loss"]
            _logger.warning(
                "[P356] 已回滚到 step=%d 的好快照 (回滚次数: %d)",
                snapshot["step"], self._ws_rollback_count,
            )
            return {
                "action": "rollback",
                "rolled_back_to_step": snapshot["step"],
                "rollback_count": self._ws_rollback_count,
            }
        return {"action": "none", "reason": "restore_failed"}

    # ── 公开查询 ──────────────────────────────────────
    def get_weight_safety_status(self) -> Dict[str, Any]:
        """获取权重安全状态（监控用）"""
        return {
            "enabled": self._ws_enabled,
            "baseline_loss": self._ws_baseline_loss,
            "bad_count": self._ws_bad_count,
            "rollback_count": self._ws_rollback_count,
            "snapshots": len(self._ws_snapshots),
            "threshold": self._ws_degradation_threshold,
        }
