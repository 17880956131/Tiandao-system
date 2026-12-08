# -*- coding: utf-8 -*-
"""
持续自主决策循环（魄侧）— Phase 10-闭环 补丁模块

魂魄体分工（SYSTEM_TREE_ARCHITECTURE.md v3.0）：
  魂（whole_brain/common 模型逻辑）= 想什么：自发目标 / 评估-奖励 / 经验学习
  魄（systems/tiandao）= 怎么跑：持续循环调度、执行通道、节流、安全、让位
  体（硬件层）= 事实：摄像头/屏幕/探针文件（魂不碰体，魄采集后喂魂）

本模块（魄侧，与 tiandao_system.py 同层本地系统入口）职责：
  - 自主模式下后台线程按 interval_s 持续循环
  - 每 tick：调魂决策接口（spontaneous_goal + decide）→ 魄执行（复用
    ActionLoopback 通道）→ 体回读 → 喂魂评估（evaluate_loopback + update_policy）
  - 安全：用户最近交互 → 让位；auto_mode 关闭 → 停；interval 节流；白名单不变
  - L8：魂接口不可用 → 循环停用不 crash

边界原则：
  1. 魄不产生意图：目标全部来自魂（spontaneous_goal/decide 的 goal）
  2. 魄不碰权：学习/评估归魂（update_policy/evaluate_loopback 在魂侧）
  3. 体由魄管：回读数据（探针字节/帧）经魂接口传入，魂不直接操作硬件
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton
from common.L1_0_definitions.constants import PROJECT_ROOT
logger = logging.getLogger("AutonomousLoop")

# [P327] 意识态决策配置默认路径（已迁入 cognitive/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "consciousness_decision.yaml",
)
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("consciousness_decision", required=False) or _DEFAULT_CONFIG_PATH
except Exception:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_loop_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("autonomous_loop", {}) or {})
    except Exception as e:
        logger.warning("持续自主循环配置加载失败（用缺省）: %s", e)
    return {}


class AutonomousLoop(BaseSingleton):
    """持续自主决策循环（魄侧调度器，单例）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_loop_config()
        self._cfg: Dict[str, Any] = cfg  # [P453] 保存配置引用，供受控执行审计门控读取
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))
        self.interval_s = float(cfg.get("interval_s", 30))
        self.defer_after_interaction_s = float(
            cfg.get("defer_after_interaction_s", 30))

        # [补丁-DSH②] 循环事件溯源配置（默认关零回归）
        ll = (cfg.get("loop_log", {}) or {})
        self.loop_log_enabled = bool(ll.get("enabled", False))
        _loop_log_default = str(PROJECT_ROOT / "data/states/autonomous_loop_log.jsonl")
        _loop_log_raw = str(ll.get("path", _loop_log_default))
        self._loop_log_path = _loop_log_raw if os.path.isabs(_loop_log_raw) else str(PROJECT_ROOT / _loop_log_raw)
        self._loop_log_max = max(1, int(ll.get("max_entries", 200)))
        # [补丁-DSH③] Agent Loop 策略可组合配置（默认 true=现行为）
        pol = (cfg.get("policy", {}) or {})
        self.policy = {
            "defer_on_interaction": bool(pol.get("defer_on_interaction", True)),
            "reflect_on_failure": bool(pol.get("reflect_on_failure", True)),
            "snapshot_on_decide": bool(pol.get("snapshot_on_decide", True)),
        }

        # [P500] 目标前沿 + 自主重规划（引擎层，配置驱动默认关；决策上下文辅助，不改三态）
        self._goal_frontier: Any = None
        self._frontier_hint: Optional[Dict[str, Any]] = None
        try:
            from common.L4_0_engines.infra.goal_frontier import GoalFrontier
            self._goal_frontier = GoalFrontier(cfg.get("goal_frontier", {}) or {})
            if self._goal_frontier.enabled:
                logger.info("[目标前沿] 已装配: stall=%s threshold=%s",
                            self._goal_frontier.stall_ticks,
                            self._goal_frontier.progress_threshold)
        except Exception as e:
            self._goal_frontier = None
            logger.debug("[目标前沿] 装配降级: %s", e)

        # 运行态属性先初始化（enabled=false 时报告也应可读，修复既有 AttributeError）
        self._gateway: Any = None
        self._gated_executor: Any = None  # [P453] 魄侧受控执行审计门控（懒加载，默认关）
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._reflection: Any = None  # [Phase 10-补丁 P0-3] 反思循环（懒加载）
        self._quota_gate: Any = None  # [P73] 动作级配额门控（懒加载，L8 降级）
        self._upload_pipeline: Any = None  # [Phase 10 L5] 意识上传管线（懒加载）
        self._last_interaction_at = 0.0
        self._auto_mode = True  # 自主模式开关（魄侧镜像，系统层可切换）
        self._tick_count = 0
        self._loop_log: List[Dict[str, Any]] = []
        # [源码精读-优化③] 事件溯源韧性：seq 事件契约 + 撕裂尾截断统计
        self._loop_seq = 0
        self._tail_truncated = 0
        self._call_stats: Dict[str, int] = {"tick": 0, "decided": 0,
                                            "idle": 0, "deferred": 0,
                                            "mode_off": 0, "off": 0,
                                            "quota_blocked": 0,
                                            "gated_blocked": 0}
        # [补丁-DSH②] 启动加载历史事件（重启恢复；L8 失败忽略不阻塞）
        self._load_loop_history()

        if not self.enabled:
            self.failed_reason = "autonomous_loop.enabled=false（默认关闭，安全）"
            logger.warning("持续自主循环未启用（默认关闭）")
            return

        # 魂接口懒加载（L8：魂不可用 → 循环停用）
        try:
            from common.L4_0_engines.cognitive.consciousness_decision import (
                ConsciousnessDecisionGateway,
            )
            self._gateway = ConsciousnessDecisionGateway.get_instance()
        except Exception as e:
            self.failed_reason = f"魂决策接口不可用: {e}"
            logger.warning("持续自主循环: %s", self.failed_reason)
            return
        if self._gateway is None or not getattr(self._gateway, "ok", False):
            self.failed_reason = "魂决策网关不可用（L8 停用）"
            logger.warning("持续自主循环: %s", self.failed_reason)
            return

        self.ok = True
        logger.info("持续自主循环激活（魄侧）: interval=%.0fs 让位=%.0fs",
                    self.interval_s, self.defer_after_interaction_s)

    # ── 运行控制（魄侧服务接口） ──

    def start(self) -> Dict[str, Any]:
        if not self.ok:
            return {"ok": False, "reason": self.failed_reason or "循环不可用"}
        if self._thread is not None and self._thread.is_alive():
            return {"ok": True, "already_running": True}
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="autonomous_loop")
        self._thread.start()
        logger.info("持续自主循环已启动（tick 间隔 %.0fs）", self.interval_s)
        return {"ok": True}

    def stop(self) -> Dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("持续自主循环已停止")
        return {"ok": True}

    def set_auto_mode(self, enabled: bool) -> None:
        """自主模式开关（魄侧镜像）：关闭 → 循环让位不决策"""
        self._auto_mode = bool(enabled)

    def mark_interaction(self) -> None:
        """用户交互标记：之后 defer_after_interaction_s 内不主动决策"""
        self._last_interaction_at = time.time()

    # ── 内部循环 ──

    def _run(self) -> None:
        while not self._stop_evt.wait(self._loop_interval_s()):
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 — L8：单 tick 失败跳过
                logger.warning("自主循环 tick 失败(跳过): %s", e)

    def _loop_interval_s(self) -> float:
        """[P515] 活动层降频门控：任务存在时自主循环间隔放大（可降频，不杀）。

        无任务/调度器未装配 → 恒 self.interval_s（零回归）；L8：import 失败降级原间隔。
        """
        try:
            from common.L4_0_engines.infra.activity_task_scheduler import (
                get_activity_task_scheduler,
            )
            return self.interval_s * get_activity_task_scheduler().interval_scale("autonomous")
        except Exception:  # noqa: BLE001 — L8 降级：调度器不可用不阻断自主循环
            return self.interval_s

    def _tick(self) -> Dict[str, Any]:
        self._call_stats["tick"] += 1
        # 1. 用户让位（魄侧安全：用户最近交互 → 不主动；[补丁-DSH③] 策略可关）
        if (self.policy["defer_on_interaction"]
                and time.time() - self._last_interaction_at
                < self.defer_after_interaction_s):
            self._call_stats["deferred"] += 1
            return {"mode": "deferred_user"}
        # 2. 自主模式联动（关闭 → 让位）
        if not self._auto_mode:
            self._call_stats["mode_off"] += 1
            return {"mode": "mode_off"}
        # 3. 调魂：自发目标 + 决策（魄不产生意图，只调魂接口）
        goal = self._gateway.spontaneous_goal()
        # [P500] 目标前沿观察 + 重规划建议（引擎层辅助，不改变三态决策；未装配 → None）
        self._frontier_hint = None
        if self._goal_frontier is not None:
            self._goal_frontier.observe(goal)
            self._frontier_hint = self._goal_frontier.replan_decision()
        if goal == "passive":
            self._call_stats["idle"] += 1
            return {"mode": "idle", "goal": goal}
        # [P73] 动作级配额门控（decide 前评估；L8 不可用 → qg=None 零回归）
        qg = self._get_quota_gate()
        if qg is not None:
            g0 = qg.gate(goal)
            if g0.get("decision") != "proceed":
                qg.ledger_append(goal, "decide", g0["decision"], 0.0, g0.get("reason", ""))
                self._call_stats["quota_blocked"] += 1
                return {"mode": g0["decision"], "goal": goal, "reason": g0.get("reason", "")}
        r = self._gateway.decide({}, goal=goal)
        if r.get("mode") == "decided":
            # [P453] 魄侧受控执行审计门控（配置 anomaly_response.executor，默认关；
            # L8 降级零回归）：魄侧安全边界（能量域只读拒绝 + 审计留痕），
            # 不越权干预魂自主动作选择。
            # [P515-A6] 审计前置：拒绝 → 不注册任务（不占任务窗口，仍按活动处理）；
            # 通过 → 才注册模型任务执行闭环（审计拒绝不产生"任务存在"期间降频）。
            ge = self._get_gated_executor()
            if ge is not None:
                g = ge.audit(r.get("action"))
                if not g.get("ok"):
                    self._call_stats["gated_blocked"] += 1
                    return {"mode": "gated_blocked", "goal": goal,
                            "action": r.get("action"),
                            "reason": g.get("error", "魄侧安全边界拒绝")}
            # [P515] 模型自生成任务闭环：goal 决策执行 = 一次模型任务（source=model）。
            # 发起时自带超时（task_defaults.max_duration_s），执行完自动闭环释放；
            # goal 为 passive/被配额门控/审计拒绝 → 不注册 → 保持活动（可降频）。
            from common.L4_0_engines.infra.activity_task_scheduler import task_scope
            with task_scope(source="model", name=f"goal:{goal}"):
                # 4. 喂魂评估 + 学习（魄采魂判/魄存魂学：回读结果已含在 r.result）
                reward = self._gateway.evaluate_loopback(goal, r.get("result", {}))
                self._gateway.update_policy(goal, reward)
                # [Phase 10-补丁 P0-3] 失败反思（失败→经验回写→动作抑制，成功不记）
                refl = self._get_reflection()
                if refl is not None and self.policy["reflect_on_failure"]:
                    refl.reflect(goal, r.get("action"), r.get("result", {}))
                # [P73] 动作记账（配额 spend + 证据；L8 降级）
                if qg is not None:
                    qg.spend(goal, r.get("action", "?"), ok=reward > 0, reward=reward)
                self._call_stats["decided"] += 1
                entry = {"time": time.strftime("%H:%M:%S"), "goal": goal,
                         "action": r.get("action"), "reward": round(reward, 3)}
                self._append_loop_log(entry)
                # [Phase 10 L5] 意识上传自动快照（每 600s 节流；[补丁-DSH③] 策略可关）
                if self.policy["snapshot_on_decide"]:
                    self._auto_snapshot_if_needed()
            return {"mode": "decided", "goal": goal,
                    "action": r.get("action"), "reward": round(reward, 3)}
        self._call_stats["idle"] += 1
        return r

    # [Phase 10-补丁 P0-3] 反思循环懒加载（L8：不可用 → 不反思不 crash）
    def _get_reflection(self) -> Any:
        if self._reflection is None:
            try:
                from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
                self._reflection = ReflectionLoop.get_instance()
            except Exception as e:
                logger.warning("自主循环: 反思循环不可用(降级): %s", e)
                self._reflection = False
        return self._reflection if self._reflection is not False else None

    # [P73] 配额门控懒加载（L8：不可用 → None，_tick 零回归）
    def _get_quota_gate(self) -> Any:
        if self._quota_gate is None:
            try:
                from systems.whole_brain_system.L5_1_system.loop_quota_gate import (
                    LoopQuotaGate,
                )
                qg = LoopQuotaGate.get_instance()
                self._quota_gate = qg if (qg is not None and qg.ok) else False
                if qg is not None and not qg.ok:
                    logger.info("自主循环: 配额门控未启用(默认关): %s",
                                qg.failed_reason)
            except Exception as e:
                logger.warning("自主循环: 配额门控不可用(降级): %s", e)
                self._quota_gate = False
        return self._quota_gate if self._quota_gate is not False else None

    # [P453] 魄侧受控执行审计门控懒加载（默认关；L8 降级零回归）
    # 配置 anomaly_response.executor.enabled=true 时启用；门控只做审计/白名单/
    # 能量域拒绝校验（魄侧），不重复执行魂已落地的动作。
    def _get_gated_executor(self) -> Any:
        if self._gated_executor is None:
            try:
                ecfg = ((self._cfg.get("anomaly_response", {})
                         or {}).get("executor") or {})
                if not ecfg.get("enabled", False):
                    self._gated_executor = False
                    return None
                from common.L5_2_services.claw_tool.executor_gate_patch import (
                    GatedActionExecutor,
                )
                self._gated_executor = GatedActionExecutor()
            except Exception as e:  # noqa: BLE001 — L8 不可用降级
                logger.warning("自主循环: 受控执行门控不可用(降级): %s", e)
                self._gated_executor = False
        return (self._gated_executor
                if self._gated_executor is not False else None)

    # [补丁-DSH②] 循环事件溯源：事件追加（内存滑动窗口 + 可选 jsonl 持久化）
    # [源码精读-优化③] 事件自动附加 seq（单调连续）+ version=1 契约（可审计、可重放）
    def _append_loop_log(self, entry: Dict[str, Any]) -> None:
        self._loop_seq += 1
        entry = dict(entry, seq=self._loop_seq, version=1)
        self._loop_log.append(entry)
        if len(self._loop_log) > self._loop_log_max:
            self._loop_log = self._loop_log[-self._loop_log_max:]
        if not self.loop_log_enabled:
            return
        try:
            import json
            os.makedirs(os.path.dirname(self._loop_log_path), exist_ok=True)
            with open(self._loop_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001 — L8 写失败降级（不影响循环）
            logger.debug("循环事件溯源落盘失败(降级内存): %s", e)

    # [补丁-DSH②] 循环事件溯源：启动加载历史（重启恢复；L8 失败忽略）
    # [源码精读-优化③] 韧性增强（对齐 DSH repair.ts 截撕裂尾）：
    #   末尾撕裂行（进程崩溃写一半）→ 截断重写，不留脏数据；
    #   中间损坏行 → 跳过（L8）；seq 从已加载最大续号
    def _load_loop_history(self) -> None:
        if not self.loop_log_enabled:
            return
        try:
            import json
            if not os.path.exists(self._loop_log_path):
                return
            with open(self._loop_log_path, "r", encoding="utf-8") as f:
                raw_lines = f.readlines()
            kept: List[Dict[str, Any]] = []
            restored = 0
            tail_truncated = 0
            max_seq = 0
            for idx, line in enumerate(raw_lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    kept.append(obj)
                    restored += 1
                    seq = obj.get("seq")
                    if isinstance(seq, int):
                        max_seq = max(max_seq, seq)
                except Exception:  # noqa: BLE001 — 单行损坏
                    if idx == len(raw_lines) - 1:
                        tail_truncated += 1  # 末尾撕裂行 → 截断
                    else:
                        logger.warning("循环事件溯源: 跳过中间损坏行 %d", idx)
            if tail_truncated:
                try:
                    with open(self._loop_log_path, "w", encoding="utf-8") as f:
                        for obj in kept:
                            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                except Exception as e:  # noqa: BLE001 — L8
                    logger.debug("循环事件溯源撕裂尾重写失败(忽略): %s", e)
            self._loop_log = kept[-self._loop_log_max:]
            self._loop_seq = max_seq
            self._tail_truncated = tail_truncated
            if restored:
                logger.info("循环事件溯源: 恢复历史 %d 条 (重启续跑, 撕裂尾 %d, last_seq %d)",
                            restored, tail_truncated, max_seq)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("循环事件溯源加载失败(忽略): %s", e)

    def get_loop_log(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """事件溯源查询（服务端回溯入口）"""
        if limit is None:
            return list(self._loop_log)
        return list(self._loop_log[-limit:])

    # ── L13 激活报告 ──

    # [Phase 10 L5] 意识上传自动快照（L8 降级不 crash）
    def _auto_snapshot_if_needed(self) -> None:
        if getattr(self, "_upload_pipeline", None) is False:
            return  # 已确认不可用，不重试
        try:
            if self._upload_pipeline is None:
                from common.L4_0_engines.cognitive.consciousness_upload import (
                    ConsciousnessUploadPipeline,
                )
                self._upload_pipeline = ConsciousnessUploadPipeline.get_instance()
            self._upload_pipeline.auto_snapshot(interval_s=600)
        except Exception as e:
            logger.debug("L5 自动快照降级: %s", e)
            self._upload_pipeline = False  # 标记不可用，避免重试

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "AutonomousLoop (Phase 10-闭环, 魄侧)",
            "ok": self.ok,
            "enabled": self.enabled,
            "interval_s": self.interval_s,
            "defer_after_interaction_s": self.defer_after_interaction_s,
            "auto_mode": self._auto_mode,
            "running": bool(self._thread is not None and self._thread.is_alive()),
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
            "loop_log": list(self._loop_log[-20:]),
            # [补丁-DSH②/③] 事件溯源 + 策略配置状态
            "loop_log_persist": {
                "enabled": self.loop_log_enabled,
                "path": self._loop_log_path,
                "max_entries": self._loop_log_max,
                "current_entries": len(self._loop_log),
                # [源码精读-优化③] seq 契约 + 撕裂尾截断统计（L13 可观测）
                "last_seq": self._loop_seq,
                "tail_truncated": self._tail_truncated,
            },
            "policy": dict(self.policy),
        }


__all__ = ["AutonomousLoop"]

