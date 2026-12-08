# -*- coding: utf-8 -*-
"""
Gödel Agent — 决策引擎 + 完整 Agent 编排

决策函数 f: 基于当前状态 (π, I, r, g) 决定下一步动作。
GödelAgent: 组装自省/决策/修改 + 递归循环。
"""
from common.L3_0_base import BaseModule
import time
import traceback
from collections import deque
from typing import Dict, Any, List, Optional

import numpy as np

from common.L1_0_definitions.types.godel.agent_types import AgentSnapshot, ModificationRecord
from common.L4_0_engines.research.godel.agent.inspector import GödelSelfInspector
from common.L4_0_engines.research.godel.agent.updater import GödelSelfUpdater
from common.L4_0_engines.research.godel.boundary import CompletenessBoundary
import logging
_logger = logging.getLogger(__name__)


class GödelDecisionEngine(BaseModule):
    """
    决策函数 f: 基于当前状态 (π, I, r, g) 决定下一步动作

    论文公式: a_1, ..., a_n ← f_0(π_t, I_t, r_t, g)

    当前实现采用启发式规则（可自改）：
      - 损失上升 → 降学习率 / 换优化器
      - 熵过低 → 增强 Hilbert 相干性演化
      - 权重健康下降 → 调整叠加阈值
      - 效用下降趋势 → 尝试新的动作组合

    扩展能力（借鉴塔珀公式"不可达真理"特性）：
      - declare_unprovability() — 当搜索落入不可达区域时输出"不可证明"
    """

    def __init__(self, inspector: Optional[GödelSelfInspector] = None,
                 updater: Optional[GödelSelfUpdater] = None,
                 max_depth: int = 17):
        # [2026-07-31 P0-fix] 允许 inspector/updater 延迟注入
        # registry 创建实例时无参数,实际使用时由 GödelAgent 注入依赖
        self.inspector = inspector
        self.updater = updater
        self._last_utility: float = 50.0
        self._utility_trend: deque = deque(maxlen=10)
        self._action_log: List[Dict[str, Any]] = []
        self._max_depth = max_depth
        self._boundary = CompletenessBoundary(max_depth=max_depth)
        self._unprovability_declarations: List[Dict[str, Any]] = []

    def decide(self, snapshot: AgentSnapshot) -> List[Dict[str, Any]]:
        """
        基于当前状态快照，决定一系列修改动作

        返回: [{"action": str, "params": {...}}, ...]
        """
        # [2026-07-31 P0-fix] 延迟初始化保护
        if self.updater is None or self.inspector is None:
            return [{"action": "noop", "params": {},
                     "reason": "GödelDecisionEngine 依赖未注入 (inspector/updater=None)"}]
        actions = []
        utility = self.updater._compute_utility()
        self._utility_trend.append(utility)

        losses = snapshot.recent_losses
        if len(losses) >= 4:
            first_half = np.mean(losses[:len(losses)//2])
            second_half = np.mean(losses[len(losses)//2:])
            trending_up = second_half > first_half * 1.1
            trending_down = second_half < first_half * 0.9

            if trending_up and len(losses) >= 4:
                current_lr = snapshot.learning_rate or 0.0003
                new_lr = current_lr * 0.7
                actions.append({"action": "update_learning_rate",
                                "params": {"new_lr": new_lr},
                                "reason": f"损失上升 ({first_half:.3f} → {second_half:.3f})"})

                if second_half > first_half * 1.5:
                    actions.append({"action": "swap_optimizer",
                                    "params": {"optimizer_name": "Adam"},
                                    "reason": "损失上升剧烈，尝试换优化器"})

            elif trending_down:
                current_lr = snapshot.learning_rate or 0.0003
                if current_lr < 0.001:
                    actions.append({"action": "update_learning_rate",
                                    "params": {"new_lr": current_lr * 1.15},
                                    "reason": f"损失下降良好 ({first_half:.3f} → {second_half:.3f})"})

        if snapshot.hilbert_entropy < 0.3 and len(snapshot.born_concepts) > 0:
            actions.append({"action": "update_hilbert_coherence",
                            "params": {"coherence_factor": 2.0},
                            "reason": f"Born熵过低 ({snapshot.hilbert_entropy:.3f})，意识分布集中"})

        if snapshot.weight_stats and isinstance(snapshot.weight_stats, dict):
            health = snapshot.weight_stats.get("health_score", 100.0)
            if health < 60.0:
                actions.append({"action": "update_stack_threshold",
                                "params": {"new_threshold": 0.01},
                                "reason": f"权重健康下降 ({health:.1f}/100)，加强清洗"})

            elif health > 85.0 and len(self._utility_trend) >= 3:
                actions.append({"action": "update_stack_threshold",
                                "params": {"new_threshold": 0.002},
                                "reason": f"权重健康 ({health:.1f}/100)，降低清洗阈值保留更多信息"})

        if not actions and len(losses) >= 2 and losses[-1] < losses[0]:
            actions.append({"action": "no_op",
                            "params": {},
                            "reason": "方向正确，无需修改"})

        if not actions:
            actions.append({"action": "explore_random",
                            "params": {},
                            "reason": "搜索空间未发现明显改进方向，随机探索"})

        for a in actions:
            self._action_log.append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "action": a["action"],
                "utility": utility,
                "reason": a.get("reason", ""),
            })

        return actions

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """执行单个修改动作"""
        name = action["action"]
        params = action.get("params", {})

        try:
            if name == "update_learning_rate":
                return self.updater.update_learning_rate(params["new_lr"])
            elif name == "swap_optimizer":
                return self.updater.swap_optimizer(params["optimizer_name"])
            elif name == "update_hilbert_coherence":
                return self.updater.update_hilbert_coherence(params["coherence_factor"])
            elif name == "update_stack_threshold":
                return self.updater.update_stack_threshold(params["new_threshold"])
            elif name == "update_bridge_strength":
                return self.updater.update_bridge_strength(params.get("strength", 1.0))
            elif name == "update_vision_loss_weight":
                return self.updater.update_vision_loss_weight(params.get("weight", 1.0))
            elif name == "no_op":
                return {"status": "ok", "message": "无操作 (no_op)"}
            elif name == "explore_random":
                import random
                options = ["update_learning_rate", "swap_optimizer",
                           "update_hilbert_coherence", "update_bridge_strength"]
                chosen = random.choice(options)
                if chosen == "update_learning_rate":
                    current = self.inspector._orch._last_optimizer.param_groups[0]["lr"] if self.inspector._orch and getattr(self.inspector._orch, "_last_optimizer", None) else 0.0003
                    new_val = current * np.random.choice([0.5, 0.7, 1.5, 2.0])
                    return self.updater.update_learning_rate(new_val)
                elif chosen == "swap_optimizer":
                    names = ["AdamW", "Adam", "SGD", "RMSprop"]
                    return self.updater.swap_optimizer(np.random.choice(names))
                elif chosen == "update_hilbert_coherence":
                    return self.updater.update_hilbert_coherence(np.random.uniform(0.5, 3.0))
                elif chosen == "update_bridge_strength":
                    return self.updater.update_bridge_strength(np.random.uniform(0.3, 1.8))
                return {"status": "ok", "message": "随机探索"}
            else:
                return {"status": "unknown_action", "action": name}
        except Exception as e:
            return {"status": "error", "reason": str(e), "trace": traceback.format_exc()[-200:]}

    def check_boundary(self, state_fingerprint: Optional[int] = None,
                      depth: int = 0, entropy: Optional[float] = None) -> Dict[str, Any]:
        """
        检查当前搜索状态是否落入不可达区域

        Args:
            state_fingerprint: 当前状态指纹（用于检测指纹环）
            depth: 当前搜索深度
            entropy: 当前信息熵值（用于检测熵停滞）

        Returns:
            边界检查结果，若不可达则包含不可证明声明
        """
        result = self._boundary.check(state_fingerprint, depth, entropy)
        if result['unreachable']:
            return self.declare_unprovability(result)
        return result

    def declare_unprovability(self, boundary_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        声明不可证明性 — 借鉴塔珀公式的"不可达真理"特性

        当搜索落入不可达区域时，输出结构化的"不可证明"声明，
        而非强行编造答案。这是 Gödel 不完备定理的核心精神体现。

        Args:
            boundary_result: 边界检测器的结果

        Returns:
            结构化的不可证明声明
        """
        declaration = {
            "verdict": "UNPROVABLE",
            "unreachable": True,
            "reason": boundary_result['reason'],
            "cycle_length": boundary_result['cycle_length'],
            "search_depth": boundary_result['search_depth'],
            "entropy_delta": boundary_result.get('entropy_delta'),
            "recommendation": boundary_result['recommendation'],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "search_trace": self._action_log[-10:] if self._action_log else []
        }

        self._unprovability_declarations.append(declaration)
        if len(self._unprovability_declarations) > 100:
            self._unprovability_declarations = self._unprovability_declarations[-100:]

        return declaration

    def get_unprovability_history(self) -> List[Dict[str, Any]]:
        """获取不可证明声明历史"""
        return self._unprovability_declarations

    def reset_boundary(self):
        """重置边界检测器状态"""
        self._boundary.reset()


class GödelAgent(BaseModule):
    """
    完整的自指智能体 — 论文 §3-4 的实现

    核心循环 (Algorithm 1 in paper):
      1. s ← self_inspect()                (读取自身代码/状态)
      2. r ← U(E, π)                      (评估当前策略表现)
      3. π, s ← self_improve(π, s, r, g)  (递归改进)

    在天道系统中，Gödel Agent 扮演 "改进决策引擎" 角色：
      - 每 N 步训练后调用一次 decide_and_update()
      - 它监控 π 和 I 的有效性，提出并执行修改
      - 修改记录可回溯，形成可审计的自改进历史
    """

    def __init__(self, orchestrator_ref: Any = None):
        self.orchestrator = orchestrator_ref
        self.inspector = GödelSelfInspector(orchestrator_ref=orchestrator_ref)
        self.updater = GödelSelfUpdater(orchestrator_ref=orchestrator_ref)
        self.decision = GödelDecisionEngine(self.inspector, self.updater)

        if orchestrator_ref is not None:
            orchestrator_ref._godel_inspector = self.inspector
            orchestrator_ref._godel_updater = self.updater

        self._loss_buffer: deque = deque(maxlen=50)
        self._cycle_count = 0
        self._is_active = False
        self._total_actions_executed = 0

    @property
    def cycles_completed(self) -> int:
        """属性：已完成的自改进循环次数"""
        return self._cycle_count

    def decide_and_update(self, current_loss: float, max_actions: int = 3) -> Dict[str, Any]:
        """
        执行一次完整的自改进循环 (对应 paper Algorithm 1):
          1. self_inspect → 读取自身状态
          2. 计算当前效用 r = U(π, I)
          3. f(π, I, r, g) → 产生动作序列
          4. 执行动作 self_update

        Args:
            current_loss: 当前训练损失
            max_actions: 单次循环最多执行的动作数

        Returns:
            完整的循环报告 (状态快照 + 动作列表 + 执行结果)
        """
        self._cycle_count += 1
        self._loss_buffer.append(float(current_loss))

        report = {
            "cycle": self._cycle_count,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "inspection": {},
            "actions": [],
            "utility_before": self.updater._compute_utility(),
            "utility_after": None,
        }

        snapshot = self.inspector.snapshot(list(self._loss_buffer))
        report["inspection"] = {
            "step": snapshot.step_count,
            "code_hash": snapshot.code_hash,
            "hilbert_entropy": round(snapshot.hilbert_entropy, 4),
            "born_top5": dict(list(snapshot.born_concepts.items())[:5]),
            "loss_trend": snapshot.recent_losses[:5],
            "param_count": snapshot.param_count,
        }

        action_list = self.decision.decide(snapshot)

        executed = []
        for i, action in enumerate(action_list[:max_actions]):
            result = self.decision.execute(action)
            executed.append({
                "order": i,
                "action": action["action"],
                "params": {k: (f"{v:.4e}" if isinstance(v, float) else v) for k, v in action["params"].items()},
                "reason": action.get("reason", ""),
                "result": result,
            })
            self._total_actions_executed += 1

            if self.updater._history:
                latest = self.updater._history[-1]
                if latest.utility_after is None:
                    latest.utility_after = self.updater._compute_utility()

        report["actions"] = executed
        report["utility_after"] = self.updater._compute_utility()
        report["utility_delta"] = report["utility_after"] - report["utility_before"]

        successful = sum(1 for a in executed if a["result"].get("status") == "ok")
        self.updater._successful_mods += successful

        report["summary"] = {
            "total_actions_proposed": len(action_list),
            "total_actions_executed": len(executed),
            "successful_modifications": successful,
        }

        return report

    def recursive_self_improve(self, initial_loss: float,
                               max_depth: int = 3,
                               actions_per_round: int = 2) -> List[Dict[str, Any]]:
        """
        递归自我改进: 每次改进后，用新的 (π, I) 再次尝试改进

        对应论文 §3 中公式: π_{t+1}, I_{t+1} = I_t(π_t, I_t, r_t, g)

        与普通单次改进的关键区别：
        - 每一轮的决策函数本身可能已被上一轮修改
        - 上一轮修改的结果成为下一轮的输入 (self-referential)
        """
        results = []
        current_loss = float(initial_loss)

        for depth in range(max_depth):
            report = self.decide_and_update(current_loss, max_actions=actions_per_round)
            report["depth"] = depth
            results.append(report)

            if report["utility_delta"] > 2.0:
                current_loss = self._loss_buffer[-1] if self._loss_buffer else current_loss
                continue

            if report["utility_delta"] < -5.0 and depth > 0:
                self._soft_revert()
                break

            if abs(report["utility_delta"]) < 0.5 and depth > 0:
                break

        return results

    def _soft_revert(self) -> None:
        """软回退: 把最近一次修改的参数恢复旧值"""
        if not self.updater._history:
            return
        last = self.updater._history[-1]
        if last.target == "learning_rate" and self.orchestrator is not None:
            try:
                try:
                    old_lr = float(last.old_value.split("=")[1])
                except Exception as e:
                    _logger.warning("_soft_revert 执行失败: %s", e)
                    old_lr = 0.0003
                self.updater.update_learning_rate(old_lr)
            except Exception as e:
                _logger.warning("_soft_revert 执行失败: %s", e)
        self.updater._history[-1].reverted = True

    def stats(self) -> Dict[str, Any]:
        return {
            "cycles_completed": self._cycle_count,
            "total_actions_executed": self._total_actions_executed,
            "current_utility": self.updater._compute_utility(),
            "inspector": self.inspector.inspect_weights() if self.orchestrator else None,
            "updater": self.updater.stats(),
            "recent_decisions": self.decision._action_log[-5:],
            "modification_history": self.updater.get_modification_history()[-10:],
        }

    def human_report(self) -> str:
        """生成结构化的自改进状态报告"""
        s = self.stats()
        lines = []
        lines.append("=" * 70)
        lines.append(f"  Gödel Agent — 自指智能体状态报告")
        lines.append(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 70)

        lines.append(f"\n  总体状态")
        lines.append(f"  ─────────────────────────────────────────────────────────")
        lines.append(f"  完成循环数: {s['cycles_completed']}")
        lines.append(f"  执行动作数: {s['total_actions_executed']}")
        lines.append(f"  当前效用U(π,I): {s['current_utility']:.2f}/100")

        lines.append(f"\n  修改历史 (最近10次)")
        lines.append(f"  ─────────────────────────────────────────────────────────")
        for m in s["modification_history"]:
            status = "✓" if not m["reverted"] else "↺(已回退)"
            lines.append(f"  [{m['step']:03d}] {status} {m['target']:20s} "
                        f"{m['old']:20s} → {m['new']:20s} "
                        f"[U_before={m['utility_before']:.1f}{(', U_after=' + str(round(m['utility_after'],1)) if m['utility_after'] is not None else '')}]")

        lines.append(f"\n  修改目标分布")
        lines.append(f"  ─────────────────────────────────────────────────────────")
        for target, count in s["updater"]["target_breakdown"].items():
            lines.append(f"  {target:25s}: {count} 次")

        lines.append(f"\n  最近决策")
        lines.append(f"  ─────────────────────────────────────────────────────────")
        for d in s["recent_decisions"]:
            lines.append(f"  [{d['timestamp']}] {d['action']:25s} "
                        f"U={d['utility']:.1f} — {d['reason']}")

        lines.append("")
        lines.append("=" * 70)
        return "\n".join(lines)


GodelAgent = GödelAgent
GodelSelfInspector = GödelSelfInspector
GodelSelfUpdater = GödelSelfUpdater
GodelDecisionEngine = GödelDecisionEngine

__all__ = [
    "GödelAgent", "GodelAgent",
    "GödelSelfInspector", "GodelSelfInspector",
    "GödelSelfUpdater", "GodelSelfUpdater",
    "GödelDecisionEngine", "GodelDecisionEngine",
    "AgentSnapshot", "ModificationRecord",
]

if __name__ == "__main__":
    print("=" * 70)
    print("  Gödel Agent — 自指智能体框架 Demo")
    print("  (arXiv:2410.04444, Yin et al., ACL 2025)")
    print("=" * 70)

    print("\n  ── Demo: 模拟 15 步训练，每 3 步触发一次 Gödel 自改进 ──\n")

    agent = GödelAgent(orchestrator_ref=None)
    loss_trajectory = [8.5, 7.8, 7.2, 6.8, 7.0, 6.5, 6.3, 6.4,
                      6.0, 5.8, 5.7, 5.6, 5.5, 5.55, 5.4]

    for step, loss in enumerate(loss_trajectory):
        if (step + 1) % 3 == 0:
            print(f"  [步骤 {step+1}/15] 损失={loss:.3f} → 触发 Gödel Agent 自改进")
            report = agent.decide_and_update(loss, max_actions=2)

            for a in report["actions"]:
                status_emoji = "✓" if a["result"].get("status") == "ok" else (
                    "•" if a["result"].get("status") == "unknown_action" else "✗")
                reason = a.get("reason", "")[:50]
                print(f"    {status_emoji} {a['action']:25s} → {a['result'].get('message', a['result'].get('status', ''))[:50]}")
                if reason:
                    print(f"       原因: {reason}")

            print(f"    效用 U: {report['utility_before']:.1f} → {report['utility_after']:.1f} "
                  f"(Δ={report['utility_delta']:+.1f})")
            print()
        else:
            print(f"  [步骤 {step+1}/15] 损失={loss:.3f} → 常规训练")

    print(f"\n  ── Demo 结束，生成报告 ──\n")
    print(agent.human_report())

    print(f"\n  ── 递归自我改进验证 (3 层深度) ──\n")
    results = agent.recursive_self_improve(initial_loss=5.4, max_depth=3, actions_per_round=2)
    for r in results:
        print(f"  深度 {r['depth']}: 效用 {r['utility_before']:.1f} → {r['utility_after']:.1f} "
              f"(Δ={r['utility_delta']:+.1f})")
        for a in r["actions"]:
            print(f"    → {a['action']}: {a['result'].get('message', '')[:40]}")

    print("\n" + "=" * 70)
    print("  Gödel Agent Demo 完成 ✓")
    print("=" * 70 + "\n")
