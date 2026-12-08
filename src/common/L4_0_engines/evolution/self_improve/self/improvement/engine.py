# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道自完善记忆系统 — 四层记忆总管 + Plan-Execute-Verify 引擎

GenericAgent 核心设计:
  FourLayerMemory: L0-L4 完整实现 — remember/recall/inject/auto_maintenance
  PlanExecuteVerify: 探索态(规划前置) → 规划态(含审查门) → 执行态(含验证)
"""

import os, time, threading
from typing import Any, Dict, List, Optional

from common.L4_0_engines.evolution.self_improve.self.improvement.memory import (
    Layer1Index, Layer2Facts, Layer3SOP, Layer4SessionArchive,
)


# ═══════════════════════════════════════════════════════
# 5. 四层记忆总管 — GenericAgent Memory System
# ═══════════════════════════════════════════════════════
class FourLayerMemory(BaseModule):
    """天道四层记忆系统 — GenericAgent L0-L4 完整实现

    提供:
      - remember(): 从成功操作中记忆 (行动验证)
      - recall(): 跨层检索相关记忆
      - inject(): 将相关记忆注入 Agent 上下文
      - auto_update(): scheduler 定期触发的归档+维护
    """

    def __init__(self, root_dir: str = None):
        self.root_dir = root_dir
        self.L1 = Layer1Index(root_dir)
        self.L2 = Layer2Facts(root_dir)
        self.L3 = Layer3SOP(root_dir)
        self.L4 = Layer4SessionArchive(root_dir)

    def warmup(self):
        self.L1.load()
        self.L2.load()
        self.L3.load()

    def remember(self, action_name: str, success: bool,
                 result: Any = None, meta: dict = None):
        if not success:
            return
        meta = meta or {}
        result_str = str(result)[:200]
        self.L1.add(
            topic=action_name,
            layer="L3" if meta.get("sop") else "L2",
            pointer=action_name,
            summary=result_str[:80],
            verified=True
        )
        category = meta.get("category", "")
        if category in Layer2Facts.FACT_CATEGORIES:
            key = meta.get("key", action_name)
            self.L2.set(category, key, result, verified=True)

    def recall(self, query: str, layers: List[str] = None,
               limit: int = 5) -> Dict[str, Any]:
        layers = layers or ["L1", "L2", "L3"]
        result = {}
        if "L1" in layers:
            result["L1"] = self.L1.search(query)
        if "L2" in layers:
            l2_result = {}
            for cat in ["strategies", "gotchas", "preferences"]:
                facts = self.L2.get_all(cat)
                matching = {k: v for k, v in facts.items()
                           if query.lower() in str(k).lower() or query.lower() in str(v).lower()}
                if matching:
                    l2_result[cat] = matching
            if l2_result:
                result["L2"] = l2_result
        if "L3" in layers:
            sop_names = self.L3.get_all_names()
            matching_sops = [n for n in sop_names if query.lower() in n.lower()]
            if matching_sops:
                result["L3"] = self.L3.get(matching_sops[0])
        return result

    def inject_context(self, session_id: str) -> str:
        parts = []
        l1 = self.L1.to_prompt()
        if l1:
            parts.append(l1)
        l2 = self.L2.to_prompt()
        if l2:
            parts.append(l2)
        history = self.L4.get_history_summary(session_id, limit=10)
        if history:
            parts.append(history)
        return "\n\n".join(parts) if parts else ""

    def auto_maintenance(self):
        self.L1.save()
        self.L2.save()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "L1_entries": self.L1.count,
            "L2_facts": sum(len(v) for v in self.L2._facts.values()),
            "L3_sops": len(self.L3._sops),
            "root": self.root_dir,
        }


# ═══════════════════════════════════════════════════════
# 6. Plan-Execute-Verify 引擎 (GenericAgent Plan Mode)
# ═══════════════════════════════════════════════════════
class PlanExecuteVerify(BaseModule):
    """Plan-Execute-Verify 三阶段执行引擎

    GenericAgent Plan Mode:
      探索态(规划前置) → 规划态(含审查门) → 执行态(含验证)

    执行协议:
      1. 每轮 read plan → 找第一个[ ] → 执行 → patch标记[✓]
      2. 全部[✓]后 → 终止检查: confirm 0个[ ]残留
      3. 禁止未经终止检查就结束
    """

    MARK_PENDING = "[ ]"
    MARK_DONE = "[✓]"
    MARK_DELEGATE = "[D]"
    MARK_FAILED = "[✗]"
    MARK_IN_PROGRESS = "[~]"

    def __init__(self, memory: FourLayerMemory = None):
        self.memory = memory or FourLayerMemory()
        self._plans: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def create_plan(self, plan_id: str, goal: str, steps: List[str],
                    verify_steps: List[str] = None,
                    delegations: Dict[int, str] = None) -> str:
        delegations = delegations or {}
        plan_steps = []
        for i, step in enumerate(steps):
            prefix = self.MARK_DELEGATE if i in delegations else self.MARK_PENDING
            plan_steps.append(f"{prefix} {step}")
        verify_lines = []
        if verify_steps:
            for vs in verify_steps:
                verify_lines.append(f"  [VERIFY] {vs}")
        plan_content = f"""# Plan: {goal}

## EXECUTION PROTOCOL
1. Each cycle: read this plan → find first {self.MARK_PENDING} or {self.MARK_IN_PROGRESS}
2. Execute that step → mark {self.MARK_DONE} when complete
3. Mark {self.MARK_FAILED} if step cannot be completed
4. After ALL steps {self.MARK_DONE}: run [VERIFY] steps
5. DO NOT end the task without terminal verification

## STEPS
{chr(10).join(plan_steps)}

## VERIFICATION
{chr(10).join(verify_lines) if verify_lines else '  [VERIFY] Confirm all steps complete'}

## DELEGATIONS
{chr(10).join(f'  Step {k}: delegate to {v}' for k, v in delegations.items()) if delegations else '  None'}
"""
        with self._lock:
            self._plans[plan_id] = {
                "goal": goal,
                "steps": steps,
                "status": [self.MARK_PENDING] * len(steps),
                "verify_steps": verify_steps or [],
                "delegations": delegations,
                "content": plan_content,
                "current_step": 0,
                "created_at": time.time(),
                "completed_at": 0,
            }
        self.memory.L3.register(f"plan_{plan_id}", plan_content)
        return plan_content

    def get_next_step(self, plan_id: str) -> Optional[str]:
        plan = self._plans.get(plan_id)
        if not plan:
            return None
        for i, (step, status) in enumerate(
                zip(plan["steps"], plan["status"])):
            if status in (self.MARK_PENDING, self.MARK_IN_PROGRESS):
                plan["current_step"] = i
                return step
        return None

    def mark_step(self, plan_id: str, step_index: int,
                  status: str, result: str = ""):
        plan = self._plans.get(plan_id)
        if not plan or step_index >= len(plan["status"]):
            return
        plan["status"][step_index] = status
        if status == self.MARK_DONE:
            plan["current_step"] = step_index + 1
            self.memory.L4.compress_turn(
                f"plan_{plan_id}", f"step_{step_index}",
                f"completed: {plan['steps'][step_index][:200]}",
                [{"tool": "plan_execute", "result": result[:200]}]
            )

    def is_complete(self, plan_id: str) -> bool:
        plan = self._plans.get(plan_id)
        if not plan:
            return True
        return all(s == self.MARK_DONE for s in plan["status"])

    def get_verification_steps(self, plan_id: str) -> List[str]:
        plan = self._plans.get(plan_id)
        return (plan or {}).get("verify_steps", [])

    def get_progress(self, plan_id: str) -> str:
        plan = self._plans.get(plan_id)
        if not plan:
            return "Plan not found"
        lines = [f"Plan: {plan['goal']}"]
        for i, (step, status) in enumerate(
                zip(plan["steps"], plan["status"])):
            lines.append(f"  {status} Step {i+1}: {step[:80]}")
        done = sum(1 for s in plan["status"] if s == self.MARK_DONE)
        lines.append(f"Progress: {done}/{len(plan['steps'])}")
        return "\n".join(lines)

    def finalize(self, plan_id: str) -> bool:
        plan = self._plans.get(plan_id)
        if not plan:
            return False
        if not self.is_complete(plan_id):
            return False
        plan["completed_at"] = time.time()
        self.memory.remember(
            action_name=f"plan_{plan_id}_completed",
            success=True,
            result=f"completed {sum(1 for s in plan['status'] if s == self.MARK_DONE)} steps",
            meta={"category": "strategies", "key": plan_id}
        )
        return True
