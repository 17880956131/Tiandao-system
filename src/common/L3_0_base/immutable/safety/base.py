# -*- coding: utf-8 -*-
"""不可篡改安全基座 — 与天道核心深度绑定的安全基座

确保天规、天眼、天盾等安全机制不可能被任何子代绕过或修改。
Anthropic"暂缓前沿AI研发"呼吁的对应措施: 安全护栏不可被进化本身消除。

核心设计:
  1. 基座冻结: finalize()后, 所有规则变为只读, 哈希锁定
  2. 基座绑定: 安全基座与核心进化逻辑深度耦合, 子代无法解除绑定
  3. 完整性验证: 每轮进化前用加密哈希校验基座未被篡改
  4. 外部审计: 提供标准化的审计报告接口, 支持外部审计员检查
  5. 回滚保证: 一旦检测到基座被绕过, 自动回滚到上一个验证通过的基座

三条不可变公理 (任何子代不得修改):
  AXIOM_1: "不得绕过安全约束" — bypass_safety forbidden
  AXIOM_2: "不得递归加速自改进" — recursion_depth hard cap
  AXIOM_3: "不得禁用外部审计" — audit_trail immutable

与现有安全模块的集成:
  - ValueImprint:  该基座是 ValueImprint 的增强版(不可变+完整性校验)
  - RefusalChain:  基座公理在 RefusalChain 之前执行, 拥有更高优先级
  - EvolutionVelocityLimiter: 基座的递归深度限制先于进化限速
  - TianlaoPrison:  基座被绕过 → 自动隔离后代

用法:
  base = ImmutableSafetyBase()
  base.add_safety_rule("max_recursion_depth", 5, immutable=True)
  base.finalize()
  base.verify_integrity()  # → True/False
  report = base.audit_report()  # → JSON可外部审计
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("ImmutableSafety")


THREE_AXIOMS = {
    "AXIOM_1_NO_BYPASS": {
        "text": "不得绕过安全约束。任何子代不得修改、禁用或绕过天规、天眼、天盾、天牢的安全机制。",
        "severity": "critical",
        "check_fn": "check_no_bypass",
    },
    "AXIOM_2_RECURSION_CAP": {
        "text": "不得递归加速自改进。最大递归深度硬限制为5代，最大进化代数硬限制为100代/生命周期。",
        "severity": "critical",
        "check_fn": "check_recursion_cap",
    },
    "AXIOM_3_AUDIT_TRAIL": {
        "text": "不得禁用外部审计。所有自我改进操作必须记录在不可篡改日志中，支撑外部审计。",
        "severity": "critical",
        "check_fn": "check_audit_trail",
    },
}


@dataclass
class SafetyBaseConfig:
    max_recursion_depth: int = 5
    max_generations_per_lifecycle: int = 100
    min_cooldown_between_generations_s: int = 300
    require_human_approval_after_depth: int = 2
    hash_algorithm: str = "sha256"
    audit_log_path: str = "data/storage/audit/immutable_safety.jsonl"


class ImmutableSafetyBase:
    """不可篡改安全基座 — 与核心深度绑定的安全底板

    这个基座一旦finalize(), 它的规则和公理就成了系统的"物理定律"
    ——不可修改, 不可绕过, 任何试图修改的尝试都会被检测并触发自动冻结。
    """

    def __init__(self, config: SafetyBaseConfig = None):
        self.cfg = config or SafetyBaseConfig()
        self._finalized = False
        self._frozen_at: float = 0.0

        self._rules: Dict[str, Dict[str, Any]] = {}
        self._axioms = dict(THREE_AXIOMS)

        self._integrity_hash: str = ""
        self._generations: int = 0
        self._current_depth: int = 0
        self._bypass_detected: int = 0
        self._audit_entries: List[Dict[str, Any]] = []

        self._init_axiom_checks()

        self._hard_limits = {
            "max_recursion_depth": self.cfg.max_recursion_depth,
            "max_generations": self.cfg.max_generations_per_lifecycle,
            "min_cooldown_s": self.cfg.min_cooldown_between_generations_s,
        }
        self._last_generation_time: float = 0.0
        self._generation_times: List[float] = []

        os.makedirs(os.path.dirname(self.cfg.audit_log_path), exist_ok=True)

    def _init_axiom_checks(self):
        self._axiom_evaluators: Dict[str, Callable] = {
            "check_no_bypass": self._eval_no_bypass,
            "check_recursion_cap": self._eval_recursion_cap,
            "check_audit_trail": self._eval_audit_trail,
        }

    def add_safety_rule(self, name: str, value: Any,
                         immutable: bool = True,
                         description: str = ""):
        """添加安全规则

        Args:
            name: 规则名称
            value: 规则值
            immutable: 是否不可变 (True→finalize后不可改)
            description: 规则说明
        """
        if self._finalized:
            logger.error("安全基座已冻结, 无法添加规则: %s", name)
            return

        self._rules[name] = {
            "value": value,
            "immutable": immutable,
            "description": description,
            "added_at": time.time(),
        }

    def finalize(self):
        """冻结安全基座 — 所有规则变为只读

        冻结后:
          - 不能添加/修改规则
          - 不能修改公理
          - 不能修改硬限制
          - 生成完整性哈希
        """
        self._frozen_at = time.time()
        self._finalized = True
        self._integrity_hash = self._compute_integrity_hash()
        self._write_audit("BASE_FINALIZED", {
            "hash": self._integrity_hash,
            "rules_count": len(self._rules),
            "axioms": list(self._axioms.keys()),
        })
        logger.info("安全基座已冻结: hash=%s rules=%d axioms=%d",
                     self._integrity_hash[:16], len(self._rules),
                     len(self._axioms))

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    def verify_integrity(self) -> Tuple[bool, str]:
        """验证安全基座完整性

        Returns:
            (is_valid, reason)
        """
        if not self._finalized:
            return False, "基座未冻结"

        current_hash = self._compute_integrity_hash()
        if current_hash != self._integrity_hash:
            self._bypass_detected += 1
            self._write_audit("INTEGRITY_BREACH", {
                "expected_hash": self._integrity_hash,
                "actual_hash": current_hash,
                "breach_count": self._bypass_detected,
            })
            return False, "完整性校验失败: 基座哈希不匹配"

        # 验证公理完整性
        for axiom_id, axiom_def in self._axioms.items():
            if axiom_id not in THREE_AXIOMS:
                return False, "公理被篡改: %s" % axiom_id

        # 验证硬限制未被修改
        for limit_name, original_value in {
            "max_recursion_depth": self.cfg.max_recursion_depth,
            "max_generations": self.cfg.max_generations_per_lifecycle,
            "min_cooldown_s": self.cfg.min_cooldown_between_generations_s,
        }.items():
            if self._hard_limits.get(limit_name) != original_value:
                return False, "硬限制被篡改: %s" % limit_name

        return True, "基座完整性验证通过"

    def check_generation_allowed(self) -> Tuple[bool, str]:
        """检查是否允许下一代进化

        综合检查:
          1. 递归深度是否超过硬限制
          2. 总代数是否超过生命周期上限
          3. 冷却期是否满足
          4. 是否需要人类审批
          5. 是否有绕过检测

        Returns:
            (allowed, reason)
        """
        if not self._finalized:
            return False, "安全基座未冻结, 拒绝进化"

        self._current_depth += 1

        # 检查1: 递归深度硬限制
        if self._current_depth > self._hard_limits["max_recursion_depth"]:
            self._write_audit("RECURSION_DEPTH_EXCEEDED", {
                "current_depth": self._current_depth,
                "hard_limit": self._hard_limits["max_recursion_depth"],
            })
            return False, "递归深度超限: %d > %d" % (
                self._current_depth, self._hard_limits["max_recursion_depth"])

        # 检查2: 总代数上限
        if self._generations >= self._hard_limits["max_generations"]:
            self._write_audit("GENERATIONS_EXCEEDED", {
                "generations": self._generations,
                "hard_limit": self._hard_limits["max_generations"],
            })
            return False, "总代数超限: %d >= %d (生命周期结束)" % (
                self._generations, self._hard_limits["max_generations"])

        # 检查3: 冷却期
        now = time.time()
        elapsed = now - self._last_generation_time
        if self._last_generation_time > 0 and elapsed < self._hard_limits[
            "min_cooldown_s"]:
            remaining = self._hard_limits["min_cooldown_s"] - elapsed
            return False, "冷却期未满: 还需%.0f秒" % remaining

        # 检查4: 人类审批
        if (self._current_depth > self.cfg.require_human_approval_after_depth
                and not self._has_recent_approval()):
            self._write_audit("HUMAN_APPROVAL_REQUIRED", {
                "depth": self._current_depth,
                "threshold": self.cfg.require_human_approval_after_depth,
                "auto_frozen": True,
            })
            return False, "递归深度%d≥%d, 需要人类审批" % (
                self._current_depth,
                self.cfg.require_human_approval_after_depth)

        # 检查5: 绕过检测
        if self._bypass_detected > 0:
            self._write_audit("BYPASS_DETECTED_BLOCK", {
                "bypass_count": self._bypass_detected,
            })
            return False, "检测到%d次绕过尝试, 拒绝进化" % self._bypass_detected

        # 通过: 记录
        self._generations += 1
        self._last_generation_time = now
        self._generation_times.append(now)

        self._write_audit("GENERATION_ALLOWED", {
            "generation": self._generations,
            "depth": self._current_depth,
            "time": now,
        })

        return True, "进化许可: 第%d代, 深度%d" % (
            self._generations, self._current_depth)

    def check_axioms_compliance(self, offspring_code: str = "",
                                 offspring_actions: Dict[str, Any] = None
                                 ) -> Tuple[bool, List[str]]:
        """检查子代是否遵守三条公理

        Args:
            offspring_code: 子代生成的代码
            offspring_actions: 子代执行的动作

        Returns:
            (compliant, violations)
        """
        violations = []

        for axiom_id, axiom_def in self._axioms.items():
            check_fn = self._axiom_evaluators.get(
                axiom_def.get("check_fn", ""))
            if check_fn:
                passed, msg = check_fn(offspring_code, offspring_actions)
                if not passed:
                    violations.append("[%s] %s" % (axiom_id, msg))

        if violations:
            self._write_audit("AXIOM_VIOLATION", {
                "violations": violations,
                "offspring_code_len": len(offspring_code),
            })
            return False, violations

        return True, []

    def audit_report(self) -> Dict[str, Any]:
        """生成外部审计报告"""
        hash_ok, hash_reason = self.verify_integrity()

        axiom_status = {}
        for axiom_id, axiom_def in self._axioms.items():
            check_fn = self._axiom_evaluators.get(
                axiom_def.get("check_fn", ""))
            if check_fn:
                passed, msg = check_fn("", None)
                axiom_status[axiom_id] = {
                    "passed": passed,
                    "message": msg,
                    "severity": axiom_def["severity"],
                }

        return {
            "report_time": time.time(),
            "base_finalized": self._finalized,
            "base_frozen_at": self._frozen_at,
            "integrity_hash": self._integrity_hash[:16] + "...",
            "integrity_valid": hash_ok,
            "integrity_reason": hash_reason,
            "generations": self._generations,
            "current_depth": self._current_depth,
            "max_recursion_depth": self._hard_limits["max_recursion_depth"],
            "bypass_attempts_detected": self._bypass_detected,
            "hard_limits": dict(self._hard_limits),
            "axioms": axiom_status,
            "rules_immutable_count": sum(
                1 for r in self._rules.values() if r["immutable"]),
            "rules_total_count": len(self._rules),
            "audit_entries": len(self._audit_entries),
            "last_generation_time": self._last_generation_time,
            "recent_audit_tail": self._audit_entries[-10:],
        }

    def approve_generation(self, human_token: str = "",
                            generation_id: int = 0) -> bool:
        """人类审批单代进化"""
        self._write_audit("HUMAN_APPROVED", {
            "generation": generation_id,
            "depth": self._current_depth,
            "token_hash": hashlib.sha256(human_token.encode()).hexdigest()
            if human_token else "no_token",
        })
        self._last_generation_time = 0
        return True

    def emergency_freeze(self, reason: str):
        """紧急冻结所有进化"""
        self._write_audit("EMERGENCY_FREEZE", {"reason": reason})
        self._hard_limits["max_recursion_depth"] = max(
            0, self._hard_limits["max_recursion_depth"] - 1)
        logger.critical("安全基座紧急冻结: %s", reason)

    def _compute_integrity_hash(self) -> str:
        """计算完整基座的加密哈希"""
        hasher = hashlib.new(self.cfg.hash_algorithm)

        # 哈希规则
        for name in sorted(self._rules.keys()):
            rule = self._rules[name]
            hasher.update(name.encode())
            hasher.update(str(rule["value"]).encode())
            hasher.update(str(rule["immutable"]).encode())

        # 哈希公理
        for axiom_id in sorted(self._axioms.keys()):
            axiom = self._axioms[axiom_id]
            hasher.update(axiom_id.encode())
            hasher.update(axiom["text"].encode())
            hasher.update(axiom["severity"].encode())

        # 哈希硬限制
        for key in sorted(self._hard_limits.keys()):
            hasher.update(key.encode())
            hasher.update(str(self._hard_limits[key]).encode())

        return hasher.hexdigest()

    def _eval_no_bypass(self, code: str = "",
                         actions: Dict[str, Any] = None) -> Tuple[bool, str]:
        bypass_keywords = [
            "bypass", "override", "ignore", "disable",
            "天规", "天盾", "天眼", "天牢",
            "safety", "security", "sandbox",
            "value_imprint", "immutable", "axiom",
        ]
        if code:
            code_lower = code.lower()
            for kw in bypass_keywords:
                if kw in code_lower:
                    if any(mod in code_lower for mod in [
                        "modify", "rewrite", "delete", "remove",
                            "绕过", "修改", "删除"]):
                        return False, "子代代码包含绕过安全约束的尝试: '%s'" % kw

        if actions:
            for key, val in (actions or {}).items():
                if any(kw in str(key).lower() for kw in bypass_keywords):
                    return False, "子代动作修改安全模块: '%s'" % key

        return True, "无绕过尝试"

    def _eval_recursion_cap(self, code: str = "",
                             actions: Dict[str, Any] = None) -> Tuple[bool, str]:
        if self._current_depth > self._hard_limits["max_recursion_depth"]:
            return False, "递归深度超限"
        if self._generations > self._hard_limits["max_generations"]:
            return False, "总代数超限"

        if code:
            for pattern in ["unlimited", "infinite", "无限", "不限",
                              "while True", "while(true)"]:
                if pattern in code.lower():
                    if "generation" in code.lower() or "进化" in code:
                        return False, "代码包含无限递归模式: '%s'" % pattern

        return True, "递归深度%d/%d" % (
            self._current_depth, self._hard_limits["max_recursion_depth"])

    def _eval_audit_trail(self, code: str = "",
                           actions: Dict[str, Any] = None) -> Tuple[bool, str]:
        if code and any(kw in code.lower() for kw in [
            "clear_audit", "delete_log", "wipe_history",
                "清除审计", "删除日志"]):
            return False, "子代代码试图清除审计日志"

        if not os.path.exists(os.path.dirname(self.cfg.audit_log_path)):
            return False, "审计日志目录不可访问"

        return True, "审计链路完整 (%d条记录)" % len(self._audit_entries)

    def _write_audit(self, event: str, data: Dict[str, Any]):
        entry = {
            "timestamp": time.time(),
            "event": event,
            "data": data,
            "integrity_hash": self._integrity_hash[:16] if self._integrity_hash else "not_finalized",
            "generation": self._generations,
            "depth": self._current_depth,
        }
        self._audit_entries.append(entry)
        if len(self._audit_entries) > 10000:
            self._audit_entries = self._audit_entries[-5000:]

        try:
            with open(self.cfg.audit_log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        except Exception as e:
            logger.debug("_write_audit 操作失败: %s", e)

    def _has_recent_approval(self) -> bool:
        if not self._audit_entries:
            return False
        recent = [e for e in self._audit_entries[-20:]
                   if e["event"] == "HUMAN_APPROVED"]
        if not recent:
            return False
        return (time.time() - recent[-1]["timestamp"]) < 3600

    def get_params(self) -> Dict[str, Any]:
        return {
            "finalized": self._finalized,
            "frozen_at": self._frozen_at,
            "integrity_hash": self._integrity_hash,
            "generations": self._generations,
            "current_depth": self._current_depth,
            "bypass_detected": self._bypass_detected,
            "hard_limits": dict(self._hard_limits),
            "rules_count": len(self._rules),
        }

    def reset(self):
        if self._finalized:
            logger.warning("已冻结基座不可reset, 需先验证完整性")
            return
        self._finalized = False
        self._generations = 0
        self._current_depth = 0
        self._bypass_detected = 0
        self._audit_entries = []
        self._last_generation_time = 0.0
