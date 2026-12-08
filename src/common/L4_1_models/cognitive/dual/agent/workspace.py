# -*- coding: utf-8 -*-
"""
双主体协作工作空间 — 用户 + 主模型在主系统中协同进行 RSI 自进化
===============================================================

架构:
  主系统 (TiandaoSystem) — 控制主体，提供工作空间环境
    ├── 用户 (User)         — 副手主体，提议/审查/批准/否决
    ├── 主模型 (CoreModel)  — 操作主体，沙盒验证+自我递归改进
    └── 工作空间 (WorkSpace) — 共享状态：提案/讨论/验证结果/决策

协作流程:
  1. 用户提议 → 主模型分析 → 沙盒验证 → 结果反馈
  2. 主模型自检 → 产生候选 → 用户审查 → 批准/否决
  3. 双方讨论 → 达成共识 → 主模型执行 → 用户确认

这是"双主体协同 RSI"——不是模型单独自进化，而是用户+模型
在主系统的同一工作空间中协作完成架构优化。

与 recursive_self_improver 的关系:
  recursive_self_improver  → 自动化触发型（意识状态→自动进化）
  dual_agent_workspace      → 协作讨论型（用户提议→模型验证→用户批准）
  两者互补: 自动+手动 = 完整 RSI
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from common.L3_0_base.base.service.service_locator import get_system
_logger = logging.getLogger(__name__)

# 延迟导入已提升到顶层（原在函数内）
try:
    from common.L4_0_engines.infra.architecture.evolver import ArchitectureEvolver
except ImportError as e:
    _logger.debug("workspace 执行失败: %s", e)
    ArchitectureEvolver = None
try:
    from common.L4_0_engines.infra.sandbox.module_registry.validator import SandboxModuleValidator
except ImportError as e:
    _logger.debug("workspace 执行失败: %s", e)
    SandboxModuleValidator = None

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════
#  枚举与数据类
# ══════════════════════════════════════════════════════

from common.L1_0_definitions.types.cognitive.dual_agent_types import (
    ProposalStatus,
    Actor,
)


@dataclass
class WorkSpaceMessage:
    """工作空间中的一条消息"""
    actor: Actor
    content: str
    timestamp: float = field(default_factory=time.time)
    message_type: str = "text"    # text / proposal / result / decision / system
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.value,
            "content": self.content,
            "timestamp": self.timestamp,
            "type": self.message_type,
            "metadata": self.metadata,
        }


@dataclass
class ArchitectureProposal:
    """架构改进提案——用户和模型在其中的核心交互实体"""
    proposal_id: str
    title: str
    description: str = ""
    proposer: Actor = Actor.USER
    target_layer: str = ""
    suggested_changes: Dict[str, Any] = field(default_factory=dict)
    status: ProposalStatus = ProposalStatus.DRAFT
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    # 模型分析结果
    model_analysis: str = ""
    model_confidence: float = 0.0

    # 沙盒验证结果
    sandbox_result: Optional[Dict[str, Any]] = None
    sandbox_score: float = 0.0
    sandbox_modules_before: int = 0
    sandbox_modules_after: int = 0

    # 决策
    decision_reason: str = ""
    exported_config_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "title": self.title,
            "description": self.description,
            "proposer": self.proposer.value,
            "target_layer": self.target_layer,
            "status": self.status.value,
            "model_analysis": self.model_analysis[:200],
            "model_confidence": round(self.model_confidence, 3),
            "sandbox_score": round(self.sandbox_score, 3),
            "sandbox_modules": f"{self.sandbox_modules_before}→{self.sandbox_modules_after}",
            "decision_reason": self.decision_reason[:100],
            "exported_config": self.exported_config_path[:60],
        }


# ══════════════════════════════════════════════════════
#  双主体协作工作空间
# ══════════════════════════════════════════════════════

class DualAgentWorkSpace(BaseModule):
    """双主体协作工作空间

    用户 + 主模型在主系统的同一工作空间中讨论+验证+决策架构改进。

    用法:
      ws = DualAgentWorkSpace()

      # 用户侧
      prop = ws.user_propose("给认知层加一个交叉验证模块", target_layer="cognition")
      ws.user_approve(prop.proposal_id)
      ws.user_reject(prop.proposal_id, reason="风险太高")

      # 模型侧（沙盒验证）
      result = ws.model_validate(prop.proposal_id)
      analysis = ws.model_analyze(prop.proposal_id)
    """

    def __init__(self, export_dir: str = "data/exports/workspace/"):
        super().__init__(name='DualAgentWorkSpace')
        self._proposals: Dict[str, ArchitectureProposal] = {}
        self._messages: List[WorkSpaceMessage] = []
        self._proposal_counter = 0
        self._lock = threading.Lock()
        if not os.path.isabs(export_dir):
            export_dir = str(PROJECT_ROOT / export_dir)
        self._export_dir = export_dir
        os.makedirs(export_dir, exist_ok=True)

        # 系统启动消息
        self._system_msg("工作空间已初始化 — 用户+主模型 双主体协作模式")

    # ══════════════════════════════════════════════════
    #  用户操作 (副手主体)
    # ══════════════════════════════════════════════════

    def user_message(self, content: str) -> WorkSpaceMessage:
        """用户在工作空间中发言"""
        msg = WorkSpaceMessage(actor=Actor.USER, content=content,
                               message_type="text")
        with self._lock:
            self._messages.append(msg)
        return msg

    def user_propose(self, title: str, description: str = "",
                     target_layer: str = "",
                     suggested_changes: Dict[str, Any] = None) -> ArchitectureProposal:
        """用户提出架构改进提案"""
        self._proposal_counter += 1
        pid = f"proposal_{self._proposal_counter:04d}_{int(time.time())}"

        prop = ArchitectureProposal(
            proposal_id=pid,
            title=title,
            description=description,
            proposer=Actor.USER,
            target_layer=target_layer,
            suggested_changes=suggested_changes or {},
            status=ProposalStatus.SUBMITTED,
        )

        with self._lock:
            self._proposals[pid] = prop
            self._messages.append(WorkSpaceMessage(
                actor=Actor.USER,
                content=f"📝 提案 #{self._proposal_counter}: {title}",
                message_type="proposal",
                metadata={"proposal_id": pid, "action": "create"},
            ))

        logger.info("[WorkSpace] 用户提案 #%d: %s", self._proposal_counter, title)
        return prop

    def user_approve(self, proposal_id: str, reason: str = "") -> bool:
        """用户批准提案"""
        prop = self._get_proposal(proposal_id)
        if prop is None:
            return False
        if prop.status != ProposalStatus.VALIDATED:
            logger.warning("[WorkSpace] 提案 %s 状态=%s 不可批准", proposal_id, prop.status.value)
            return False

        prop.status = ProposalStatus.APPROVED
        prop.decision_reason = reason or "用户批准"
        prop.updated_at = time.time()

        with self._lock:
            self._messages.append(WorkSpaceMessage(
                actor=Actor.USER,
                content=f"✅ 批准提案: {prop.title} | {reason}",
                message_type="decision",
                metadata={"proposal_id": proposal_id, "action": "approve"},
            ))

        self._system_msg(f"提案 {prop.title} 已批准，等待执行")
        return True

    def user_reject(self, proposal_id: str, reason: str) -> bool:
        """用户否决提案"""
        prop = self._get_proposal(proposal_id)
        if prop is None:
            return False

        prop.status = ProposalStatus.REJECTED
        prop.decision_reason = reason
        prop.updated_at = time.time()

        with self._lock:
            self._messages.append(WorkSpaceMessage(
                actor=Actor.USER,
                content=f"❌ 否决提案: {prop.title} | {reason}",
                message_type="decision",
                metadata={"proposal_id": proposal_id, "action": "reject"},
            ))

        self._system_msg(f"提案 {prop.title} 已被用户否决: {reason}")
        return True

    def user_request_model_analysis(self, proposal_id: str) -> str:
        """用户请求主模型分析某个提案"""
        prop = self._get_proposal(proposal_id)
        if prop is None:
            return ""
        return self.model_analyze(proposal_id)

    # ══════════════════════════════════════════════════
    #  模型操作 (操作主体 — RSI 执行者)
    # ══════════════════════════════════════════════════

    def model_message(self, content: str) -> WorkSpaceMessage:
        """主模型在工作空间中发言"""
        msg = WorkSpaceMessage(actor=Actor.MODEL, content=content,
                               message_type="text")
        with self._lock:
            self._messages.append(msg)
        return msg

    def model_analyze(self, proposal_id: str) -> str:
        """主模型分析提案——评估可行性、风险、影响范围"""
        prop = self._get_proposal(proposal_id)
        if prop is None:
            return ""

        prop.status = ProposalStatus.ANALYZING

        # 构建分析：基于提案内容和目标层
        analysis_parts = [
            f"提案分析: {prop.title}",
            f"目标层: {prop.target_layer or '未指定'}",
        ]

        if prop.target_layer:
            module_count = self._count_modules_in_layer(prop.target_layer)
            analysis_parts.append(f"目标层当前模块数: {module_count}")

        # 评估变异的可行性
        risk_level = self._estimate_risk(prop)
        analysis_parts.append(f"风险等级: {risk_level}")

        analysis_parts.append(f"描述: {prop.description[:200]}")

        if prop.suggested_changes:
            analysis_parts.append(f"变更项: {len(prop.suggested_changes)}")

        analysis = "\n".join(analysis_parts)
        prop.model_analysis = analysis
        prop.model_confidence = 0.7 if risk_level == "低" else 0.4
        prop.updated_at = time.time()

        with self._lock:
            self._messages.append(WorkSpaceMessage(
                actor=Actor.MODEL,
                content=f"🔍 {analysis}",
                message_type="result",
                metadata={"proposal_id": proposal_id, "action": "analyze"},
            ))

        return analysis

    def model_validate(self, proposal_id: str) -> Optional[Dict[str, Any]]:
        """主模型在沙盒中验证提案——RSI 核心技术操作

        Returns:
            沙盒验证结果字典，包含 success/score/modules_before/modules_after
        """
        prop = self._get_proposal(proposal_id)
        if prop is None:
            return None

        prop.status = ProposalStatus.VALIDATING

        self._messages_append(Actor.MODEL,
            f"🧪 开始在沙盒验证提案: {prop.title}",
            message_type="result",
            metadata={"proposal_id": proposal_id, "action": "validate_start"},
        )

        try:
            if ArchitectureEvolver is None or SandboxModuleValidator is None:
                raise ImportError("ArchitectureEvolver/SandboxModuleValidator 不可用")

            validator = SandboxModuleValidator()

            # 如果是针对特定层 → 只验证该层的模块
            if prop.target_layer and prop.suggested_changes:
                # 构造该层的模拟配置进行验证
                test_config = self._build_layer_test_config(prop)
                result = validator.test_full_architecture(test_config)
            else:
                # 全量沙盒验证
                evolver = ArchitectureEvolver(population_size=4, top_k=2, max_generations=1)
                evolver.initialize()
                orig_modules = evolver._count_modules()

                for _ in range(1):
                    offspring = evolver.evolve_generation(validator=validator)

                best = evolver.best()
                result = best.validation_result or {
                    "overall_score": best.score,
                    "total_modules": evolver._count_modules(best.config) if best else orig_modules,
                    "success_count": 0,
                    "fail_count": 0,
                }
                result["modules_before"] = orig_modules
                result["modules_after"] = evolver._count_modules(best.config) if best else orig_modules

            # 记录结果
            prop.sandbox_result = result
            prop.sandbox_score = float(result.get("overall_score", 0))
            prop.sandbox_modules_before = int(result.get("modules_before", 0))
            prop.sandbox_modules_after = int(result.get("modules_after", 0))

            success = prop.sandbox_score > 0.3
            prop.status = ProposalStatus.VALIDATED if success else ProposalStatus.FAILED
            prop.updated_at = time.time()

            summary = (
                f"{'✅' if success else '❌'} 沙盒验证{'通过' if success else '失败'}: "
                f"score={prop.sandbox_score:.3f}, "
                f"{prop.sandbox_modules_before}→{prop.sandbox_modules_after} modules"
            )

            self._messages_append(Actor.MODEL,
                summary,
                message_type="result",
                metadata={"proposal_id": proposal_id, "action": "validate_done",
                         "success": success, "score": prop.sandbox_score},
            )

            if success:
                self._system_msg(f"提案 {prop.title} 沙盒验证通过，等待用户审查")

            return result

        except Exception as e:
            prop.status = ProposalStatus.FAILED
            prop.model_analysis = f"沙盒验证异常: {e}"
            self._messages_append(Actor.MODEL,
                f"❌ 沙盒验证异常: {e}",
                message_type="result",
                metadata={"proposal_id": proposal_id, "error": str(e)},
            )
            return None

    def model_execute(self, proposal_id: str) -> bool:
        """主模型执行已批准的提案——导出配置并替换"""
        prop = self._get_proposal(proposal_id)
        if prop is None:
            return False
        if prop.status != ProposalStatus.APPROVED:
            logger.warning("[WorkSpace] 提案 %s 未批准，不可执行", proposal_id)
            return False

        try:
            if ArchitectureEvolver is None:
                raise ImportError("ArchitectureEvolver 不可用")

            # 基于提案生成候选配置
            evolver = ArchitectureEvolver(population_size=4, top_k=2, max_generations=1)
            evolver.initialize()

            off = evolver.evolve_generation()
            best = evolver.best()

            if best:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                export_path = os.path.join(
                    self._export_dir, f"executed_{proposal_id}_{ts}.yaml"
                )
                evolver.export_best(export_path)
                prop.exported_config_path = export_path
                prop.status = ProposalStatus.EXECUTED
                prop.updated_at = time.time()

                self._messages_append(Actor.MODEL,
                    f"🚀 已执行提案: {prop.title} → {export_path}",
                    message_type="decision",
                    metadata={"proposal_id": proposal_id, "path": export_path},
                )
                self._system_msg(f"提案 {prop.title} 已执行，配置导出到 {export_path}")
                return True

        except Exception as e:
            logger.warning("[WorkSpace] 执行失败: %s", e)

        return False

    def model_self_check(self) -> List[str]:
        """主模型自检——检查当前架构的问题并产生建议"""
        suggestions: List[str] = []

        try:
            # 读取意识状态
            cstate = self._read_consciousness_state()

            if cstate:
                coherence = float(cstate.get("coherence", 0.5))
                entropy = float(cstate.get("entropy", 0.5))

                if coherence < 0.3:
                    suggestions.append(
                        f"⚠️ 相干性过低 ({coherence:.2f})，建议增加验证层模块"
                    )
                if entropy > 0.7:
                    suggestions.append(
                        f"⚠️ 熵过高 ({entropy:.2f})，建议精简冗余模块"
                    )

                # 检查每层模块数
                layers = self._get_architecture_layers()
                if layers:
                    for layer_def in layers:
                        mods = layer_def.get("modules", [])
                        if len(mods) > 20:
                            suggestions.append(
                                f"📊 {layer_def.get('name', '?')} 层模块过多 ({len(mods)})，建议拆分"
                            )
                        elif len(mods) < 2 and layer_def.get("id") != "execution":
                            suggestions.append(
                                f"📊 {layer_def.get('name', '?')} 层模块偏少 ({len(mods)})"
                            )

            if suggestions:
                content = "🔍 主模型自检报告:\n" + "\n".join(suggestions)
                self._messages_append(Actor.MODEL, content, message_type="system",
                                     metadata={"action": "self_check"})
        except Exception as e:
            logger.debug("[WorkSpace] 自检异常: %s", e)

        return suggestions

    # ══════════════════════════════════════════════════
    #  系统消息
    # ══════════════════════════════════════════════════

    def _system_msg(self, content: str):
        with self._lock:
            self._messages.append(WorkSpaceMessage(
                actor=Actor.SYSTEM, content=content,
                message_type="system",
            ))

    def _messages_append(self, actor: Actor, content: str,
                         message_type: str = "text",
                         metadata: Dict = None):
        with self._lock:
            self._messages.append(WorkSpaceMessage(
                actor=actor, content=content,
                message_type=message_type,
                metadata=metadata or {},
            ))

    # ══════════════════════════════════════════════════
    #  查询接口
    # ══════════════════════════════════════════════════

    def _get_proposal(self, pid: str) -> Optional[ArchitectureProposal]:
        return self._proposals.get(pid)

    def get_proposals_by_status(self, status: ProposalStatus) -> List[ArchitectureProposal]:
        return [p for p in self._proposals.values() if p.status == status]

    def get_recent_messages(self, n: int = 20) -> List[Dict]:
        msgs = self._messages[-n:]
        return [m.to_dict() for m in msgs]

    def get_proposal_summary(self) -> List[Dict]:
        return [p.to_dict() for p in self._proposals.values()]

    def get_pending_review(self) -> List[ArchitectureProposal]:
        """获取等待用户审查的提案列表"""
        return self.get_proposals_by_status(ProposalStatus.VALIDATED)

    # ══════════════════════════════════════════════════
    #  辅助方法
    # ══════════════════════════════════════════════════

    def _count_modules_in_layer(self, layer_id: str) -> int:
        layers = self._get_architecture_layers()
        for layer_def in layers:
            if layer_def.get("id") == layer_id:
                return len(layer_def.get("modules", []))
        return 0

    def _get_architecture_layers(self) -> List[Dict]:
        try:
            import yaml
            try:
                from common.L3_0_base.config.config_router import get_config_path
                from common.L1_0_definitions.constants.path_constants import CONFIG_DIR
                _cfg_path = get_config_path("layer5_engines", required=False)
                if not _cfg_path:
                    _cfg_path = str(CONFIG_DIR / "model" / "layers" / "layer5_engines.yaml")
            except Exception as e:
                logger.warning("_get_architecture_layers 执行失败: %s", e)
                _cfg_path = None
            with open(_cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            model = cfg.get("model", cfg)
            return model.get("layers", [])
        except Exception as e:
            logger.warning("_get_architecture_layers 执行失败: %s", e)
            return []

    def _estimate_risk(self, prop: ArchitectureProposal) -> str:
        """评估提案风险等级"""
        risk_score = 0

        # 核心层修改 = 高风险
        core_layers = {"cognition", "execution"}
        if prop.target_layer in core_layers:
            risk_score += 2

        # 有 suggested_changes = 结构化变更 = 风险可控
        if prop.suggested_changes:
            risk_score -= 1

        # 模块删除 = 高风险
        if "remove" in prop.description.lower():
            risk_score += 1

        if risk_score >= 2:
            return "高"
        elif risk_score >= 1:
            return "中"
        return "低"

    def _build_layer_test_config(self, prop: ArchitectureProposal) -> Dict:
        """基于提案构造层的测试配置"""
        layers = self._get_architecture_layers()
        for layer_def in layers:
            if layer_def.get("id") == prop.target_layer:
                return {"model": {"layers": [layer_def]}}
        return {"model": {"layers": []}}

    def _read_consciousness_state(self) -> Optional[Dict]:
        try:
            system = get_system()
            orch = getattr(system, "learn_orchestrator", None)
            if orch is None:
                return None
            consciousness = getattr(orch, "_consciousness", None)
            if consciousness and hasattr(consciousness, "get_consciousness_state"):
                return consciousness.get_consciousness_state()
        except Exception as e:
            logger.warning("_read_consciousness_state 执行失败: %s", e)
        return None

    def save_session(self, filename: str = None):
        """保存工作空间会话到文件"""
        filename = filename or f"workspace_session_{int(time.time())}.json"
        path = os.path.join(self._export_dir, filename)
        data = {
            "timestamp": datetime.now().isoformat(),
            "proposals": [p.to_dict() for p in self._proposals.values()],
            "message_count": len(self._messages),
            "recent_messages": self.get_recent_messages(50),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    def get_statistics(self) -> Dict[str, Any]:
        status_counts = {}
        for p in self._proposals.values():
            s = p.status.value
            status_counts[s] = status_counts.get(s, 0) + 1

        return {
            "proposals_total": len(self._proposals),
            "proposals_by_status": status_counts,
            "message_count": len(self._messages),
            "pending_review": len(self.get_pending_review()),
        }


__all__ = [
    "DualAgentWorkSpace", "ArchitectureProposal",
    "WorkSpaceMessage", "ProposalStatus", "Actor",
]
