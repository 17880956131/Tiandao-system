# -*- coding: utf-8 -*-
"""第三方权重审计与侵权风险评估 — Third-Party Weight Audit

[2026-07-31 新增] 补齐 licensing 模块的审计缺口

核心功能:
  1. 审计种子权重文件的许可证合规性
  2. 检查 Apache-2.0 法定义务（归属声明/NOTICE 文件/专利条款）
  3. 评估商用风险等级（low/medium/high）
  4. 生成商用决策（approved/rejected/conditional）
  5. 生成归属声明模板（用于项目发布物）
  6. 持久化审计记录到 data/audit/seed_weights_audit.json

设计原则:
  - 复用现有 licensing/knowledge_base.py 的 MODEL_LICENSE_MAP
  - 复用现有 licensing/compliance.py 的 LicenseChecker
  - 不重造许可证知识库，只补齐审计+风险+决策层

使用方式:
  auditor = ThirdPartyAuditor()
  report = auditor.audit_seed_weight(
      weight_path="data/seeds/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
      model_name="Qwen2.5-0.5B-Instruct",
  )
  print(report.risk_level)        # "medium"
  print(report.decision)          # "conditional"
  print(report.risk_factors)      # ["NOTICE 文件缺失", ...]
"""

from __future__ import annotations

import json
import os
import time
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple

_logger = logging.getLogger(__name__)


@dataclass
class AuditReport:
    """审计报告"""
    weight_path: str = ""
    model_name: str = ""
    audit_time: str = ""
    auditor: str = "automated"

    # 许可证信息
    license_type: str = ""
    attribution: str = ""
    license_url: str = ""
    commercial_use_allowed: bool = False

    # Apache-2.0 法定义务检查
    attribution_required: bool = False
    notice_file_required: bool = False
    notice_file_present: bool = False
    patent_clause_applicable: bool = False

    # 风险评估
    risk_level: str = "unknown"  # low/medium/high/unknown
    risk_factors: List[str] = field(default_factory=list)

    # 商用决策
    decision: str = "pending"  # approved/rejected/conditional/pending
    decision_reason: str = ""

    # 元数据
    file_size_mb: float = 0.0
    file_exists: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ThirdPartyAuditor:
    """第三方权重审计与侵权风险评估"""

    def __init__(self, storage_dir: str = ""):
        if not storage_dir:
            base = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            # 从 src/common/L2_0_tools/licensing/ 回到项目根目录
            # __file__ = .../licensing/third_party_audit.py
            # 向上 4 层到项目根目录
            project_root = os.path.abspath(os.path.join(base, "..", "..", "..", ".."))
            storage_dir = os.path.join(project_root, "data", "audit")
        self._storage_dir = os.path.abspath(storage_dir)
        os.makedirs(self._storage_dir, exist_ok=True)
        self._db_path = os.path.join(self._storage_dir, "seed_weights_audit.json")

    def audit_seed_weight(self, weight_path: str, model_name: str,
                           use_case: str = "commercial") -> AuditReport:
        """审计单个种子权重

        Args:
            weight_path: 权重文件路径
            model_name: 模型名（需匹配 knowledge_base.MODEL_LICENSE_MAP）
            use_case: 使用场景（"commercial"=商用 / "research"=研究 / "internal"=内部）

        Returns:
            AuditReport 审计报告
        """
        report = AuditReport(
            weight_path=weight_path,
            model_name=model_name,
            audit_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )

        # 1. 检查文件存在性
        if not os.path.exists(weight_path):
            report.file_exists = False
            report.risk_level = "high"
            report.risk_factors.append(f"权重文件不存在: {weight_path}")
            report.decision = "rejected"
            report.decision_reason = "文件不存在，无法审计"
            self._save_report(report)
            return report

        report.file_exists = True
        report.file_size_mb = round(os.path.getsize(weight_path) / (1024 * 1024), 2)

        # 2. 查询许可证信息（复用 knowledge_base）
        license_info = self._lookup_license(model_name)
        if license_info is None:
            report.risk_level = "high"
            report.risk_factors.append(f"许可证知识库中未登记模型: {model_name}")
            report.decision = "rejected"
            report.decision_reason = "未知许可证，无法评估商用合规性"
            self._save_report(report)
            return report

        report.license_type = license_info.get("license_type", "")
        report.attribution = license_info.get("attribution", "")
        report.license_url = license_info.get("license_url", "")
        report.commercial_use_allowed = license_info.get("commercial_use_allowed", False)
        report.attribution_required = license_info.get("requires_attribution", False)
        report.notice_file_required = license_info.get("requires_notice", False)
        report.patent_clause_applicable = (report.license_type == "Apache-2.0")

        # 3. 检查 NOTICE 文件（Apache-2.0 法定义务）
        if report.notice_file_required:
            report.notice_file_present = self._check_notice_file(weight_path)
            if not report.notice_file_present:
                report.risk_factors.append("NOTICE 文件缺失（Apache-2.0 法定义务）")

        # 4. 评估风险等级
        report.risk_level = self._assess_risk(report, use_case)

        # 5. 生成商用决策
        report.decision, report.decision_reason = self._make_decision(report, use_case)

        self._save_report(report)
        _logger.info(
            "审计完成: %s license=%s risk=%s decision=%s",
            model_name, report.license_type, report.risk_level, report.decision,
        )
        return report

    def _lookup_license(self, model_name: str) -> Optional[Dict[str, Any]]:
        """查询许可证信息（复用 knowledge_base）

        Returns:
            许可证信息字典，未找到返回 None
        """
        try:
            from common.L2_0_tools.licensing.knowledge_base import (
                MODEL_LICENSE_MAP, LICENSES,
            )
            if model_name not in MODEL_LICENSE_MAP:
                return None
            license_type, attribution = MODEL_LICENSE_MAP[model_name]
            lic = LICENSES.get(license_type)
            if lic is None:
                return {
                    "license_type": license_type,
                    "attribution": attribution,
                    "license_url": "",
                    "commercial_use_allowed": False,
                    "requires_attribution": True,
                    "requires_notice": False,
                }
            return {
                "license_type": license_type,
                "attribution": attribution,
                "license_url": getattr(lic, "license_url", ""),
                "commercial_use_allowed": getattr(lic, "commercial_use_allowed", False),
                "requires_attribution": getattr(lic, "requires_attribution", False),
                "requires_notice": getattr(lic, "requires_share_alike", False) or
                                    (license_type == "Apache-2.0"),
            }
        except ImportError as e:
            _logger.warning("无法导入 licensing.knowledge_base: %s", e)
            return None

    def _check_notice_file(self, weight_path: str) -> bool:
        """检查 NOTICE 文件是否存在

        Apache-2.0 要求：若原项目有 NOTICE 文件，衍生项目必须包含。
        检查策略：在权重文件同目录及上级目录查找 NOTICE/NOTICE.txt
        """
        weight_dir = os.path.dirname(os.path.abspath(weight_path))
        notice_candidates = ["NOTICE", "NOTICE.txt", "NOTICE.md", "NOTICE-Markdown"]
        # 检查同目录和向上两级
        for level in range(3):
            check_dir = weight_dir
            for _ in range(level):
                check_dir = os.path.dirname(check_dir)
            for notice_name in notice_candidates:
                if os.path.exists(os.path.join(check_dir, notice_name)):
                    return True
        return False

    def _assess_risk(self, report: AuditReport, use_case: str) -> str:
        """评估风险等级"""
        risk_factors = report.risk_factors

        if not report.commercial_use_allowed and use_case == "commercial":
            risk_factors.append(f"许可证 {report.license_type} 不允许商用")
            return "high"

        if use_case == "commercial":
            if report.attribution_required and not report.notice_file_present and report.notice_file_required:
                # 商用且需要 NOTICE 但缺失
                return "medium"
            if report.patent_clause_applicable:
                # Apache-2.0 有专利条款，需声明
                risk_factors.append("需在发布物声明 Apache-2.0 专利反诉条款")
            return "low" if not risk_factors else "medium"

        # 研究/内部使用风险较低
        return "low"

    def _make_decision(self, report: AuditReport, use_case: str) -> Tuple[str, str]:
        """生成商用决策"""
        if report.risk_level == "high":
            return "rejected", f"高风险：{'；'.join(report.risk_factors)}"

        if use_case == "commercial" and not report.commercial_use_allowed:
            return "rejected", f"许可证 {report.license_type} 不允许商用"

        if use_case == "commercial" and report.risk_level == "medium":
            conditions = []
            if report.attribution_required:
                conditions.append("需保留归属声明")
            if report.notice_file_required and not report.notice_file_present:
                conditions.append("需补齐 NOTICE 文件")
            if report.patent_clause_applicable:
                conditions.append("需声明专利反诉条款")
            return "conditional", "商用需满足条件：" + "；".join(conditions)

        return "approved", f"风险等级 {report.risk_level}，符合 {use_case} 使用场景"

    def _save_report(self, report: AuditReport):
        """持久化审计记录"""
        try:
            data = {"audits": []}
            if os.path.exists(self._db_path):
                with open(self._db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

            # 更新或追加
            audits = data.get("audits", [])
            updated = False
            for i, a in enumerate(audits):
                if a.get("weight_path") == report.weight_path and a.get("model_name") == report.model_name:
                    audits[i] = report.to_dict()
                    updated = True
                    break
            if not updated:
                audits.append(report.to_dict())
            data["audits"] = audits
            data["updated_at"] = time.time()

            with open(self._db_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except IOError as e:
            _logger.warning("审计记录保存失败: %s", e)

    def generate_attribution_notice(self, audited_models: Optional[List[str]] = None) -> str:
        """生成归属声明（用于项目发布物）

        Args:
            audited_models: 需要包含的模型名列表，None 表示全部已审计模型

        Returns:
            归属声明文本
        """
        try:
            from common.L2_0_tools.licensing.knowledge_base import MODEL_LICENSE_MAP
        except ImportError:
            return "# 归属声明\n\n（无法加载许可证知识库）\n"

        if not os.path.exists(self._db_path):
            return "# 归属声明\n\n（无审计记录）\n"

        with open(self._db_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        audits = data.get("audits", [])

        if audited_models:
            audits = [a for a in audits if a.get("model_name") in audited_models]

        lines = [
            "# 归属声明 (Attribution Notice)",
            "# 本文件由天道系统 ThirdPartyAuditor 自动生成",
            f"# 生成时间: {time.strftime('%Y-%m-%dT%H:%M:%S')}",
            "",
            "本项目使用了以下第三方预训练权重，在此声明归属：",
            "",
        ]
        for a in audits:
            lines.append(f"## {a.get('model_name', '')}")
            lines.append(f"- 许可证: {a.get('license_type', '')}")
            lines.append(f"- 归属: {a.get('attribution', '')}")
            lines.append(f"- 许可证 URL: {a.get('license_url', '')}")
            lines.append(f"- 文件: {a.get('weight_path', '')}")
            lines.append(f"- 商用允许: {'是' if a.get('commercial_use_allowed') else '否'}")
            lines.append("")

        lines.append("## Apache-2.0 专利反诉条款")
        lines.append("根据 Apache-2.0 许可证第 3 条，若您对上述任何一方发起专利诉讼，")
        lines.append("您将自动丧失本许可证授予的权利。")
        lines.append("")
        return "\n".join(lines)

    def list_audits(self) -> List[Dict[str, Any]]:
        """列出所有审计记录"""
        if not os.path.exists(self._db_path):
            return []
        try:
            with open(self._db_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("audits", [])
        except (json.JSONDecodeError, IOError):
            return []
