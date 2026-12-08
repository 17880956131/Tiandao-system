# -*- coding: utf-8 -*-
"""许可证合规检查层 - License Compliance

在种子模型集成到天道系统前，自动检查许可证条款，
阻止不合规模型集成，记录合规信息确保衍生作品合法。

许可证知识库覆盖主流开源 AI 模型:
  - Apache 2.0: Qwen2.5, Mistral, BLOOM
  - MIT: Phi-3, DistilBERT
  - Llama Community: Llama 2/3
  - Gemma Terms: Gemma 2
  - OpenRAIL-M: Stable Diffusion 系列
  - CC BY-NC: 部分学术模型
  - 私有/闭源: GPT, Claude (禁止)

使用方式:
  from common.L2_0_tools.licensing.compliance import (
      LicenseCompliance, LicenseInfo, ComplianceResult
  )
  checker = LicenseCompliance()
  result = checker.verify("Qwen2.5-7B", "Apache-2.0", commercial_use=True)
  if result.allowed:
      weights = load_seed_model(...)
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
import json
import os

from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.licensing.knowledge_base import (
    LicenseType,
    UseScenario,
    RestrictionLevel,
    LicenseInfo,
    ComplianceResult,
    LICENSE_KNOWLEDGE_BASE,
    MODEL_LICENSE_MAP,
)


__all__ = [
    "LicenseType", "UseScenario", "RestrictionLevel",
    "LicenseInfo", "ComplianceResult",
    "LicenseCompliance",
]


import logging
_logger = logging.getLogger(__name__)
class LicenseCompliance(ToolBase):
    """许可证合规检查器

    在种子模型集成前验证许可证，确保:
      1. 许可证条款符合使用场景
      2. 衍生作品遵守原始许可
      3. 必要归属信息完整记录
      4. 禁止的模型直接拒绝
    """

    def __init__(self):
        super().__init__()
        self._knowledge_base: Dict[str, LicenseInfo] = dict(LICENSE_KNOWLEDGE_BASE)
        self._model_map: Dict[str, Tuple[str, str]] = dict(MODEL_LICENSE_MAP)
        self._check_count = 0
        self._block_count = 0
        self._warning_log: List[Dict[str, Any]] = []

    def add_license(self, name: str, info: LicenseInfo):
        """注册新许可证类型"""
        self._knowledge_base[name] = info

    def add_model_map(self, model_name: str, license_type: str, attribution: str):
        """注册模型到许可证的映射"""
        self._model_map[model_name] = (license_type, attribution)

    def detect_license(self, model_name: str,
                       explicit_license: str = "") -> Optional[LicenseInfo]:
        """检测模型对应的许可证信息

        Args:
            model_name: 模型名称（如 "Qwen2.5-7B"）
            explicit_license: 显式指定的许可证名称

        Returns:
            LicenseInfo 或 None（如果完全未知）
        """
        if explicit_license and explicit_license in self._knowledge_base:
            return self._knowledge_base[explicit_license]

        for prefix in sorted(self._model_map.keys(), key=len, reverse=True):
            if model_name.lower().startswith(prefix.lower()):
                lic_type, _ = self._model_map[prefix]
                if lic_type in self._knowledge_base:
                    return self._knowledge_base[lic_type]

        for lic_name in self._knowledge_base:
            if lic_name.lower() in explicit_license.lower() or \
               lic_name.lower() in model_name.lower():
                return self._knowledge_base[lic_name]

        return None

    def get_model_attribution(self, model_name: str) -> str:
        """获取模型归属信息"""
        for prefix in sorted(self._model_map.keys(), key=len, reverse=True):
            if model_name.lower().startswith(prefix.lower()):
                _, attr = self._model_map[prefix]
                return attr
        return ""

    def verify(self, model_name: str, license_type: str = "",
               attribution: str = "", commercial_use: bool = False,
               derivative_release: bool = False,
               service_as_api: bool = False,
               user_count_millions: int = 0) -> ComplianceResult:
        """执行合规检查

        Args:
            model_name: 模型名称
            license_type: 许可证类型（显式指定则跳过自动检测）
            attribution: 归属信息
            commercial_use: 是否用于商业用途
            derivative_release: 是否会发布衍生作品
            service_as_api: 是否以 API 形式提供服务
            user_count_millions: 月活用户数（百万）

        Returns:
            ComplianceResult
        """
        self._check_count += 1
        lic_info = self.detect_license(model_name, license_type)

        if lic_info is None:
            result = ComplianceResult(
                model_id=model_name,
                allowed=False,
                license_info=LicenseInfo(
                    license_type=LicenseType.UNKNOWN,
                    restriction_level=RestrictionLevel.PROHIBITED,
                    commercial_use_allowed=False,
                    derivative_works_allowed=False,
                ),
                scenarios_checked=[],
                blocked_scenarios=[UseScenario.COMMERCIAL],
                required_actions=["确认模型许可证类型"],
                warnings=["无法识别模型许可证，默认拒绝商业使用"],
                severity="warning",
            )
            self._block_count += 1
            self._warning_log.append({
                "model": model_name, "reason": "unknown_license",
                "timestamp": __import__('time').time(),
            })
            return result

        if not attribution:
            attribution = self.get_model_attribution(model_name)

        lic_info.attribution_text = attribution

        scenarios = list(UseScenario)
        if commercial_use:
            scenarios.append(UseScenario.COMMERCIAL)
        if derivative_release:
            scenarios.append(UseScenario.DERIVATIVE_RELEASE)
        if service_as_api:
            scenarios.append(UseScenario.SERVICE_AS_API)

        blocked = []
        required = []
        warnings = []

        if lic_info.restriction_level == RestrictionLevel.PROHIBITED:
            blocked.append(UseScenario.COMMERCIAL)
            required.append("此模型许可证禁止所有使用")

        if commercial_use and not lic_info.commercial_use_allowed:
            blocked.append(UseScenario.COMMERCIAL)
            required.append(f"{lic_info.license_type.value} 禁止商业用途")

        if derivative_release and not lic_info.derivative_works_allowed:
            blocked.append(UseScenario.DERIVATIVE_RELEASE)
            required.append(f"{lic_info.license_type.value} 禁止发布衍生作品")

        if service_as_api and not lic_info.service_as_api_allowed:
            blocked.append(UseScenario.SERVICE_AS_API)
            required.append(f"{lic_info.license_type.value} 禁止以 API 形式提供服务")

        if lic_info.requires_attribution:
            if attribution:
                required.append(
                    f"需保留原始归属声明: {attribution} ({lic_info.license_type.value})")
            else:
                warnings.append("缺少归属信息，请提供原始作者/组织名称")

        if lic_info.requires_share_alike and derivative_release:
            required.append(f"衍生作品必须以 {lic_info.license_type.value} 发布")
            warnings.append("Share-Alike 条款要求衍生作品使用相同许可证")

        if lic_info.requires_model_card:
            required.append("衍生作品需附带模型卡 (Model Card)")

        if lic_info.license_type in (LicenseType.LLAMA2, LicenseType.LLAMA3):
            if user_count_millions > 700:
                blocked.append(UseScenario.COMMERCIAL)
                required.append("月活超过 7 亿需 Meta 额外授权")
            warnings.append("禁止用此模型输出训练竞品 LLM")

        if lic_info.license_type == LicenseType.GEMMA:
            warnings.extend(lic_info.prohibited_uses[:3])

        allowed = len(blocked) == 0

        if not allowed:
            self._block_count += 1

        return ComplianceResult(
            model_id=model_name,
            allowed=allowed,
            license_info=lic_info,
            scenarios_checked=scenarios,
            blocked_scenarios=blocked,
            required_actions=required,
            attribution_required=lic_info.requires_attribution,
            attribution_text=f"{attribution} ({lic_info.license_type.value})" if attribution else lic_info.attribution_text,
            warnings=warnings,
            severity="error" if blocked else ("warning" if warnings else "info"),
        )

    def can_integrate(self, model_name: str, license_type: str = "",
                      commercial_use: bool = False) -> Tuple[bool, str]:
        """快速检查是否可以集成为种子模型

        Returns:
            (是否允许, 原因描述)
        """
        result = self.verify(
            model_name, license_type, commercial_use=commercial_use)
        if result.allowed:
            return True, "通过合规检查"
        return False, "; ".join(result.required_actions)

    def generate_attribution_file(self, model_name: str,
                                  license_type: str = "",
                                  attribution: str = "",
                                  output_dir: str = "") -> str:
        """生成归属声明文件 (ATTRIBUTION.md / NOTICE)

        Returns:
            生成的文件路径
        """
        lic_info = self.detect_license(model_name, license_type)
        if lic_info is None:
            lic_info = LicenseInfo(
                license_type=LicenseType.UNKNOWN, restriction_level=RestrictionLevel.NONE)

        if not attribution:
            attribution = self.get_model_attribution(model_name)

        lines = [
            "# 种子模型归属声明",
            "",
            f"## 原始模型",
            f"- 模型名称: {model_name}",
            f"- 原始作者/组织: {attribution or '未知'}",
            f"- 许可证: {lic_info.license_type.value}",
        ]

        if lic_info.license_url:
            lines.append(f"- 许可证原文: {lic_info.license_url}")

        if lic_info.use_restrictions:
            lines.append("")
            lines.append("## 使用限制")
            for r in lic_info.use_restrictions:
                lines.append(f"- {r}")

        if lic_info.prohibited_uses:
            lines.append("")
            lines.append("## 禁止用途")
            for p in lic_info.prohibited_uses:
                lines.append(f"- {p}")

        lines.extend([
            "",
            "## 衍生作品",
            f"此模型由天道系统 (Tiandao System) 基于 {model_name} 的权重进行持续训练和演化。",
            f"原始模型的所有许可证条款和归属要求对衍生作品仍然有效。",
        ])

        if lic_info.requires_attribution:
            lines.append("")
            lines.append(
                f"**归属声明**: This product includes software developed by {attribution}.")

        file_path = os.path.join(output_dir or ".", "ATTRIBUTION.md")
        try:
            os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
        except OSError as e:
            _logger.debug("generate_attribution_file 操作失败: %s", e)

        return file_path

    def get_stats(self) -> Dict[str, Any]:
        return {
            "checks_performed": self._check_count,
            "models_blocked": self._block_count,
            "known_licenses": len(self._knowledge_base),
            "known_models": len(self._model_map),
            "recent_warnings": self._warning_log[-5:],
        }
