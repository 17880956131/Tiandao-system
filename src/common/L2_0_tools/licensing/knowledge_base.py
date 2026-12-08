# -*- coding: utf-8 -*-
"""许可证知识库数据 - License Knowledge Base

包含许可证类型定义、数据类和模型-许可证映射表。
由 license_compliance.py 导入使用。
"""

from __future__ import annotations

from typing import Dict, Any, List, Tuple
from dataclasses import dataclass, field
from enum import Enum


class LicenseType(Enum):
    """许可证类型枚举"""
    APACHE_2 = "Apache-2.0"
    MIT = "MIT"
    BSD_3 = "BSD-3-Clause"
    LLAMA2 = "Llama-2-Community"
    LLAMA3 = "Llama-3-Community"
    GEMMA = "Gemma-Terms"
    OPENRAIL_M = "OpenRAIL-M"
    CC_BY_4 = "CC-BY-4.0"
    CC_BY_NC_4 = "CC-BY-NC-4.0"
    CC_BY_SA_4 = "CC-BY-SA-4.0"
    GPL_3 = "GPL-3.0"
    CUSTOM = "Custom"
    RESTRICTED = "Restricted"
    UNKNOWN = "Unknown"


class UseScenario(Enum):
    """使用场景"""
    RESEARCH = "research"
    NON_COMMERCIAL = "non_commercial"
    COMMERCIAL = "commercial"
    DISTRIBUTION = "distribution"
    DERIVATIVE_RELEASE = "derivative_release"
    SERVICE_AS_API = "service_as_api"


class RestrictionLevel(Enum):
    """限制级别"""
    NONE = "none"
    ATTRIBUTION_ONLY = "attribution_only"
    RESTRICTED_USES = "restricted_uses"
    NON_COMMERCIAL = "non_commercial"
    SHARE_ALIKE = "share_alike"
    NO_DERIVATIVES = "no_derivatives"
    PROHIBITED = "prohibited"


@dataclass
class LicenseInfo:
    """许可证完整信息"""
    license_type: LicenseType = LicenseType.UNKNOWN
    restriction_level: RestrictionLevel = RestrictionLevel.NONE
    commercial_use_allowed: bool = True
    derivative_works_allowed: bool = True
    distribution_allowed: bool = True
    service_as_api_allowed: bool = True
    requires_attribution: bool = False
    requires_share_alike: bool = False
    requires_model_card: bool = False
    attribution_text: str = ""
    license_url: str = ""
    use_restrictions: List[str] = field(default_factory=list)
    prohibited_uses: List[str] = field(default_factory=list)
    special_conditions: List[str] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class ComplianceResult:
    """合规检查结果"""
    model_id: str
    allowed: bool
    license_info: LicenseInfo
    scenarios_checked: List[UseScenario]
    blocked_scenarios: List[UseScenario] = field(default_factory=list)
    required_actions: List[str] = field(default_factory=list)
    attribution_required: bool = False
    attribution_text: str = ""
    warnings: List[str] = field(default_factory=list)
    severity: str = "info"


LICENSE_KNOWLEDGE_BASE: Dict[str, LicenseInfo] = {
    "Apache-2.0": LicenseInfo(
        license_type=LicenseType.APACHE_2,
        restriction_level=RestrictionLevel.ATTRIBUTION_ONLY,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="Apache License, Version 2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        use_restrictions=[],
        prohibited_uses=[],
    ),
    "MIT": LicenseInfo(
        license_type=LicenseType.MIT,
        restriction_level=RestrictionLevel.ATTRIBUTION_ONLY,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="MIT License",
        license_url="https://opensource.org/licenses/MIT",
        use_restrictions=[],
        prohibited_uses=[],
    ),
    "BSD-3-Clause": LicenseInfo(
        license_type=LicenseType.BSD_3,
        restriction_level=RestrictionLevel.ATTRIBUTION_ONLY,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="BSD 3-Clause License",
        license_url="https://opensource.org/licenses/BSD-3-Clause",
        use_restrictions=[],
        prohibited_uses=[],
    ),
    "Llama-2-Community": LicenseInfo(
        license_type=LicenseType.LLAMA2,
        restriction_level=RestrictionLevel.RESTRICTED_USES,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="Llama 2 Community License, Meta Platforms, Inc.",
        license_url="https://ai.meta.com/llama/license/",
        use_restrictions=[
            "月活用户超过 7 亿时需要额外授权",
            "不得用 Llama 输出训练竞品 LLM",
            "衍生模型必须声明基于 Llama",
        ],
        prohibited_uses=[
            "以 Llama 名义发布（必须重命名）",
            "违反适用法律的使用",
        ],
    ),
    "Llama-3-Community": LicenseInfo(
        license_type=LicenseType.LLAMA3,
        restriction_level=RestrictionLevel.RESTRICTED_USES,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="Llama 3 Community License, Meta Platforms, Inc.",
        license_url="https://llama.meta.com/llama3/license/",
        use_restrictions=[
            "月活用户超过 7 亿时需要额外授权",
            "不得用 Llama 输出训练竞品 LLM",
            "衍生模型必须声明基于 Llama",
            "必须在其名称开头包含 'Llama' 用以标识来源",
        ],
        prohibited_uses=[
            "以 Llama 名义发布（必须包含命名要求）",
            "违反适用法律和 Meta 可接受使用政策",
        ],
    ),
    "Gemma-Terms": LicenseInfo(
        license_type=LicenseType.GEMMA,
        restriction_level=RestrictionLevel.RESTRICTED_USES,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="Gemma Terms of Use, Google LLC",
        license_url="https://ai.google.dev/gemma/terms",
        use_restrictions=[
            "必须遵守 Google 禁止使用政策",
            "衍生模型需在显著位置标注基于 Gemma",
        ],
        prohibited_uses=[
            "生成有害内容（仇恨、暴力、色情）",
            "生成用于欺骗或诈骗的内容",
            "医疗诊断或临床决策",
            "高风险自动化决策（如信贷、就业）",
        ],
    ),
    "OpenRAIL-M": LicenseInfo(
        license_type=LicenseType.OPENRAIL_M,
        restriction_level=RestrictionLevel.RESTRICTED_USES,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=True,
        attribution_text="OpenRAIL-M License",
        license_url="https://www.licenses.ai/blog/2022/8/26/bigscience-open-rail-m-license",
        use_restrictions=[
            "不得用于违反法律法规的用途",
            "不得用于歧视、骚扰、伤害他人",
            "衍生模型必须附加相同的使用限制",
            "必须提供模型卡 (Model Card)",
        ],
        prohibited_uses=[
            "监控或分析受保护特征（种族、宗教等）",
            "全自动执法或刑事司法决策",
            "生成已知是虚假的医疗信息",
            "未经授权的生物特征识别",
        ],
    ),
    "CC-BY-4.0": LicenseInfo(
        license_type=LicenseType.CC_BY_4,
        restriction_level=RestrictionLevel.ATTRIBUTION_ONLY,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        use_restrictions=[],
        prohibited_uses=[],
    ),
    "CC-BY-NC-4.0": LicenseInfo(
        license_type=LicenseType.CC_BY_NC_4,
        restriction_level=RestrictionLevel.NON_COMMERCIAL,
        commercial_use_allowed=False,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=False,
        requires_attribution=True,
        requires_share_alike=False,
        requires_model_card=False,
        attribution_text="CC-BY-NC-4.0",
        license_url="https://creativecommons.org/licenses/by-nc/4.0/",
        use_restrictions=["禁止商业用途"],
        prohibited_uses=["商业用途", "商业服务提供"],
    ),
    "CC-BY-SA-4.0": LicenseInfo(
        license_type=LicenseType.CC_BY_SA_4,
        restriction_level=RestrictionLevel.SHARE_ALIKE,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=True,
        requires_model_card=False,
        attribution_text="CC-BY-SA-4.0",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        use_restrictions=["衍生作品必须以相同许可证发布"],
        prohibited_uses=[],
    ),
    "GPL-3.0": LicenseInfo(
        license_type=LicenseType.GPL_3,
        restriction_level=RestrictionLevel.SHARE_ALIKE,
        commercial_use_allowed=True,
        derivative_works_allowed=True,
        distribution_allowed=True,
        service_as_api_allowed=True,
        requires_attribution=True,
        requires_share_alike=True,
        requires_model_card=False,
        attribution_text="GPL-3.0",
        license_url="https://www.gnu.org/licenses/gpl-3.0.html",
        use_restrictions=["衍生作品必须以 GPL-3.0 发布", "需提供完整源代码"],
        prohibited_uses=[],
    ),
}

MODEL_LICENSE_MAP: Dict[str, Tuple[str, str]] = {
    "Qwen2.5-0.5B": ("Apache-2.0", "Qwen Team, Alibaba Cloud"),
    "Qwen2.5-1.5B": ("Apache-2.0", "Qwen Team, Alibaba Cloud"),
    "Qwen2.5-7B": ("Apache-2.0", "Qwen Team, Alibaba Cloud"),
    "Qwen2.5-14B": ("Apache-2.0", "Qwen Team, Alibaba Cloud"),
    "Qwen2.5-32B": ("Apache-2.0", "Qwen Team, Alibaba Cloud"),
    "Qwen2.5-72B": ("Apache-2.0", "Qwen Team, Alibaba Cloud"),
    "Mistral-7B-v0.1": ("Apache-2.0", "Mistral AI"),
    "Mistral-7B-v0.3": ("Apache-2.0", "Mistral AI"),
    "Mistral-7B-Instruct-v0.3": ("Apache-2.0", "Mistral AI"),
    "Phi-3-mini": ("MIT", "Microsoft Research"),
    "Phi-3-small": ("MIT", "Microsoft Research"),
    "Phi-3-medium": ("MIT", "Microsoft Research"),
    "BLOOM-560M": ("OpenRAIL-M", "BigScience Workshop"),
    "BLOOM-1B7": ("OpenRAIL-M", "BigScience Workshop"),
    "BLOOM-7B1": ("OpenRAIL-M", "BigScience Workshop"),
    "Llama-2-7B": ("Llama-2-Community", "Meta Platforms, Inc."),
    "Llama-2-13B": ("Llama-2-Community", "Meta Platforms, Inc."),
    "Llama-2-70B": ("Llama-2-Community", "Meta Platforms, Inc."),
    "Llama-3-8B": ("Llama-3-Community", "Meta Platforms, Inc."),
    "Llama-3-70B": ("Llama-3-Community", "Meta Platforms, Inc."),
    "Gemma-2-2B": ("Gemma-Terms", "Google LLC"),
    "Gemma-2-9B": ("Gemma-Terms", "Google LLC"),
    "Gemma-2-27B": ("Gemma-Terms", "Google LLC"),
    "Gemma-7B": ("Gemma-Terms", "Google LLC"),
    "DistilBERT": ("Apache-2.0", "Hugging Face"),
    "BERT-base": ("Apache-2.0", "Google Research"),
    "T5-small": ("Apache-2.0", "Google Research"),
    "T5-base": ("Apache-2.0", "Google Research"),
}
