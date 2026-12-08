"""Extractor — 实体关系提取器

[2026-07-31 阶段6] 架构-品牌分离:
  从品牌层动态加载,不硬编码 systems.tianshu。
  品牌路径由 brand_config.yaml 的 KnowledgeEngine 决定。
"""

import importlib
import logging

from common.L1_0_definitions.brand import get_c4_brand_path

logger = logging.getLogger(__name__)


def _load_extractor_cls():
    path = get_c4_brand_path("KnowledgeEngine")
    if not path:
        logger.warning("KnowledgeEngine brand_path 未配置")
        return None
    try:
        mod = importlib.import_module(f"{path}.extractor")
        return getattr(mod, "EntityRelationExtractor", None)
    except ImportError:
        logger.warning("KnowledgeEngine extractor not available at %s", path)
        return None


Extractor = _load_extractor_cls()
