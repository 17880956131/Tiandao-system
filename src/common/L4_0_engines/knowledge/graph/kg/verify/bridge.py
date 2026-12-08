r"""知识图谱验证集成器 — A类接线型（配置驱动降解后）

接线模式: 融合接线
保留原因: KG验证集成将知识图谱数据注入三线验证，含事实构建/矛盾检测/训练信号编码

A类降解记录：
  - 2026-07-15: 标记为接线型保留
  - 2026-07-16: A5降解 — 矛盾检测模式下沉至 integration_metadata.yaml
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import json
import logging
from common.L1_0_definitions.brand import get_logger
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from common.L3_0_base.base.config_loader import BaseConfigLoader

_logger = get_logger("kg_verify_bridge")

KG_FILE = path_canon.canonicalize("data/knowledge/ownthink_kg.json")


def _resolve_config_path(name: str, fallback: str) -> str:
    """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        _logger.debug("_resolve_config_path 执行失败: %s", e)
    return fallback


def _load_kg_verify_config() -> Dict[str, Any]:
    """从 integration_metadata.yaml 加载 KG验证桥接配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/common/L4_0_engines/knowledge/graph/kg/verify → 项目根目录 = 7 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../../../../../../"))
    config_path = _resolve_config_path(
        "model_wiring_integration_metadata",
        os.path.join(project_root, "configs", "model", "wiring", "integration_metadata.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_section("kg_verify_bridge")


def build_facts_dict(triples: list) -> Dict[str, Dict[str, List[str]]]:
    """
    (subject, predicate, object) → KG_KNOWN_FACTS 格式
    例: 北京-中文名-北京  → {"北京": {"中文名": ["北京"]}}
    """
    facts: Dict[str, Dict[str, List[str]]] = {}
    for t in triples:
        s = (t.get("subject") or "").split("[")[0].strip()
        p = t.get("predicate") or ""
        o = str(t.get("object") or "")
        if not s or not p or not o:
            continue
        if s not in facts:
            facts[s] = {}
        if p not in facts[s]:
            facts[s][p] = []
        if o not in facts[s][p]:
            facts[s][p].append(o)
    return facts


def build_contradiction_patterns(facts: dict) -> list:
    patterns = []
    for entity, attrs in facts.items():
        if "颜色" in attrs:
            correct = "/".join(attrs["颜色"][:3])
            for wrong in ["蓝色", "紫色", "黑色", "透明"]:
                if wrong not in str(attrs["颜色"]):
                    patterns.append((entity, "颜色", wrong, correct))
                    break

    cfg = _load_kg_verify_config()
    for pattern_list in cfg.get("contradiction_patterns", []):
        for p in pattern_list:
            patterns.append((
                p.get("entity", ""),
                p.get("attribute", ""),
                p.get("wrong_value", ""),
                p.get("correct_value", ""),
            ))
    return patterns


def _kg_file_path() -> str:
    """解析 KG 数据文件绝对路径 — 以项目根为基准(优先 path_canon)"""
    try:
        from common.L2_0_tools.path.canon import PathCanon
        return str(PathCanon().project_root / KG_FILE)
    except Exception as e:
        _logger.warning("_kg_file_path 执行失败: %s", e)
        here = os.path.abspath(__file__)
        root = here
        for _ in range(6):
            root = os.path.dirname(root)
        return os.path.join(root, KG_FILE)


def load_ownthink_triples() -> list:
    path = _kg_file_path()
    if not os.path.exists(path):
        _logger.warning("KG文件不存在: %s", path)
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("triples", [])


def integrate_kg_to_verify(orch=None) -> dict:
    """将 KG 数据注入三线验证的各条线"""
    result = {"facts_entities": 0, "contradiction_rules": 0,
              "training_signals": 0}

    triples = load_ownthink_triples()
    if not triples:
        _logger.warning("无 OwnThink KG 数据, 跳过")
        return result

    _logger.info("KG验证集成: 加载 %d 条三元组", len(triples))

    # ── 1. 注入 FactConsistencyChecker (输出校验线) ──
    facts = build_facts_dict(triples)
    result["facts_entities"] = len(facts)
    _logger.info("  ✅ FactConsistencyChecker: %d 实体→属性映射", len(facts))

    try:
        from common.L4_0_engines.infra.validation.output_validator import (
            FactConsistencyChecker,
            KG_KNOWN_FACTS
        )
        KG_KNOWN_FACTS.update(facts)

        # 动态扩展矛盾检测模式
        patterns = build_contradiction_patterns(facts)
        for p in patterns:
            if p not in FactConsistencyChecker.CONTRADICTION_PATTERNS:
                FactConsistencyChecker.CONTRADICTION_PATTERNS.append(p)
        result["contradiction_rules"] = len(patterns)
        _logger.info("  ✅ 矛盾检测规则: %d 条", len(patterns))
    except Exception as e:
        _logger.debug("FactConsistencyChecker 注入跳过: %s", e)

    # ── 2. 注入 KnowledgeGraphEncoder (三线验证线2) ──
    try:
        from common.L4_1_models.cognitive.triple.line.verification import KnowledgeGraphEncoder
        _build_encoder_embedding_table(facts, triples)
        _logger.info("  ✅ KnowledgeGraphEncoder: 概念向量就绪")
    except Exception as e:
        _logger.debug("KnowledgeGraphEncoder 注入跳过: %s", e)

    # ── 3. 注入训练信号 (LearnOrchestrator._phase_inject) ──
    signals = _build_training_signals(triples)
    result["training_signals"] = len(signals)
    _logger.info("  ✅ 训练信号: %d 条 ready", len(signals))

    # ── 4. 注入到编排器的 KG 实例 ──
    if orch:
        try:
            if hasattr(orch, '_kg') and orch._kg and hasattr(orch._kg, 'add_relation'):
                for t in triples[:200]:
                    s = (t.get("subject") or "").split("[")[0].strip()
                    p = t.get("predicate") or ""
                    o = str(t.get("object") or "")
                    if s and p and o:
                        orch._kg.add_entity(s, {"source": "ownthink"})
                        orch._kg.add_relation(s, p, o)
                _logger.info("  ✅ 编排器KG: %d 三元组注入", min(200, len(triples)))
        except Exception as e:
            _logger.debug("编排器 KG 注入跳过: %s", e)

    return result


def _build_encoder_embedding_table(facts: dict, triples: list):
    """为 KnowledgeGraphEncoder 构建概念编码表"""
    encoder = None
    for inst_attr in ["_kg_encoder", "_knowledge_encoder"]:
        encoder = getattr(encoder, inst_attr, None)

    # 将 facts 存入模块级缓存，供运行时查询
    _CACHED_KG_FACTS.clear()
    _CACHED_KG_FACTS.update(facts)
    _CACHED_KG_TRIPLES.clear()
    _CACHED_KG_TRIPLES.extend(triples)


_CACHED_KG_FACTS: Dict[str, Dict[str, List[str]]] = {}
_CACHED_KG_TRIPLES: list = []


def _build_training_signals(triples: list, dim: int = 256) -> list:
    """将三元组编码为训练信号向量"""
    signals = []
    for t in triples:
        s = (t.get("subject") or "").split("[")[0].strip()
        p = t.get("predicate") or ""
        o = str(t.get("object") or "")
        if not s or not p or not o:
            continue

        # 哈希编码 → 256维稀疏信号
        vec = [0.0] * dim
        for i, char in enumerate(s + p + o):
            if i >= dim:
                break
            idx = (hash(char) + i * 31) % dim
            vec[idx] += 1.0 / dim

        # 归一化
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]

        signals.append({
            "source": "ownthink_kg",
            "subject": s,
            "predicate": p,
            "object": o,
            "signal": vec,
            "confidence": t.get("confidence", 0.85),
        })
    return signals


def query_kg_facts(entity: str) -> Dict[str, List[str]]:
    """运行时查询: 获取实体的所有已知属性"""
    if entity in _CACHED_KG_FACTS:
        return _CACHED_KG_FACTS[entity]
    for key in _CACHED_KG_FACTS:
        if entity in key or key in entity:
            return _CACHED_KG_FACTS[key]
    return {}


def query_kg_triples(entity: str, limit: int = 20) -> list:
    """运行时查询: 获取实体的所有三元组"""
    results = []
    for t in _CACHED_KG_TRIPLES:
        s = (t.get("subject") or "").split("[")[0].strip()
        o = str(t.get("object") or "")
        if entity in s or entity in o:
            results.append(t)
        if len(results) >= limit:
            break
    return results


def get_training_signals(limit: int = 100) -> list:
    """运行时获取: 训练信号向量"""
    return _build_training_signals(_CACHED_KG_TRIPLES[:limit])

