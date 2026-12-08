# -*- coding: utf-8 -*-
"""P1 认知按需物化再生 — CognitiveMaterializer 测试

对齐 FreeToken expert_banks 按需加载权重:
  - 不走 growth 开关，提供独立按需物化路径
  - 按 demand 信号决定是否物化
  - 物化结果接入 PostActivationImmunity 复核 (MONITOR/ABSORB/ROLLBACK)
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "src"))

from common.L4_0_engines.safety.security.immune.gene._types import (
    GeneKind, GeneSource, RiskLevel, WakeupVerdict, DormantGene,
    PostActivationVerdict,
)
from common.L4_0_engines.safety.security.immune.gene.gate import ActivationGate
from common.L4_0_engines.safety.security.immune.gene.post_immunity import PostActivationImmunity


def _gene(gid="g1", marker=0.0, risk=RiskLevel.UNKNOWN, provenance=None,
          kind=GeneKind.CONCEPT):
    return DormantGene(
        gene_id=gid, source=GeneSource.CONCEPT_DECAY, kind=kind,
        payload_ref=f"/p/{gid}", created_at=time.time(), last_accessed=time.time(),
        last_activated=time.time(), epigenetic_marker=marker, risk_level=risk,
        provenance=provenance or {},
    )


def test_import_cognitive_materializer():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer, MaterializeResult,
    )
    m = CognitiveMaterializer()
    assert m is not None


def test_demand_score_uses_signal():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer()
    g = _gene(gid="d1")
    assert m.demand_score(g, {"evidence_strength": 0.9}) == 0.9
    # 无信号时回退 provenance
    g2 = _gene(gid="d2", provenance={"demand": 0.6})
    assert m.demand_score(g2, {}) == 0.6


def test_should_materialize_high_demand():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer(demand_threshold=0.5)
    g = _gene(gid="h1")
    assert m.should_materialize(g, {"evidence_strength": 0.8}) is True


def test_should_materialize_low_demand_skips():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer(demand_threshold=0.5)
    g = _gene(gid="l1")
    assert m.should_materialize(g, {"evidence_strength": 0.2}) is False


def test_should_materialize_over_cap():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer(demand_threshold=0.0, max_materializations=1)
    g = _gene(gid="c1")
    assert m.should_materialize(g, {"evidence_strength": 0.9}) is True
    m.materialize(g, {"evidence_strength": 0.9})
    # 超过上限后即使高 demand 也不物化
    assert m.should_materialize(g, {"evidence_strength": 0.9}) is False


def test_materialize_returns_result_high_demand():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer(demand_threshold=0.5)
    g = _gene(gid="m1")
    res = m.materialize(g, {"evidence_strength": 0.8})
    assert res.materialized is True
    assert res.gene_id == "m1"
    assert res.payload_ref == "/p/m1"
    assert res.demand_score == 0.8


def test_materialize_skips_low_demand():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer(demand_threshold=0.5)
    g = _gene(gid="m2")
    res = m.materialize(g, {"evidence_strength": 0.1})
    assert res.materialized is False
    assert res.reason != ""


def test_materialize_fills_growth_disabled_gap():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    # growth_enabled=False 时仍能按需物化
    m = CognitiveMaterializer(demand_threshold=0.4, growth_enabled=False)
    g = _gene(gid="gap1")
    res = m.materialize(g, {"evidence_strength": 0.9})
    assert res.materialized is True
    assert res.reason == "on_demand_materialization_growth_disabled"


def test_materialize_tracks_stats():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    m = CognitiveMaterializer(demand_threshold=0.0)
    g = _gene(gid="s1")
    m.materialize(g, {"evidence_strength": 0.9})
    m.materialize(g, {"evidence_strength": 0.1})  # 低 demand 但阈值为 0 仍物化
    stats = m.get_stats()
    assert stats["materializations"] == 2
    assert stats["skips"] == 0


def test_materialize_reviews_through_post_immunity():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    pi = PostActivationImmunity()
    m = CognitiveMaterializer(demand_threshold=0.5, post_immunity=pi)
    g = _gene(gid="rv1")
    res = m.materialize(g, {"evidence_strength": 0.9},
                        activated_output={"harmful": False, "behavior_score": 0.8})
    # 非有害 → ABSORB；物化后经免疫复核给出判决
    assert res.materialized is True
    assert res.verdict == PostActivationVerdict.ABSORB


def test_materialize_reviews_rollback_on_harmful():
    from common.L4_0_engines.safety.security.immune.gene.materializer import (
        CognitiveMaterializer,
    )
    pi = PostActivationImmunity()
    m = CognitiveMaterializer(demand_threshold=0.5, post_immunity=pi)
    g = _gene(gid="rv2")
    res = m.materialize(g, {"evidence_strength": 0.9},
                        activated_output={"harmful": True, "behavior_score": 0.0})
    assert res.materialized is True
    assert res.verdict == PostActivationVerdict.ROLLBACK
