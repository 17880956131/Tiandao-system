# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))
from common.L4_0_engines.safety.security.immune.gene._types import (
    GeneKind, GeneSource, RiskLevel, DormantGene,
)
from common.L4_0_engines.safety.security.immune.gene.vault import DormantGeneVault
from common.L4_0_engines.safety.security.immune.gene.silencer import EpigeneticSilencer


def _gene(gid="g1", marker=0.0, risk=RiskLevel.UNKNOWN):
    gene = DormantGene(
        gene_id=gid,
        source=GeneSource.WEIGHT_GENERATION,
        kind=GeneKind.WEIGHT,
        payload_ref=f"/path/{gid}",
        created_at=100.0,
        last_accessed=100.0,
        last_activated=100.0,
        epigenetic_marker=marker,
        risk_level=risk,
    )
    return gene


def test_archive_and_get():
    vault = DormantGeneVault()
    gid = vault.archive(_gene("g1"))
    assert isinstance(gid, str)
    assert vault.get(gid).gene_id == "g1"


def test_archive_returns_existing_id_for_same_fingerprint():
    vault = DormantGeneVault()
    gid1 = vault.archive(_gene("dup"))
    gid2 = vault.archive(_gene("dup"))
    assert gid1 == gid2
    assert vault.get(gid1).gene_id == "dup"


def test_has_dormant_gene():
    vault = DormantGeneVault()
    gid = vault.archive(_gene("g1"))
    assert vault.has_dormant_gene("g1") is True
    assert vault.has_dormant_gene("nope") is False


def test_list_dormant_filters_by_marker_and_risk():
    vault = DormantGeneVault()
    vault.archive(_gene("low", marker=0.2, risk=RiskLevel.LOW))
    vault.archive(_gene("high", marker=0.95, risk=RiskLevel.HIGH))
    high_risk = vault.list_dormant(risk=RiskLevel.HIGH)
    assert len(high_risk) == 1
    assert high_risk[0].gene_id == "high"
    relaxed = vault.list_dormant(min_marker=0.9)
    assert len(relaxed) == 1


def test_snapshot_restore():
    vault = DormantGeneVault()
    vault.archive(_gene("g1"))
    vault.archive(_gene("g2"))
    data = vault.snapshot()
    restored = DormantGeneVault()
    n = restored.restore(data)
    assert n == 2
    assert restored.get(data["genes"][0]["gene_id"]) is not None


def test_silencer_deepens_and_suppresses():
    sil = EpigeneticSilencer()
    sil.deepen("g1", 200.0)
    assert sil.get_marker("g1") >= 1.0
    assert sil.is_suppressed("g1") is True


def test_silencer_demethylate_clears():
    sil = EpigeneticSilencer()
    sil.deepen("g1", 200.0)
    sil.demethylate("g1")
    assert sil.get_marker("g1") == 0.0
    assert sil.is_suppressed("g1") is False
