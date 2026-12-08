# -*- coding: utf-8 -*-
"""免疫记忆跨Agent聚合 + 种群级重投放 (P2)

本测试验证 CognitiveImmuneBridge 新增的种群级免疫能力：
  - record_population_sighting：同一攻击指纹被多个Agent上报后，聚合传播面
    并随 Agent 数量升级 concern_level
  - get_population_memory：按指纹聚合查询；未知指纹返回空统计
  - memorize_antibody 携带 agent_id 时同步写入种群记忆
  - inoculate_progeny：将消毒RNA批量重投放给同种群内多个 Agent

背景：AI思维病毒会同时感染多个Agent。若免疫记忆只停留在单Agent，
其他被感染的Agent无法复用抗体。种群级记忆让"一个Agent中招、全体Agent免疫"。
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "src"))

import pytest

from common.L4_0_engines.safety.security.cognitive.immune.bridge import (
    CognitiveImmuneBridge,
)


class DummyHatchery:
    def hatch_and_train(self, dna, training_data=None, epochs=1):
        return {"id": "offspring_1", "status": "hatched"}


def test_population_sighting_aggregates_agents():
    """同一攻击指纹被多个Agent上报，agent_count并集且随数量升级"""
    bridge = CognitiveImmuneBridge()
    bridge.record_population_sighting("fp1", "agent_1")
    bridge.record_population_sighting("fp1", "agent_2")
    bridge.record_population_sighting("fp1", "agent_3")
    mem = bridge.get_population_memory("fp1")
    assert mem["sightings"] == 3
    assert mem["agent_count"] == 3
    assert mem["concern_level"] == "critical"
    # 同一 Agent 重复上报不增加 agent_count
    bridge.record_population_sighting("fp1", "agent_1")
    mem2 = bridge.get_population_memory("fp1")
    assert mem2["sightings"] == 4
    assert mem2["agent_count"] == 3


def test_population_memory_distinct_fingerprints():
    """不同指纹分开统计；未知指纹返回空统计"""
    bridge = CognitiveImmuneBridge()
    bridge.record_population_sighting("fp_a", "agent_1")
    bridge.record_population_sighting("fp_b", "agent_1")
    all_mem = bridge.get_population_memory()
    assert len(all_mem) == 2
    unknown = bridge.get_population_memory("fp_missing")
    assert unknown["agent_count"] == 0
    assert unknown["concern_level"] == "none"


def test_memorize_antibody_with_agent_syncs_population():
    """memorize_antibody 携带 agent_id 时同步写入种群记忆"""
    bridge = CognitiveImmuneBridge()
    rna = {"fingerprint": "fp1", "origin_attack": "virus_a", "patches": []}
    bridge.memorize_antibody("fp1", rna, agent_id="agent_1")
    bridge.memorize_antibody("fp1", rna, agent_id="agent_2")
    bridge.memorize_antibody("fp1", rna, agent_id="agent_3")
    mem = bridge.get_population_memory("fp1")
    assert mem["sightings"] == 3
    assert mem["agent_count"] == 3
    assert mem["concern_level"] == "critical"
    assert bridge.is_known_attack("fp1")


def test_inoculate_progeny_deploys_to_all():
    """消毒RNA批量重投放给同种群内多个Agent"""
    bridge = CognitiveImmuneBridge()
    bridge._hatchery = DummyHatchery()
    rna = {
        "fingerprint": "frag",
        "origin_attack": "virus_a",
        "patches": [{"target": "w", "value": 1.0, "constraint": "range(0,1)"}],
    }
    result = bridge.inoculate_progeny(rna, ["agent_1", "agent_2", "agent_3"])
    assert result["target_agents"] == 3
    assert result["deployed_count"] == 3
    assert len(result["results"]) == 3
    assert all(r["agent_id"] for r in result["results"])
    assert all(r["deployed"] for r in result["results"])


def test_inoculate_progeny_returns_per_agent_even_when_unavailable():
    """hatchery 不可用时，仍返回每个Agent的结果条目(标记未部署)"""
    bridge = CognitiveImmuneBridge()
    rna = {"fingerprint": "frag", "origin_attack": "virus_a", "patches": []}
    result = bridge.inoculate_progeny(rna, ["agent_1", "agent_2"])
    assert result["target_agents"] == 2
    assert result["deployed_count"] == 0
    assert len(result["results"]) == 2
    assert all(r["agent_id"] for r in result["results"])
    assert all(r["deployed"] is False for r in result["results"])
