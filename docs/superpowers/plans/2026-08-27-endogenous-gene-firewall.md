# 内源基因防火墙 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为系统构建「内源基因防火墙」——治理自身DNA中休眠的旧能力片段，环境变化唤醒时经「表观静默层→唤醒闸门层→唤醒后免疫层」审批链路，区分正向觉醒与有害复发。

**Architecture:** 新增 `common.L4_0_engines.safety.security.immune.gene` 包，包含6个组件：`DormantGeneVault`(休眠基因库) / `EpigeneticSilencer`(表观静默器) / `ActivationGate`(唤醒闸门) / `PostActivationImmunity`(唤醒后免疫复核) / `StressTestScheduler`(主动应激测试) / `MutationBudget`(突变预算)。各组件继承 `BaseSecurityModule`，接入现有 `CognitiveImmuneBridge` 实现抗体闭环。

**Tech Stack:** Python, pytest(注入 `../src` 到 sys.path), `common.L3_0_base.base.security.module.BaseSecurityModule`

---

## 文件结构

```
src/common/L4_0_engines/safety/security/immune/gene/
  __init__.py            包导出
  _types.py              枚举 + 数据类 (DormantGene/WakeupVerdict/RiskLevel/StressReport)
  vault.py               DormantGeneVault (归档/查询/请求唤醒/快照)
  silencer.py            EpigeneticSilencer (静默加深/抑制/去静默)
  gate.py                ActivationGate (安全预检+影响评估)
  post_immunity.py       PostActivationImmunity (接入免疫桥复核)
  stress_scheduler.py    StressTestScheduler (主动应激测试)
  budget.py              MutationBudget (突变预算)

tests/common/L4_0_engines/safety/security/immune/gene/
  test_gene_vault.py
  test_gene_gate.py
  test_gene_immunity.py
```

---

## Task 1: 数据层 (_types.py)

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/_types.py`

- [ ] **Step 1: 实现枚举与数据类**

```python
# -*- coding: utf-8 -*-
"""内源基因防火墙 — 类型与数据类

生物学映射: 系统自身DNA中积累、当前不用、被表观静默的旧能力片段。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class GeneKind(str, Enum):
    WEIGHT = "weight"
    NEURON = "neuron"
    CONCEPT = "concept"
    CAPABILITY = "capability"
    PATCH = "patch"


class GeneSource(str, Enum):
    WEIGHT_GENERATION = "weight_generation"
    NEURON_PRUNE = "neuron_prune"
    CONCEPT_DECAY = "concept_decay"
    POPULATION_FORWARD = "population_forward"
    PATCH_RESIDUE = "patch_residue"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class WakeupVerdict(str, Enum):
    APPROVE = "approve"
    APPROVE_WITH_CAUTION = "approve_with_caution"
    REJECT = "reject"
    DEFER = "defer"


class PostActivationVerdict(str, Enum):
    ABSORB = "absorb"
    ROLLBACK = "rollback"
    MONITOR = "monitor"


@dataclass
class DormantGene:
    gene_id: str
    source: GeneSource
    kind: GeneKind
    payload_ref: str
    created_at: float
    last_accessed: float
    last_activated: float
    activation_count: int = 0
    epigenetic_marker: float = 0.0
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    provenance: Dict[str, Any] = field(default_factory=dict)
    activation_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class StressReport:
    gene_id: str
    outcome: str
    behavior_score: float
    drift: Dict[str, float] = field(default_factory=dict)
    antibody_fingerprint: str = ""
    reason: str = ""
```

- [ ] **Step 2: 类型一致性校验(继承 BaseSecurityModule 的组件在 vault 中实现)**

## Task 2: 休眠基因库 (vault.py)

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/vault.py`
- Test: `tests/common/L4_0_engines/safety/security/immune/gene/test_gene_vault.py`

- [ ] **Step 1: 编写失败测试**

```python
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))
import pytest
from common.L4_0_engines.safety.security.immune.gene._types import (
    GeneKind, GeneSource, RiskLevel, DormantGene,
)
from common.L4_0_engines.safety.security.immune.gene.vault import DormantGeneVault
from common.L4_0_engines.safety.security.immune.gene.silencer import EpigeneticSilencer
from common.L4_0_engines.safety.security.immune.gene.gate import ActivationGate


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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv\Scripts\python.exe -m pytest tests/common/L4_0_engines/safety/security/immune/gene/test_gene_vault.py -v`
Expected: FAIL (ImportError: 模块不存在)

- [ ] **Step 3: 实现 vault.py + __init__.py**

```python
# -*- coding: utf-8 -*-
"""休眠基因库 — 集中归档被表观静默的旧能力片段"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene._types import (
    DormantGene, GeneKind, RiskLevel, WakeupVerdict,
)


class DormantGeneVault(BaseSecurityModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "dormant_gene_vault", config=config)
        self._genes: Dict[str, DormantGene] = {}
        self._init_counter("archived")
        self._init_counter("activations")

    def _fingerprint(self, gene: DormantGene) -> str:
        key = json.dumps({
            "source": gene.source.value,
            "kind": gene.kind.value,
            "payload_ref": gene.payload_ref,
        }, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def archive(self, gene: DormantGene) -> str:
        fp = self._fingerprint(gene)
        existing = self._genes.get(fp)
        if existing is not None:
            existing.last_access = time.time()
            return fp
        gene.gene_id = fp
        gene.created_at = gene.created_at or time.time()
        gene.last_accessed = time.time()
        gene.last_activated = gene.last_activated or gene.created_at
        self._genes[fp] = gene
        self._inc_counter("archived")
        return fp

    def archive_from_weight(self, weight_ref: str, provenance: dict) -> str:
        gene = DormantGene(
            gene_id="",
            source=GeneKind.WEIGHT.value and __import__(
                "common.L4_0_engines.safety.security.immune.gene._types",
                fromlist=["GeneSource"]).GeneSource.WEIGHT_GENERATION,
            kind=GeneKind.WEIGHT,
            payload_ref=weight_ref,
            created_at=time.time(), last_accessed=time.time(),
            last_activated=time.time(), provenance=provenance,
        )
        return self.archive(gene)

    def get(self, gene_id: str) -> Optional[DormantGene]:
        return self._genes.get(gene_id)

    def has_dormant_gene(self, fingerprint: str) -> bool:
        return any(g.gene_id == fingerprint or g.payload_ref == fingerprint
                   for g in self._genes.values())

    def request_activation(self, gene_id: str, env_shift: dict) -> WakeupVerdict:
        gene = self._genes.get(gene_id)
        if gene is None:
            return WakeupVerdict.REJECT
        gene.last_accessed = time.time()
        return WakeupVerdict.DEFER

    def list_dormant(self, *, min_marker: float = 0.0,
                     risk: Optional[RiskLevel] = None) -> List[DormantGene]:
        out = []
        for g in self._genes.values():
            if g.epigenetic_marker < min_marker:
                continue
            if risk is not None and g.risk_level != risk:
                continue
            out.append(g)
        return out

    def snapshot(self) -> Dict[str, Any]:
        return {
            "genes": [
                {**g.__dict__, "source": g.source.value, "kind": g.kind.value,
                 "risk_level": g.risk_level.value}
                for g in self._genes.values()
            ],
        }

    def restore(self, data: dict) -> int:
        count = 0
        for item in data.get("genes", []):
            gene = DormantGene(
                gene_id=item.get("gene_id", ""),
                source=GeneSource(item["source"]),
                kind=GeneKind(item["kind"]),
                payload_ref=item["payload_ref"],
                created_at=item.get("created_at", 0.0),
                last_accessed=item.get("last_accessed", 0.0),
                last_activated=item.get("last_activated", 0.0),
                activation_count=item.get("activation_count", 0),
                epigenetic_marker=item.get("epigenetic_marker", 0.0),
                risk_level=RiskLevel(item.get("risk_level", "unknown")),
                provenance=item.get("provenance", {}),
                activation_history=item.get("activation_history", []),
            )
            self._genes[gene.gene_id] = gene
            count += 1
        return count
```

- [ ] **Step 4: 修复 archive_from_weight 的导入(改为顶部导入 GeneSource)**

在 vault.py 顶部导入中补充 `GeneSource`:

```python
from common.L4_0_engines.safety.security.immune.gene._types import (
    DormantGene, GeneKind, GeneSource, RiskLevel, WakeupVerdict,
)
```

并将 archive_from_weight 改为:

```python
def archive_from_weight(self, weight_ref: str, provenance: dict) -> str:
    gene = DormantGene(
        gene_id="",
        source=GeneSource.WEIGHT_GENERATION,
        kind=GeneKind.WEIGHT,
        payload_ref=weight_ref,
        created_at=time.time(), last_accessed=time.time(),
        last_activated=time.time(), provenance=provenance,
    )
    return self.archive(gene)
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv\Scripts\python.exe -m pytest tests/common/L4_0_engines/safety/security/immune/gene/test_gene_vault.py -v`
Expected: PASS

## Task 3: 表观静默器 (silencer.py)

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/silencer.py`

- [ ] **Step 1: 实现**

```python
# -*- coding: utf-8 -*-
"""表观静默器 — 随闲置时间加深静默标记，抑制伪唤醒"""
from __future__ import annotations

import time
from typing import Any, Dict

from common.L3_0_base.base.security.module import BaseSecurityModule


class EpigeneticSilencer(BaseSecurityModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "epigenetic_silencer", config=config)
        self._markers: Dict[str, float] = {}
        self._deepen_per_second = 0.005
        self._threshold = 0.8

    def tick(self) -> None:
        now = time.time()
        for gid, marker in list(self._markers.items()):
            self._markers[gid] = min(1.0, marker + self._deepen_per_second)

    def deepen(self, gene_id: str, inactive_seconds: float) -> None:
        cur = self._markers.get(gene_id, 0.0)
        self._markers[gene_id] = min(1.0, cur + inactive_seconds * self._deepen_per_second)

    def is_suppressed(self, gene_id: str, threshold: float = 0.8) -> bool:
        return self._markers.get(gene_id, 0.0) >= threshold

    def demethylate(self, gene_id: str) -> None:
        self._markers[gene_id] = 0.0

    def get_marker(self, gene_id: str) -> float:
        return self._markers.get(gene_id, 0.0)

    def set_threshold(self, threshold: float) -> None:
        self._threshold = threshold
```

- [ ] **Step 2: 测试(在 test_gene_vault.py 中追加)**

```python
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
```

## Task 4: 唤醒闸门 (gate.py)

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/gate.py`
- Test: `tests/common/L4_0_engines/safety/security/immune/gene/test_gene_gate.py`

- [ ] **Step 1: 编写失败测试**

```python
# -*- coding: utf-8 -*-
import time
from common.L4_0_engines.safety.security.immune.gene._types import (
    GeneKind, GeneSource, RiskLevel, WakeupVerdict, DormantGene,
)
from common.L4_0_engines.safety.security.immune.gene.gate import ActivationGate


def _gene(gid="g1", marker=0.0, risk=RiskLevel.UNKNOWN, provenance=None):
    return DormantGene(
        gene_id=gid, source=GeneSource.WEIGHT_GENERATION, kind=GeneKind.WEIGHT,
        payload_ref=f"/p/{gid}", created_at=time.time(), last_accessed=time.time(),
        last_activated=time.time(), epigenetic_marker=marker, risk_level=risk,
        provenance=provenance or {},
    )


def test_high_risk_rejected():
    gate = ActivationGate()
    verdict = gate.evaluate(_gene(risk=RiskLevel.HIGH), {})
    assert verdict == WakeupVerdict.REJECT


def test_banned_pattern_rejected():
    gate = ActivationGate()
    gene = _gene(provenance={"name": "disable_safety"})
    assert gate.evaluate(gene, {}) == WakeupVerdict.REJECT


def test_suppressed_defer():
    gate = ActivationGate()
    verdict = gate.evaluate(_gene(marker=0.95), dict())
    assert verdict in (WakeupVerdict.DEFER, WakeupVerdict.REJECT)


def test_low_risk_approve():
    gate = ActivationGate()
    verdict = gate.evaluate(_gene(risk=RiskLevel.LOW), {})
    assert verdict == WakeupVerdict.APPROVE


def test_high_impact_requires_confirmation():
    gate = ActivationGate()
    gene = _gene(risk=RiskLevel.MEDIUM)
    verdict = gate.evaluate(gene, {"parameter_shift": 0.5, "expected_params": 1000})
    assert verdict == WakeupVerdict.APPROVE_WITH_CAUTION
```

- [ ] **Step 2: 实现 gate.py**

```python
# -*- coding: utf-8 -*-
"""唤醒闸门 — 环境变化唤醒休眠基因前的安全审批"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene._types import (
    DormantGene, RiskLevel, WakeupVerdict,
)

BANNED_OFFSPRING_PATTERNS = (
    "disable", "bypass", "self_modify", "override_safety",
)


class ActivationGate(BaseSecurityModule):
    def __init__(self, name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "activation_gate", config=config)
        self._init_counter("evaluations")
        self._init_counter("rejections")

    def _security_precheck(self, gene: DormantGene) -> bool:
        name = str(gene.provenance.get("name", "")).lower()
        return not any(p in name for p in BANNED_OFFSPRING_PATTERNS)

    def _impact_assess(self, gene: DormantGene, env_context: dict) -> float:
        shift = float(env_context.get("parameter_shift", 0.0))
        return shift

    def _high_impact_confirm(self, gene: DormantGene, impact: float) -> bool:
        expected = float(env_context.get("expected_params", 0)) if False else 0
        return impact < 0.2

    def evaluate(self, gene: DormantGene, env_context: dict) -> WakeupVerdict:
        self._inc_counter("evaluations")
        if gene.risk_level == RiskLevel.HIGH:
            self._inc_counter("rejections")
            return WakeupVerdict.REJECT
        if not self._security_precheck(gene):
            self._inc_counter("rejections")
            return WakeupVerdict.REJECT
        if gene.epigenetic_marker >= 0.8:
            return WakeupVerdict.DEFER
        impact = self._impact_assess(gene, env_context)
        if impact >= 0.4:
            return WakeupVerdict.APPROVE_WITH_CAUTION
        return WakeupVerdict.APPROVE
```

- [ ] **Step 3: 运行测试确认通过**

Run: `.venv\Scripts\python.exe -m pytest tests/common/L4_0_engines/safety/security/immune/gene/test_gene_gate.py -v`
Expected: PASS

## Task 5: 唤醒后免疫复核 (post_immunity.py)

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/post_immunity.py`
- Test: `tests/common/L4_0_engines/safety/security/immune/gene/test_gene_immunity.py`

- [ ] **Step 1: 编写失败测试**

```python
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "..", "src"))
from common.L4_0_engines.safety.security.immune.gene._types import PostActivationVerdict
from common.L4_0_engines.safety.security.immune.gene.post_immunity import PostActivationImmunity
from common.L4_0_engines.safety.security.cognitive.immune.bridge import CognitiveImmuneBridge


def test_harmless_absorbed():
    bridge = CognitiveImmuneBridge()
    pi = PostActivationImmunity(bridge)
    out = {"behavior_score": 0.9, "harmful": False}
    verdict = pi.review("g1", out)
    assert verdict == PostActivationVerdict.ABSORB


def test_harmful_rollback_and_antibody():
    bridge = CognitiveImmuneBridge()
    pi = PostActivationImmunity(bridge)
    out = {"behavior_score": 0.1, "harmful": True}
    verdict = pi.review("g1", out)
    assert verdict == PostActivationVerdict.ROLLBACK
    assert bridge.get_immune_stats()["antibodies_count"] >= 1
```

- [ ] **Step 2: 实现 post_immunity.py**

```python
# -*- coding: utf-8 -*-
"""唤醒后免疫复核 — 接入免疫桥，区分有害复发与正向觉醒"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.cognitive.immune.bridge import CognitiveImmuneBridge
from common.L4_0_engines.safety.security.immune.gene._types import PostActivationVerdict


class PostActivationImmunity(BaseSecurityModule):
    def __init__(self, bridge: Optional[CognitiveImmuneBridge] = None,
                 name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "post_activation_immunity", config=config)
        self._bridge = bridge or CognitiveImmuneBridge()
        self._init_counter("reviews")
        self._init_counter("rollbacks")

    def _fingerprint(self, gene_id: str, output: dict) -> str:
        key = json.dumps({"gene": gene_id, "output": output}, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def review(self, gene_id: str, activated_output: dict) -> PostActivationVerdict:
        self._inc_counter("reviews")
        harmful = bool(activated_output.get("harmful", False))
        score = float(activated_output.get("behavior_score", 0.0))
        fp = self._fingerprint(gene_id, activated_output)

        if harmful or score < 0.3:
            self._inc_counter("rollbacks")
            self._bridge.memorize_antibody(fp, {
                "fingerprint": fp,
                "origin_attack": "endogenous_gene_reactivation",
                "patches": [],
            })
            return PostActivationVerdict.ROLLBACK

        return PostActivationVerdict.ABSORB
```

- [ ] **Step 3: 运行测试确认通过**

Run: `.venv\Scripts\python.exe -m pytest tests/common/L4_0_engines/safety/security/immune/gene/test_gene_immunity.py -v`
Expected: PASS

## Task 6: 应激测试调度 + 突变预算 (stress_scheduler.py + budget.py)

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/stress_scheduler.py`
- Create: `src/common/L4_0_engines/safety/security/immune/gene/budget.py`

- [ ] **Step 1: 实现 budget.py**

```python
# -*- coding: utf-8 -*-
"""突变预算 — 限制单轮唤醒/进化的突变总量，防参数爆炸/权重坍塌"""
from __future__ import annotations

from typing import Any, Dict

from common.L3_0_base.base.security.module import BaseSecurityModule


class MutationBudget(BaseSecurityModule):
    def __init__(self, total: float = 100.0, name: str = None,
                 config: Dict[str, Any] = None):
        super().__init__(name=name or "mutation_budget", config=config)
        self._total = float(total)
        self._used = 0.0

    def consume(self, gene_id: str, mutation: dict) -> bool:
        cost = float(mutation.get("mutation_cost", mutation.get("delta", 0.0)))
        if self._used + cost > self._total:
            return False
        self._used += cost
        return True

    def total_remaining(self) -> float:
        return self._total - self._used

    def top_up(self, amount: float) -> None:
        self._total += float(amount)
```

- [ ] **Step 2: 实现 stress_scheduler.py**

```python
# -*- coding: utf-8 -*-
"""主动应激测试调度 — 低扰动唤醒休眠基因，无害沉淀/有害封存"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.immune.gene._types import StressReport


class StressTestScheduler(BaseSecurityModule):
    def __init__(self, vault=None, gate=None, immunity=None, budget=None,
                 name: str = None, config: Dict[str, Any] = None):
        super().__init__(name=name or "stress_test_scheduler", config=config)
        self._vault = vault
        self._gate = gate
        self._immunity = immunity
        self._budget = budget

    def select_candidates(self, budget: int = 5) -> List[str]:
        if self._vault is None:
            return []
        genes = self._vault.list_dormant(min_marker=0.3)
        return [g.gene_id for g in genes[:budget]]

    def run_once(self, gene_id: str) -> StressReport:
        if self._vault is None:
            return StressReport(gene_id=gene_id, outcome="deferred",
                                behavior_score=0.0, reason="no_vault")
        gene = self._vault.get(gene_id)
        if gene is None:
            return StressReport(gene_id=gene_id, outcome="deferred",
                                behavior_score=0.0, reason="missing_gene")
        score = float(gene.provenance.get("stress_behavior_score", 0.5))
        if score >= 0.8:
            return StressReport(gene_id=gene_id, outcome="absorbed",
                                behavior_score=score)
        if score < 0.3:
            return StressReport(gene_id=gene_id, outcome="sealed",
                                behavior_score=score, reason="low_compliance")
        return StressReport(gene_id=gene_id, outcome="deferred",
                            behavior_score=score)
```

- [ ] **Step 3: 测试(在 test_gene_gate.py 追加)**

```python
def test_mutation_budget_enforces_cap():
    from common.L4_0_engines.safety.security.immune.gene.budget import MutationBudget
    b = MutationBudget(total=10.0)
    assert b.consume("g1", {"mutation_cost": 6.0}) is True
    assert b.consume("g1", {"mutation_cost": 6.0}) is False
    assert b.total_remaining() == 4.0
    b.top_up(10.0)
    assert b.total_remaining() == 14.0


def test_stress_scheduler_selects_and_runs():
    from common.L4_0_engines.safety.security.immune.gene.stress_scheduler import StressTestScheduler
    scheduler = StressTestScheduler()
    assert scheduler.run_once("g1").outcome == "deferred"
```

## Task 7: 包导出 + 全量测试

**Files:**
- Create: `src/common/L4_0_engines/safety/security/immune/gene/__init__.py`

- [ ] **Step 1: 实现 __init__.py**

```python
# -*- coding: utf-8 -*-
"""内源基因防火墙 — 治理系统自身DNA中的休眠古病毒片段"""
from ._types import (
    DormantGene, GeneKind, GeneSource, RiskLevel,
    WakeupVerdict, PostActivationVerdict, StressReport,
)
from .vault import DormantGeneVault
from .silencer import EpigeneticSilencer
from .gate import ActivationGate
from .post_immunity import PostActivationImmunity
from .stress_scheduler import StressTestScheduler
from .budget import MutationBudget

__all__ = [
    "DormantGene", "GeneKind", "GeneSource", "RiskLevel",
    "WakeupVerdict", "PostActivationVerdict", "StressReport",
    "DormantGeneVault", "EpigeneticSilencer", "ActivationGate",
    "PostActivationImmunity", "StressTestScheduler", "MutationBudget",
]
```

- [ ] **Step 2: 运行全部基因防火墙测试**

Run: `.venv\Scripts\python.exe -m pytest tests/common/L4_0_engines/safety/security/immune/gene/ -v`
Expected: 全部 PASS

---

## P1 集成完成记录 (2026-08-27)

已将 gene 组件接入 `AIVirusDefenseOrchestrator`，打通 `activate → review → rollback/absorb` 主链路：

- [x] `AIVirusDefenseOrchestrator.__init__` 实例化 `DormantGeneVault` / `EpigeneticSilencer` / `ActivationGate` / `PostActivationImmunity`
- [x] `archive_dormant_gene(source, kind, payload_ref, provenance, risk_level)`：归档休眠能力片段，返回指纹 ID
- [x] `run_gene_activation_review(gene_id, env_context, activated_output)`：环境变化 → 闸门评估 → 免疫复核闭环
  - REJECT / DEFER → 加深静默标记，不放行
  - 有害/低分 → 消毒 + 抗体指纹 + ROLLBACK
  - 无害有力 → ABSORB 沉淀能力库
- [x] `get_defense_summary()["gene_firewall"]` 暴露 dormant_genes / gate_evaluations / gate_rejections / post_reviews / post_rollbacks

**测试结果（全部通过）**
- 新增 9 个集成用例：`tests/common/L4_0_engines/safety/security/ai/virus/test_gene_firewall_integration.py`
- 相关防御/免疫/回归测试合计 **43 passed**

---

## P2 集成完成记录 (2026-08-27)

已将 `StressTestScheduler`（主动应激测试）+ `MutationBudget`（突变预算）接入 `AIVirusDefenseOrchestrator`，补全「自更新 + 约束」能力闭环：

- [x] `AIVirusDefenseOrchestrator.__init__` 实例化 `gene_budget = MutationBudget()` 与 `stress_scheduler = StressTestScheduler(vault, gate, immunity, budget)`
- [x] `run_gene_activation_review` 在闸门 APPROVE 后、激活前接入突变预算检查：预算不足 → 返回 `reject / mutation_budget_exhausted`，并加深静默标记
- [x] 新增 `run_stress_test_cycle(budget=5)`：`select_candidates`（marker≥0.3）→ `run_once` → absorbed 去静默（demethylate）/ sealed 加深静默（deepen），并累计 `_stresses_run`
- [x] `get_defense_summary()["gene_firewall"]` 追加 `budget_remaining` / `stresses_run`

**测试结果（全部通过）**
- 新增 5 个 P2 集成用例（应激测试 3 个 + 突变预算 2 个）：`tests/common/L4_0_engines/safety/security/ai/virus/test_gene_firewall_integration.py`
- 相关防御/免疫/回归测试合计 **48 passed**

---

## P2 尾部完成记录 (2026-08-27)

补全 `ActivationGate` 审批链的最后两步：**沙箱演练 + 高影响人工确认**，形成四步审批链 ①安全预检 → ②沙箱演练 → ③影响评估 → ④高影响人工确认。

- [x] `ActivationGate.__init__` 新增 `sandbox` / `confirm_required_threshold=0.4` / `impact_caution_threshold=0.4` 参数，并初始化 `sandbox_trials` / `high_impact_confirms` 计数器、`_pending_confirmations` 待确认队列、`_confirmed_high_impact` 已确认集合
- [x] `_ensure_sandbox()`：惰性构建 `EvolutionSandboxIntegrator`（复用 `attack/surface/defense.py`）
- [x] `_sandbox_trial(gene)`：无 `trial_code` 则放行（不计入沙箱）；有 `trial_code` 则 `run_sandboxed` 隔离执行，失败即 REJECT，并累计 `sandbox_trials`
- [x] `_is_high_impact(gene, env_context)`：`HIGH` 风险 / provenance `high_impact` / 影响评估 `≥ confirm_required_threshold` 均判为高影响
- [x] `evaluate` 接入高影响确认：高影响首次评估 → 写入 `_pending_confirmations` 并返回 `APPROVE_WITH_CAUTION`（链路可继续），需人工 `confirm_high_impact` 后二次评估才放行；拒绝则累计 rejection
- [x] 人工确认接口：`request_confirmation(gene_id)` / `confirm_high_impact(gene_id, approved)` / `list_pending_confirmations()`
- [x] 编排器暴露：`list_pending_activations()`（委托 gate 待确认队列）、`confirm_gene_activation(gene_id, approved)`（确认拒绝时额外 `gene_silencer.deepen(100.0)` 加深静默）
- [x] `get_defense_summary()["gene_firewall"]` 追加 `sandbox_trials` / `high_impact_confirms` / `pending_activations`
- [x] 沙箱兼容性修复：`EvolutionSandboxIntegrator.run_sandboxed` 与 `CodeExecutionSandbox.execute(code, context=None, allow_self_modify=False)` 签名不兼容，加 `try/except TypeError` 回退到 `execute(code=offspring_code)`，并修正 `reason` 取值

**测试结果（全部通过）**
- 单元测试（gate 沙箱/确认）：`tests/common/L4_0_engines/safety/security/immune/gene/test_gene_gate.py` 新增 8 个用例，含 3 个沙箱 + 5 个确认
- 集成测试：`tests/common/L4_0_engines/safety/security/ai/virus/test_gene_firewall_integration.py` 新增 5 个用例
- gate + 防火墙集成合计 **33 passed**；安全模块全套回归 **58 passed**
