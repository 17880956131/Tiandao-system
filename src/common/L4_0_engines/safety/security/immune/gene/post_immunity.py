# -*- coding: utf-8 -*-
"""唤醒后免疫复核 — 接入免疫桥，区分有害复发与正向觉醒"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Optional

from common.L3_0_base.base.security.module import BaseSecurityModule
from common.L4_0_engines.safety.security.cognitive.immune.bridge import (
    CognitiveImmuneBridge,
)
from common.L4_0_engines.safety.security.immune.gene._types import (
    PostActivationVerdict,
)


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


__all__ = ["PostActivationImmunity"]
