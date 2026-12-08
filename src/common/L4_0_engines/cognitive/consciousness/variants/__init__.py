# -*- coding: utf-8 -*-
"""意识变体 — 沉积子目录

所有变体应继承 base.py 中的 BaseConsciousness。
"""
from .continuity import (
    ConsciousnessStatus,
    ContinuityVerdict,
    ConsciousnessClock,
    ContinuityValidator,
    ConsciousStateSnapshot,
    ConsciousnessContinuityOrchestrator,
)
from .convergence import (
    ConvergenceResult,
    ConsciousnessConvergenceMonitor,
)
from .emergence import (
    TemporalAccumulator,
    SelfReferentialLoop,
    AttractorDynamics,
    EmergenceTriadTrainer,
)
from .ensemble import (
    LayerState,
    ConsciousnessEnsemble,
)
from .daemon import (
    ConsciousnessMetrics,
    ConsciousnessDaemon,
)
from .trainer import (
    EmergentConsciousnessAdapter,
)
from .metabolism import MetabolismCoupler

__all__ = [
    # continuity
    "ConsciousnessStatus", "ContinuityVerdict", "ConsciousnessClock",
    "ContinuityValidator", "ConsciousStateSnapshot",
    "ConsciousnessContinuityOrchestrator",
    # convergence
    "ConvergenceResult", "ConsciousnessConvergenceMonitor",
    # emergence
    "TemporalAccumulator", "SelfReferentialLoop", "AttractorDynamics",
    "EmergenceTriadTrainer",
    # ensemble
    "LayerState", "ConsciousnessEnsemble",
    # daemon
    "ConsciousnessMetrics", "ConsciousnessDaemon",
    # trainer
    "EmergentConsciousnessAdapter",
    # metabolism
    "MetabolismCoupler",
]
