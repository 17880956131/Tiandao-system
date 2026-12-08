"""system_resilience components 子模块 - 韧性组件"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from common.L5_2_services.path.constants import WEIGHTS_DIR, DATA_ROOT


def _resolve_weights_root() -> str:
    try:
        from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
        wr = WeightRegistry()
        wr.load()
        root = wr._config.get("global", {}).get("weights_root", str(WEIGHTS_DIR))
        return wr._expand_path(root)
    except Exception:
        return str(WEIGHTS_DIR)


from common.L4_0_engines.infra.resilience.system_resilience import IntegrityGuard  # [P1-cleanup] 去重: 从 canonical 位置导入


from common.L4_0_engines.infra.resilience.system_resilience import Snapshooter  # [P1-cleanup] 去重: 从 canonical 位置导入


from common.L4_0_engines.infra.resilience.system_resilience import DegradationController  # [P1-cleanup] 去重: 从 canonical 位置导入


__all__ = [
    "IntegrityGuard",
    "Snapshooter",
    "DegradationController",
]
