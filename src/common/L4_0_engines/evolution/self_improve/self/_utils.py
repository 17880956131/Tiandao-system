from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

MAX_RECURSION_DEPTH = 5
ROLLBACK_HISTORY_SIZE = 10
VERIFY_TIMEOUT_SECONDS = 30.0
MIN_FITNESS_THRESHOLD = 0.01

_DEPLOY_BACKUP_DIR: Optional[str] = None
_VERSION_FILE: Optional[str] = None


def _init_backup_paths():
    global _DEPLOY_BACKUP_DIR, _VERSION_FILE
    if _DEPLOY_BACKUP_DIR is None:
        _DEPLOY_BACKUP_DIR = str(path_canon.get_data_dir("self_improve_backups"))
        os.makedirs(_DEPLOY_BACKUP_DIR, exist_ok=True)
        _VERSION_FILE = os.path.join(_DEPLOY_BACKUP_DIR, "version_history.json")


def _get_deploy_backup_dir() -> str:
    _init_backup_paths()
    return _DEPLOY_BACKUP_DIR


def _get_version_file() -> str:
    _init_backup_paths()
    return _VERSION_FILE


def __getattr__(name: str):
    if name == "DEPLOY_BACKUP_DIR":
        return _get_deploy_backup_dir()
    if name == "VERSION_FILE":
        return _get_version_file()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _hash_module(module_source: str) -> str:
    return hashlib.sha256(module_source.encode("utf-8")).hexdigest()[:16]


def _tick_func(module_source: str) -> np.ndarray:
    local_ns: Dict[str, Any] = {}
    exec(module_source, {"np": np, "time": time}, local_ns)
    if "compute" not in local_ns:
        raise RuntimeError("module must define compute()")
    try:
        result = local_ns["compute"]()
        return np.atleast_1d(np.asarray(result, dtype=np.float32)[:32])
    except Exception as e:
        raise RuntimeError(f"compute() failed: {e}") from e


def _demo():
    from common.L4_0_engines.evolution.self_improve.self.improve import RecursiveSelfImprover

    print("""
╔══════════════════════════════════════════════════════╗
║    🔄 天道系统 · 递归自改进 Demo                       ║
║                                                      ║
║   展示: AI修改自己的代码→自动测试→自动部署→继续改进       ║
╚══════════════════════════════════════════════════════╝
""")

    rsi = RecursiveSelfImprover(max_depth=3, auto_deploy=False)

    parent_source = '''
import numpy as np
def compute():
    return np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float32)
'''

    rsi.bootstrap_reference(parent_source)
    print("📌 父代模块已注册 (fitness=base)\n")

    children = [
        ('子代1 (改进版)',
         'import numpy as np\ndef compute():\n    return np.array([0.5, 0.3, 0.1, 0.0], dtype=np.float32)'),
        ('子代2 (更好的)',
         'import numpy as np\ndef compute():\n    return np.array([0.7, 0.5, 0.2, 0.1], dtype=np.float32)'),
        ('子代3 (有害代码)',
         'import numpy as np, os\ndef compute():\n    os.remove("/tmp/x")\n    return np.array([0.0], dtype=np.float32)'),
        ('子代4 (越改越差)',
         'import numpy as np\ndef compute():\n    return np.array([0.001, 0.001, 0.0, 0.0], dtype=np.float32)'),
    ]

    for name, code in children:
        result = rsi.improve_one_cycle(code)
        status = "✅ 通过" if result["verdict"] == "pass" else f"❌ {result['verdict']}"
        deployed = "→ 已部署" if result["deployed"] else ""
        print(f"  {name:18s} fitness={result['fitness']:.4f} {status} {deployed}")

    print("\n📊 最终统计:")
    stats = rsi.get_stats()
    v = stats["verifier"]
    print(f"  验证: {v['total_verified']}次 | 通过率={v['pass_rate']:.1%} | "
          f"自伤拦截={v['self_harm_rate']:.1%}")
    print(f"  守卫: 深度={stats['current_depth']}/{stats['guard']['depth_max']}")

    rsi.reset()
    print("\n✅ 递归自改进 Demo 完成")


if __name__ == "__main__":
    _demo()
