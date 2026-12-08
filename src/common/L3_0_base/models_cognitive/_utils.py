import logging
import os
import math
from typing import Optional

import numpy as np

from common.L2_0_tools.path.canon import path_canon

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR: Optional[str] = None

FORGET_THRESHOLD_WORKING = 0.05
FORGET_THRESHOLD_TASK = 0.02
FORGET_THRESHOLD_LONGTERM = 0.005
IMPORTANCE_BOOST_RECALL = 0.15
IMPORTANCE_BOOST_TASK = 0.25
MAX_WORKING_MEMORY = 20
MAX_TASK_MEMORY = 50
MAX_LONGTERM_MEMORY = 500
TASK_TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 3
REFLECTION_CHAIN_DEPTH = 3
AGENT_MSG_QUEUE_SIZE = 100

# IIT constants
DEFAULT_NODES = 64
MIP_SEARCH_TIMEOUT = 5.0
PHI_HISTORY_SIZE = 200
GEO_EPSILON = 1e-8
STATE_HISTORY_MAX = 50

_IIT_DATA_DIR: Optional[str] = None
_GNN_CACHE_PATH: Optional[str] = None


def _get_default_data_dir() -> str:
    global _DEFAULT_DATA_DIR
    if _DEFAULT_DATA_DIR is None:
        _DEFAULT_DATA_DIR = str(path_canon.get_data_dir("agents"))
        os.makedirs(_DEFAULT_DATA_DIR, exist_ok=True)
    return _DEFAULT_DATA_DIR


def _init_iit_paths():
    global _IIT_DATA_DIR, _GNN_CACHE_PATH
    if _IIT_DATA_DIR is None:
        _IIT_DATA_DIR = str(path_canon.get_data_dir("iit"))
        os.makedirs(_IIT_DATA_DIR, exist_ok=True)
        _GNN_CACHE_PATH = os.path.join(_IIT_DATA_DIR, "gnn_phi_cache.json")


def _get_iit_data_dir() -> str:
    _init_iit_paths()
    return _IIT_DATA_DIR


def _get_gnn_cache_path() -> str:
    _init_iit_paths()
    return _GNN_CACHE_PATH


def _safe_log(x: float) -> float:
    return math.log(max(x, 1e-10))


def _build_tpm(state_matrix, noise):
    n, d = state_matrix.shape
    tpm = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            diff = state_matrix[j] - state_matrix[i]
            tpm[i, j] = np.exp(-np.linalg.norm(diff) / (noise + 1e-8))
    tpm = tpm / (tpm.sum(axis=1, keepdims=True) + 1e-10)
    return tpm


def _causal_strength(tpm):
    n = tpm.shape[0]
    h_max = np.log(n)
    eff_info = np.zeros(n, dtype=np.float32)
    for i in range(n):
        pi = tpm[i]
        eff_info[i] = h_max + np.sum(pi * np.log(np.maximum(pi, 1e-12)))
    return eff_info


def __getattr__(name: str):
    if name == "DEFAULT_DATA_DIR":
        return _get_default_data_dir()
    if name == "IIT_DATA_DIR":
        return _get_iit_data_dir()
    if name == "GNN_CACHE_PATH":
        return _get_gnn_cache_path()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
