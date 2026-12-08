import threading
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, Optional
from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
from common.L4_0_engines.vision.yolo.weight.manager import get_yolo_manager
from common.L3_0_base.base.service.service_locator import get_service

_logger = get_logger("shared_vision")

_shared_yolo_chain = None
_shared_yolo_chain_lock = threading.Lock()
_shared_yolo_mgr = None
_shared_yolo_mgr_lock = threading.Lock()

_cognitive_state: Dict[str, Any] = {}
_cognitive_state_lock = threading.Lock()


def _set_cognitive_state(awareness: float, attention: float,
                         energy: float, coherence: float):
    global _cognitive_state
    with _cognitive_state_lock:
        _cognitive_state["awareness"] = awareness
        _cognitive_state["attention"] = attention
        _cognitive_state["energy"] = energy
        _cognitive_state["coherence"] = coherence


def _get_cognitive_state() -> Optional[Dict[str, float]]:
    with _cognitive_state_lock:
        if not _cognitive_state:
            return None
        return dict(_cognitive_state)


_extended_state: Dict[str, float] = {}
_extended_state_lock = threading.Lock()


def _set_extended_state(key: str, value: float):
    global _extended_state
    with _extended_state_lock:
        _extended_state[key] = value


def _get_extended_state(key: str, default: float = 0.0) -> float:
    with _extended_state_lock:
        return _extended_state.get(key, default)


def get_shared_yolo_chain():
    global _shared_yolo_chain
    if _shared_yolo_chain is None:
        with _shared_yolo_chain_lock:
            if _shared_yolo_chain is None:
                _shared_yolo_chain = YOLOVisionChain(
                    confidence_thresh=0.25, render=False, auto_weights=True
                )
                _logger.info("[shared_vision] YOLOVisionChain 共享单例已创建")
    return _shared_yolo_chain


def get_shared_yolo_mgr():
    global _shared_yolo_mgr
    if _shared_yolo_mgr is None:
        with _shared_yolo_mgr_lock:
            if _shared_yolo_mgr is None:
                _shared_yolo_mgr = get_yolo_manager()
                _shared_yolo_mgr.discover()
                _logger.info("[shared_vision] YOLOWeightManager 共享单例已创建")
    return _shared_yolo_mgr


def get_shared_ensemble_result():
    mgr = get_shared_yolo_mgr()
    available = list(mgr._weights.keys())
    if len(available) >= 2:
        return mgr.ensemble(available, method="wsd")
    return None


_shared_tiandao_detector = None
_tiandao_detector_lock = threading.Lock()


def get_shared_cognitive_detector():
    global _shared_tiandao_detector
    if _shared_tiandao_detector is None:
        with _tiandao_detector_lock:
            if _shared_tiandao_detector is None:
                _td = get_service("tiandao_detector")
                if _td and "create_d2nano" in _td:
                    _shared_tiandao_detector = _td["create_d2nano"]()
                else:
                    _shared_tiandao_detector = None
                _logger.info("[shared_vision] TiandaoDetector(d2nano) 共享单例已创建")
    return _shared_tiandao_detector

get_shared_tiandao_detector = get_shared_cognitive_detector  # [品牌兼容] 旧名别名指向同一函数（见 configs/common/registries/symbol_concept_mapping.yaml）
