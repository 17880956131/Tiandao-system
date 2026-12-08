import time
import logging
from common.L1_0_definitions.brand import get_logger
import threading
from typing import Any, Dict, List, Optional, Callable

from common.L3_0_base import BaseModule
logger = get_logger("data_storagecollect.pusher")


class ModelUpdatePusher(BaseModule):
    def __init__(self):
        self._connected_clients: List[Any] = []
        self._lock = threading.Lock()
        self._update_history: List[Dict] = []
        self._latest_version = 0
        self._on_broadcast: Optional[Callable] = None
        logger.info("ModelUpdatePusher initialized")

    def set_broadcast_callback(self, callback: Callable[[str, Dict], None]) -> None:
        self._on_broadcast = callback

    def register_client(self, client_id: str) -> None:
        with self._lock:
            if client_id not in self._connected_clients:
                self._connected_clients.append(client_id)
                logger.debug("client registered: %s", client_id)

    def unregister_client(self, client_id: str) -> None:
        with self._lock:
            if client_id in self._connected_clients:
                self._connected_clients.remove(client_id)
                logger.debug("client unregistered: %s", client_id)

    def notify_model_updated(self, model_name: str, version: int,
                              patch_size: int = 0, details: Optional[Dict] = None) -> Dict[str, Any]:
        self._latest_version = version
        update_info = {
            "model_name": model_name,
            "version": version,
            "patch_size": patch_size,
            "timestamp": int(time.time() * 1000),
            "details": details or {},
        }
        with self._lock:
            self._update_history.append(update_info)
            if len(self._update_history) > 100:
                self._update_history = self._update_history[-50:]
            client_count = len(self._connected_clients)
        if self._on_broadcast:
            try:
                self._on_broadcast("model_updated", update_info)
            except Exception as e:
                logger.warning("notify_model_updated 执行失败: %s", e)
                logger.exception("broadcast error")
        logger.info("model_updated: %s v%d → %d clients", model_name, version, client_count)
        return update_info

    def get_patch_data(self, model_name: str, from_version: int) -> Dict[str, Any]:
        return {
            "model_name": model_name,
            "from_version": from_version,
            "to_version": self._latest_version,
            "status": "ready",
            "timestamp": int(time.time() * 1000),
        }

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "connected_clients": len(self._connected_clients),
                "latest_version": self._latest_version,
                "update_count": len(self._update_history),
            }

    def get_connected_clients(self) -> List[str]:
        with self._lock:
            return list(self._connected_clients)
