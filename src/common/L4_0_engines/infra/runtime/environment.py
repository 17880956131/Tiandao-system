from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from common.L1_0_definitions.constants.path_constants import resolve

from ._types import ResourceHandle

logger = logging.getLogger(__name__)


class ResourceArbiter(BaseModule):
    _resources: Dict[str, ResourceHandle]
    _exclusive_owners: Set[str]
    _lock: threading.RLock

    def __init__(self):
        self._resources = {}
        self._exclusive_owners = set()
        self._lock = threading.RLock()
        self._counter = 0

    def acquire(self, resource: str, *, exclusive: bool = True) -> ResourceHandle:
        with self._lock:
            if exclusive and resource in self._exclusive_owners:
                raise RuntimeError(
                    f"Exclusive resource '{resource}' is already acquired"
                )
            self._counter += 1
            handle = ResourceHandle(resource=resource, exclusive=exclusive, token_id=self._counter)
            self._resources[resource] = handle
            if exclusive:
                self._exclusive_owners.add(resource)
            logger.debug("[ResourceArbiter] acquire %s (token=%d, exclusive=%s)",
                         resource, self._counter, exclusive)
            return handle

    def release(self, handle: ResourceHandle) -> None:
        with self._lock:
            existing = self._resources.get(handle.resource)
            if existing is not None and existing.token_id == handle.token_id:
                del self._resources[handle.resource]
                if handle.exclusive:
                    self._exclusive_owners.discard(handle.resource)
                logger.debug("[ResourceArbiter] release %s (token=%d)", handle.resource, handle.token_id)

    def is_acquired(self, resource: str) -> bool:
        with self._lock:
            return resource in self._resources

    def list_acquired(self) -> List[str]:
        with self._lock:
            return list(self._resources.keys())


class SystemAssetResolver(BaseModule):
    FONT_FAMILIES: Dict[str, List[str]] = {
        "mono": [
            "consola.ttf",
            "Consolas.ttf",
            "cour.ttf",
            "Courier New.ttf",
            "DejaVuSansMono.ttf",
            "LiberationMono-Regular.ttf",
        ],
        "sans": [
            "Arial.ttf",
            "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf",
        ],
        "cjk": [
            "simhei.ttf",
            "msyh.ttf",
            "NotoSansCJK-Regular.ttc",
            "DroidSansFallback.ttf",
        ],
    }
    FONT_SEARCH_PATHS: List[str]

    _registry: Dict[str, str]

    def __init__(self):
        self.FONT_SEARCH_PATHS = [
            ".",
            os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\Fonts",
            "/usr/share/fonts/truetype",
            "/usr/share/fonts",
            "/System/Library/Fonts",
            "/Library/Fonts",
        ]
        self._registry = self._build_default_registry()
        self._font_cache: Dict[Tuple[str, int], Any] = {}

    def _build_default_registry(self) -> Dict[str, str]:
        return {
            "weights": str(resolve('data_weights_dir', 'data/weights')),
            "weights_current": str(resolve('data_weights_dir', 'data/weights')) + "/current",
            "datasets": str(resolve('data_root', 'data')),
            "configs": str(resolve('config_root', 'configs')),
            "logs": str(resolve('logs_root', 'logs')),
            "backups": str(resolve('backups_root', 'backups')),
            "scripts": str(resolve('script_root', 'scripts')),
        }

    def resolve_path(self, asset_type: str) -> str:
        if asset_type in self._registry:
            return self._registry[asset_type]
        return os.path.join(".", asset_type)

    def resolve_font(self, family: str, size: int) -> Any:
        from PIL import ImageFont

        cache_key = (family, size)
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]

        candidates = self.FONT_FAMILIES.get(family, self.FONT_FAMILIES["mono"])

        for font_name in candidates:
            for search_dir in self.FONT_SEARCH_PATHS:
                path = os.path.join(search_dir, font_name)
                if os.path.isfile(path):
                    try:
                        font = ImageFont.truetype(path, size)
                        self._font_cache[cache_key] = font
                        return font
                    except Exception as e:
                        logger.warning("resolve_font 执行失败: %s", e)
                        get_logger("runtime").debug('循环跳过: %s', traceback.format_exc()[-120:])
                        continue

            try:
                font = ImageFont.truetype(font_name, size)
                self._font_cache[cache_key] = font
                return font
            except Exception as e:
                logger.warning("resolve_font 执行失败: %s", e)
                get_logger("runtime").debug('循环跳过: %s', traceback.format_exc()[-120:])
                continue

        try:
            font = ImageFont.load_default()
        except Exception as e:
            logger.warning("resolve_font 执行失败: %s", e)
            font = None
        self._font_cache[cache_key] = font
        return font

    def get_platform_info(self) -> Dict[str, str]:
        return {
            "os": os.name,
            "platform": sys.platform,
            "font_search_paths": self.FONT_SEARCH_PATHS,
        }


class HealthAggregator(BaseModule):
    _providers: Dict[str, Callable[[], Dict[str, Any]]]

    def __init__(self):
        self._providers = {}

    def register_provider(self, name: str, provider: Callable[[], Dict[str, Any]]) -> None:
        self._providers[name] = provider

    def unregister_provider(self, name: str) -> None:
        self._providers.pop(name, None)

    def collect_all(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for name, provider in list(self._providers.items()):
            try:
                entry = provider()
                if "name" not in entry:
                    entry["name"] = name
                entry.setdefault("status", "unknown")
                results.append(entry)
            except Exception as exc:
                results.append({
                    "name": name,
                    "status": "error",
                    "reason": str(exc)[:200],
                })
        return results

    def push_to_telemetry(self) -> None:
        try:
            from common.L2_0_tools.training.telemetry import get_telemetry
            snapshot = self.collect_all()
            get_telemetry()._snapshot.system_health = snapshot
        except Exception as e:
            logger.warning("push_to_telemetry 执行失败: %s", e)

    def _patch_telemetry_snapshot(self) -> None:
        try:
            from common.L2_0_tools.training.telemetry import TelemetrySnapshot
            if not hasattr(TelemetrySnapshot, "system_health"):
                TelemetrySnapshot.system_health = []
        except Exception as e:
            logger.warning("_patch_telemetry_snapshot 执行失败: %s", e)


class ServiceWatchdog(BaseModule):
    _watched: Dict[str, threading.Thread]
    _alive: Dict[str, bool]

    def __init__(self):
        self._watched = {}
        self._alive = {}
        self._lock = threading.Lock()

    def watch(
        self,
        name: str,
        check_fn: Callable[[], bool],
        restart_fn: Callable[[], None],
        *,
        interval_s: float = 5.0,
    ) -> None:
        with self._lock:
            if name in self._watched:
                return
            self._alive[name] = True

            def _loop():
                while self._alive.get(name, False):
                    try:
                        if not check_fn():
                            logger.warning("[Watchdog] %s 异常，尝试重启", name)
                            try:
                                restart_fn()
                            except Exception as exc:
                                logger.error("[Watchdog] %s 重启失败: %s", name, str(exc)[:120])
                    except Exception as exc:
                        logger.error("[Watchdog] %s 检查失败: %s", name, str(exc)[:120])
                    time.sleep(interval_s)

            t = threading.Thread(target=_loop, daemon=True, name=f"watchdog-{name}")
            t.start()
            self._watched[name] = t

    def unwatch(self, name: str) -> None:
        with self._lock:
            self._alive[name] = False
            self._watched.pop(name, None)

    def get_watched_services(self) -> List[str]:
        with self._lock:
            return list(self._watched.keys())


class RuntimeEnvironment(BaseModule):
    _arbiter: Optional[ResourceArbiter]
    _resolver: Optional[SystemAssetResolver]
    _health: Optional[HealthAggregator]
    _watchdog: Optional[ServiceWatchdog]
    _booted: bool

    def __init__(self):
        self._arbiter = None
        self._resolver = None
        self._health = None
        self._watchdog = None
        self._booted = False

    def boot(self, *, enable_watchdog: bool = True) -> None:
        if self._booted:
            return
        self._arbiter = ResourceArbiter()
        self._resolver = SystemAssetResolver()
        self._health = HealthAggregator()
        if enable_watchdog:
            self._watchdog = ServiceWatchdog()
        self._booted = True
        logger.info("[RuntimeEnv] 运行时环境已启动 arbiter=%s resolver=%s health=%s watchdog=%s",
                    bool(self._arbiter), bool(self._resolver), bool(self._health), bool(self._watchdog))

    def shutdown(self) -> None:
        if self._watchdog is not None:
            for name in list(self._watchdog.get_watched_services()):
                self._watchdog.unwatch(name)
        if self._arbiter is not None:
            for resource in list(self._arbiter.list_acquired()):
                try:
                    handle = self._arbiter._resources.get(resource)
                    if handle:
                        self._arbiter.release(handle)
                except Exception as e:
                    logger.warning("shutdown 执行失败: %s", e)
        self._booted = False
        logger.info("[RuntimeEnv] 运行时环境已关闭")

    def get_arbiter(self) -> Optional[ResourceArbiter]:
        return self._arbiter

    def get_resolver(self) -> Optional[SystemAssetResolver]:
        return self._resolver

    def get_health(self) -> Optional[HealthAggregator]:
        return self._health

    def get_watchdog(self) -> Optional[ServiceWatchdog]:
        return self._watchdog


_RUNTIME: Optional[RuntimeEnvironment] = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime() -> RuntimeEnvironment:
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = RuntimeEnvironment()
    return _RUNTIME


def reset_runtime() -> None:
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is not None:
            _RUNTIME.shutdown()
        _RUNTIME = None
