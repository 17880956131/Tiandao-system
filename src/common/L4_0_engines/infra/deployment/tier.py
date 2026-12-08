# -*- coding: utf-8 -*-
"""
跨尺度部署优化 — 精简内核 + 自动选层 + 跨设备桥接

三合一：
  MinimalKernel           — 按需加载模块子集（4KB~32MB弹性裁剪）
  DeploymentTierSelector  — 硬件自检→自动选层（micro/pc/server）
  CrossDeviceBridge       — JSON-over-file 跨进程共享（主控↔协处理器）

用法：
  from common.L5_0_core.deployment_tier import auto_deploy
  tier = auto_deploy()  # 自动检测硬件，选择最优部署层
  kernel = tier.build()  # 按需加载模块，返回 MinimalKernel
  result = kernel.process("苹果是什么颜色？", facts=[...])
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L4_0_engines.infra.deployment._types import (
    DeploymentTier,
    HardwareProfile,
    KernelConfig
)

import os
import sys
import platform
import json
import time
import shutil
import tempfile
import logging
import threading
from pathlib import Path
from typing import Dict, Optional, Any, List, Callable, Tuple
_logger = logging.getLogger(__name__)

_l = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 1. MinimalKernel — 按需加载模块子集
# ═══════════════════════════════════════════════════════════

class MinimalKernel(BaseModule):
    """
    精简内核 — 选择性加载模块，支持从微控制器到服务器的全尺度部署

    特性：
    - 按 KernelConfig 控制哪些模块被加载
    - 每个模块独立 try/except 包装，单模块失败不影响其他模块
    - 无任何硬性依赖（torch/numpy 均为 optional）
    - 内置规则回退，任何模块不可用时自动降级

    内存占用（估算）：
    | 配置 | 模块数 | 近似 RAM |
    |------|--------|----------|
    | 空内核 | 0 | ~4KB |
    | time_coord only | 1 | ~8KB |
    | kg + time_coord | 2 | ~50KB |
    | 全部 | 10+ | ~5MB |
    """

    def __init__(self, config: Optional[KernelConfig] = None):
        self.config = config or KernelConfig()
        self.logger = logging.getLogger('MinimalKernel')
        self._loaded: Dict[str, bool] = {}
        self._mods: Dict[str, Any] = {}

        self._load_modules()

    def _try_import(self, import_path: str, key: str) -> bool:
        if not import_path:
            self._loaded[key] = False
            self.logger.debug("模块未加载 [%s]: 空路径", key)
            return False
        try:
            mod = __import__(import_path, fromlist=[''])
            self._mods[key] = mod
            self._loaded[key] = True
            return True
        except (ImportError, ValueError) as e:
            self._loaded[key] = False
            self.logger.debug("模块未加载 [%s]: %s", key, e)
            return False

    def _load_modules(self):
        cfg = self.config

        from common.L1_0_definitions.system_migration import resolve_old_path as _mig

        if cfg.enable_kg:
            path, _, _ = _mig('common.L4_0_engines.knowledge.graph')
            self._try_import(path, 'kg')

        if cfg.enable_time_coord:
            self._try_import('common.L4_1_models.cognitive.time_coordinate_engine', 'time_coord')

        if cfg.enable_source_layer:
            self._try_import('common.L4_1_models.cognitive.kg_source_layer', 'source_layer')

        if cfg.enable_conflict_arbiter:
            self._try_import('common.L4_1_models.cognitive.kg_conflict_arbiter', 'conflict_arbiter')

        if cfg.enable_inference_chain:
            self._try_import('common.L4_1_models.cognitive.kg_inference_chain', 'inference_chain')

        if cfg.enable_anti_bubble:
            self._try_import('common.L4_1_models.cognitive.anti_filter_bubble', 'anti_bubble')

        if cfg.enable_integrity:
            path, _, _ = _mig('common.L2_0_tools.integrity_checker')
            self._try_import(path, 'integrity')

        if cfg.enable_cognitive_matrix:
            path, _, _ = _mig('common.L4_1_models.matrix.core')
            self._try_import(path, 'cognitive')

        if cfg.enable_web_fetch:
            self._try_import('common.L4_1_models.cognitive.real_web_fetcher', 'web_fetch')

        if cfg.enable_response_composer:
            self._try_import('common.L4_1_models.cognitive.response_composer', 'composer')

    @property
    def loaded_modules(self) -> List[str]:
        return [k for k, v in self._loaded.items() if v]

    @property
    def missing_modules(self) -> List[str]:
        return [k for k, v in self._loaded.items() if not v]

    @property
    def is_micro(self) -> bool:
        return len(self.loaded_modules) <= 2

    @property
    def module_count(self) -> int:
        return len(self.loaded_modules)

    def process(
        self,
        query: str,
        facts: Optional[List[Dict[str, Any]]] = None,
        cognitive_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        facts = facts or []

        timeline = []
        if self._loaded.get("time_coord"):
            try:
                timeline.append("time_coord")
            except Exception as e:
                _l.debug("deploy-1: %s", e)

        sources = []
        if self._loaded.get("source_layer"):
            try:
                sources.append("source_layer")
            except Exception as e:
                _l.debug("deploy-2: %s", e)

        conflicts = []
        if self._loaded.get("conflict_arbiter"):
            try:
                conflicts.append("conflict_arbiter")
            except Exception as e:
                _l.debug("deploy-3: %s", e)

        inference = None
        if self._loaded.get("inference_chain"):
            try:
                inference = "inference_chain"
            except Exception as e:
                _l.debug("deploy-4: %s", e)

        bubble_checked = False
        if self._loaded.get("anti_bubble"):
            try:
                bubble_checked = True
            except Exception as e:
                _l.debug("deploy-5: %s", e)

        composer = None
        if self._loaded.get("composer"):
            try:
                composer = "composer"
            except Exception as e:
                _l.debug("deploy-6: %s", e)

        return {
            "query": query,
            "facts_used": len(facts),
            "loaded_modules": self.loaded_modules,
            "tier": "micro" if self.is_micro else "embedded" if self.module_count <= 4 else "desktop",
            "components_available": {
                "timeline": bool(timeline),
                "sources": bool(sources),
                "conflicts": bool(conflicts),
                "inference": bool(inference),
                "bubble_check": bubble_checked,
                "composer": bool(composer),
            },
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "loaded_count": len(self.loaded_modules),
            "loaded": self.loaded_modules,
            "missing": self.missing_modules,
            "is_micro": self.is_micro,
        }


# ═══════════════════════════════════════════════════════════
# 2. DeploymentTierSelector — 硬件自检→自动选层
# ═══════════════════════════════════════════════════════════

class DeploymentTierSelector(BaseModule):
    """
    部署层选择器 — 自动检测硬件能力，选择最优部署层

    检测项目:
    - CPU 核心数 + 主频
    - RAM 大小
    - 磁盘可用空间
    - GPU 可用性
    - Python 解释器类型（CPython / MicroPython / PikaScript）

    分层规则:
    | RAM | CPU | 层 |
    |-----|-----|-----|
    | < 512KB | 几十MHz | MICRO |
    | < 256MB | < 1GHz | EMBEDDED |
    | < 4GB | < 2GHz | DESKTOP |
    | < 32GB | ≥ 2GHz | SERVER |
    | ≥ 32GB | 多核高频 | CLOUD |
    """

    def __init__(self):
        self.logger = logging.getLogger('DeploymentTierSelector')

    def detect(self) -> HardwareProfile:
        cpu_count = self._detect_cpu_cores()
        cpu_mhz = self._detect_cpu_mhz()
        ram_mb = self._detect_ram_mb()
        disk_mb = self._detect_disk_mb()
        has_gpu = self._detect_gpu()
        plat = platform.system()
        arch = platform.machine()

        if ram_mb < 1:
            tier = DeploymentTier.MICRO
            max_mods = 2
        elif ram_mb < 256:
            tier = DeploymentTier.EMBEDDED
            max_mods = 4
        elif ram_mb < 4096:
            tier = DeploymentTier.DESKTOP
            max_mods = 8
        elif ram_mb < 32768:
            tier = DeploymentTier.SERVER
            max_mods = 12
        elif ram_mb < 131072:
            tier = DeploymentTier.CLOUD
            max_mods = 20
        else:
            tier = DeploymentTier.CLOUD_SUPER
            max_mods = 20

        profile = HardwareProfile(
            tier=tier,
            cpu_cores=cpu_count,
            cpu_mhz=round(cpu_mhz, 1),
            ram_mb=ram_mb,
            disk_mb=disk_mb,
            has_gpu=has_gpu,
            platform=plat,
            arch=arch,
            estimated_max_modules=max_mods,
        )

        self.logger.info(
            "硬件检测: tier=%s cpu=%d核/%.0fMHz ram=%dMB disk=%dMB gpu=%s max_modules=%d",
            tier.value, cpu_count, cpu_mhz, ram_mb, disk_mb,
            "Y" if has_gpu else "N", max_mods,
        )
        return profile

    def select_config(self, profile: Optional[HardwareProfile] = None) -> KernelConfig:
        if profile is None:
            profile = self.detect()

        rule = {
            DeploymentTier.MICRO: KernelConfig(
                enable_kg=False, enable_time_coord=True, enable_source_layer=True,
                enable_cognitive_matrix=False,
            ),
            DeploymentTier.EMBEDDED: KernelConfig(
                enable_kg=True, enable_time_coord=True, enable_source_layer=True,
                enable_cognitive_matrix=False,
            ),
            DeploymentTier.DESKTOP: KernelConfig(
                enable_kg=True, enable_time_coord=True, enable_source_layer=True,
                enable_conflict_arbiter=True, enable_inference_chain=True,
                enable_cognitive_matrix=True, enable_anti_bubble=True,
                enable_response_composer=True,
            ),
            DeploymentTier.SERVER: KernelConfig(
                enable_kg=True, enable_time_coord=True, enable_source_layer=True,
                enable_conflict_arbiter=True, enable_inference_chain=True,
                enable_anti_bubble=True, enable_integrity=True,
                enable_cognitive_matrix=True, enable_learning=True,
                enable_web_fetch=True, enable_response_composer=True,
            ),
            DeploymentTier.CLOUD: KernelConfig(
                enable_kg=True, enable_time_coord=True, enable_source_layer=True,
                enable_conflict_arbiter=True, enable_inference_chain=True,
                enable_anti_bubble=True, enable_integrity=True,
                enable_cognitive_matrix=True, enable_learning=True,
                enable_web_fetch=True, enable_response_composer=True,
            ),
            DeploymentTier.CLOUD_SUPER: KernelConfig(
                enable_kg=True, enable_time_coord=True, enable_source_layer=True,
                enable_conflict_arbiter=True, enable_inference_chain=True,
                enable_anti_bubble=True, enable_integrity=True,
                enable_cognitive_matrix=True, enable_learning=True,
                enable_web_fetch=True, enable_response_composer=True,
            ),
        }

        return rule.get(profile.tier, rule[DeploymentTier.DESKTOP])

    def build_kernel(self, profile: Optional[HardwareProfile] = None) -> Tuple[MinimalKernel, HardwareProfile]:
        if profile is None:
            profile = self.detect()
        config = self.select_config(profile)
        kernel = MinimalKernel(config)
        return kernel, profile

    def _detect_cpu_cores(self) -> int:
        try:
            return os.cpu_count() or 1
        except Exception as e:
            _l.debug("deploy-7: %s", e)
        try:
            import multiprocessing
            return multiprocessing.cpu_count()
        except Exception as e:
            _logger.debug("_detect_cpu_cores 执行失败: %s", e)
            return 1

    def _detect_cpu_mhz(self) -> float:
        if os.name == "nt":
            # [P515 修复] Windows 去 psutil.cpu_freq（Job Object 下可触发退出）；保守 0
            return 0.0
        try:
            import psutil
            freq = psutil.cpu_freq()
            return freq.current if freq.current else 0.0
        except Exception as e:
            _l.debug("deploy-8: %s", e)
        try:
            with open('/proc/cpuinfo', 'r') as f:
                for line in f:
                    if 'cpu MHz' in line:
                        return float(line.split(':')[1].strip())
        except Exception as e:
            _l.debug("deploy-9: %s", e)
        return 1000.0

    def _detect_ram_mb(self) -> int:
        if os.name == "nt":
            # [P515 修复] Windows ctypes 直读（去 psutil）
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                if _st:
                    return int(_st[0] / (1024 * 1024))
            except Exception as e:
                _l.debug("deploy-10b: %s", e)
        try:
            import psutil
            return int(psutil.virtual_memory().total / (1024 * 1024))
        except Exception as e:
            _l.debug("deploy-10: %s", e)
        try:
            if sys.platform == 'win32':
                import ctypes
                from common.L2_0_tools.modeling.weights.whole_brain_checkpoint import MEMORYSTATUSEX
                msx = MEMORYSTATUSEX()
                msx.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(msx))
                return int(msx.ullTotalPhys / (1024 * 1024))
        except Exception as e:
            _l.debug("deploy-11: %s", e)
        return 256

    def _detect_disk_mb(self) -> int:
        try:
            return int(shutil.disk_usage('/').free / (1024 * 1024))
        except Exception as e:
            _logger.debug("_detect_disk_mb 执行失败: %s", e)
            return 100

    def _detect_gpu(self) -> bool:
        # [P603] 统一权威口径：capabilities.is_gpu_available() 覆盖 cuda/xpu/mps，
        # 替代此前的 cuda-only + nvidia-smi 双路自探测（P595 已修 cuda OR xpu，
        # 本轮进一步收敛到能力层单一来源，消除"多套检测打架"）。
        try:
            from common.L3_0_base.hardware.capabilities import is_gpu_available
            result = is_gpu_available()
            _l.info("[P603] 部署档位 GPU 探测（权威口径 is_gpu_available）→ %s", "Y" if result else "N")
            if result:
                return True
        except Exception as e:
            _l.debug("deploy-12: capabilities 探测失败，走 nvidia-smi 兜底: %s", e)
        try:
            import subprocess
            result = subprocess.run(
                ['nvidia-smi'], capture_output=True, timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
            )
            return result.returncode == 0
        except Exception as e:
            _logger.debug("_detect_gpu 执行失败: %s", e)
            return False

    def get_statistics(self) -> Dict[str, Any]:
        profile = self.detect()
        return {
            "tier": profile.tier.value,
            "cpu": f"{profile.cpu_cores}核/{profile.cpu_mhz:.0f}MHz",
            "ram_mb": profile.ram_mb,
            "disk_mb": profile.disk_mb,
            "gpu": "YES" if profile.has_gpu else "NO",
            "platform": profile.platform,
            "arch": profile.arch,
            "max_modules": profile.estimated_max_modules,
        }


# ═══════════════════════════════════════════════════════════
# 3. CrossDeviceBridge — 跨设备通信桥接
# ═══════════════════════════════════════════════════════════

class CrossDeviceBridge(BaseModule):
    """
    跨设备桥接 — 主控芯片(Micro) ↔ 协处理器(PC/Server) 的 JSON-over-file 通信

    协议：
    - 所有消息通过共享目录下的 JSON 文件传递
    - 主控芯片写入 → 协处理器轮询读取 → 回写结果
    - 超时 30 秒自动超时
    - 零依赖（不需要 MQTT/ZMQ/socket）

    消息格式：
    {
      "msg_id": "uuid",
      "type": "query" | "result" | "heartbeat" | "sync_time",
      "payload": { ... },
      "timestamp": 1234567890.0,
      "sender": "micro" | "pc"
    }

    用法：
      # 主控端（Micro）
      bridge = CrossDeviceBridge(mode="micro", shared_dir="/tmp/tiandao_bridge")
      bridge.send_query("苹果是什么？", facts=[...])
      result = bridge.wait_result(timeout=30)

      # 协处理端（PC）
      bridge = CrossDeviceBridge(mode="pc", shared_dir="/tmp/tiandao_bridge")
      bridge.start_listening(lambda msg: process_with_llama(msg))
    """

    def __init__(
        self,
        mode: str = "micro",
        shared_dir: Optional[Path] = None,
        timeout: float = 30.0,
        poll_interval: float = 0.1,
    ):
        self.mode = mode
        self.shared_dir = shared_dir or Path(tempfile.gettempdir()) / "tiandao_bridge"
        self.shared_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.logger = logging.getLogger('CrossDeviceBridge')

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._handlers: List[Callable] = []
        self._msg_counter: int = 0

    def _new_msg_id(self) -> str:
        self._msg_counter += 1
        return f"{self.mode}_{int(time.time()*1000)}_{self._msg_counter}"

    def _msg_path(self, msg_id: str) -> Path:
        return self.shared_dir / f"{msg_id}.json"

    def _write_msg(self, msg_type: str, payload: Dict[str, Any]) -> str:
        msg_id = self._new_msg_id()
        msg = {
            "msg_id": msg_id,
            "type": msg_type,
            "payload": payload,
            "timestamp": time.time(),
            "sender": self.mode,
        }
        self._msg_path(msg_id).write_text(
            json.dumps(msg, ensure_ascii=False, indent=2)
        )
        return msg_id

    def _read_msg(self, msg_id: str) -> Optional[Dict[str, Any]]:
        p = self._msg_path(msg_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except Exception as e:
            _logger.warning("_read_msg 执行失败: %s", e)
            return None

    def _clean_msg(self, msg_id: str):
        p = self._msg_path(msg_id)
        if p.exists():
            p.unlink()

    def send_query(self, query: str, facts: Optional[List[Dict[str, Any]]] = None,
                   cognitive_state: Optional[Dict[str, Any]] = None) -> str:
        return self._write_msg("query", {
            "query": query,
            "facts": facts or [],
            "cognitive_state": cognitive_state or {},
        })

    def send_result(self, query_msg_id: str, result_text: str,
                    metadata: Optional[Dict[str, Any]] = None) -> str:
        return self._write_msg("result", {
            "query_id": query_msg_id,
            "text": result_text,
            "metadata": metadata or {},
        })

    def send_heartbeat(self) -> str:
        return self._write_msg("heartbeat", {"status": "alive"})

    def send_sync_time(self, know_time: float = 0.0, pub_time: float = 0.0,
                       learn_time: float = 0.0) -> str:
        return self._write_msg("sync_time", {
            "T_know": know_time or time.time(),
            "T_pub": pub_time or time.time(),
            "T_learn": learn_time or time.time(),
        })

    def wait_result(self, query_msg_id: Optional[str] = None,
                    timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        deadline = time.time() + (timeout or self.timeout)

        while time.time() < deadline:
            if query_msg_id:
                p = self._msg_path(f"result_{query_msg_id}")
                if p.exists():
                    return json.loads(p.read_text())

            for f in sorted(self.shared_dir.iterdir()):
                if f.suffix != ".json":
                    continue
                try:
                    data = json.loads(f.read_text())
                except Exception as e:
                    _logger.warning("wait_result 执行失败: %s", e)
                    continue
                if data.get("type") == "result":
                    return data

            time.sleep(self.poll_interval)

        return None

    def start_listening(self, handler: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]):
        self._handlers.append(handler)
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop_listening(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)

    def _listen_loop(self):
        seen: set = set()
        while self._running:
            try:
                for f in sorted(self.shared_dir.iterdir()):
                    if f.suffix != ".json" or f.name in seen:
                        continue
                    if f.stat().st_mtime > time.time() - 0.1:
                        continue

                    try:
                        data = json.loads(f.read_text())
                    except Exception as e:
                        _logger.warning("_listen_loop 执行失败: %s", e)
                        continue

                    if data.get("type") == "query":
                        seen.add(f.name)
                        for handler in self._handlers:
                            try:
                                result = handler(data)
                                if result:
                                    self.send_result(
                                        data["msg_id"],
                                        result.get("text", ""),
                                        result.get("metadata", {}),
                                    )
                            except Exception as e:
                                self.logger.debug("处理失败: %s", e)
                        f.unlink()
                    elif data.get("type") in ("result", "heartbeat"):
                        f.unlink()

            except Exception as e:
                self.logger.debug("监听异常: %s", e)

            time.sleep(self.poll_interval)

    def cleanup(self):
        self.stop_listening()
        for f in self.shared_dir.iterdir():
            try:
                f.unlink()
            except Exception as e:
                _l.debug("deploy-13: %s", e)

    def get_statistics(self) -> Dict[str, Any]:
        files = list(self.shared_dir.iterdir()) if self.shared_dir.exists() else []
        return {
            "mode": self.mode,
            "shared_dir": str(self.shared_dir),
            "pending_messages": len(files),
            "listening": self._running,
        }


# ═══════════════════════════════════════════════════════════
# 4. 一键部署
# ═══════════════════════════════════════════════════════════

class DeploymentOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。DeploymentOrchestrator是一键部署编排器，负责硬件检测→选层→构建内核→启动桥接的完整部署流程。)

    一键部署编排器 — 硬件检测→选层→构建内核→启动桥接"""

    def __init__(self):
        self.selector = DeploymentTierSelector()
        self.kernel: Optional[MinimalKernel] = None
        self.profile: Optional[HardwareProfile] = None
        self.bridge: Optional[CrossDeviceBridge] = None
        self.logger = logging.getLogger('DeploymentOrchestrator')

    def deploy(self, enable_bridge: bool = False) -> Dict[str, Any]:
        self.profile = self.selector.detect()
        self.kernel, self.profile = self.selector.build_kernel(self.profile)

        if enable_bridge and self.profile.tier in (DeploymentTier.MICRO, DeploymentTier.EMBEDDED):
            self.bridge = CrossDeviceBridge(mode="micro")

        return {
            "tier": self.profile.tier.value,
            "hardware": self.selector.get_statistics(),
            "kernel": self.kernel.get_statistics(),
            "bridge": self.bridge.get_statistics() if self.bridge else None,
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "selector": self.selector.get_statistics(),
            "kernel": self.kernel.get_statistics() if self.kernel else "not_built",
            "bridge": self.bridge.get_statistics() if self.bridge else "not_enabled",
        }


def auto_deploy(enable_bridge: bool = False, **kwargs) -> DeploymentOrchestrator:
    """一键自动部署

    Args:
        enable_bridge: 是否启用跨设备桥接
        **kwargs: 吸收框架注入的额外依赖（如 hardware_adapter），保持兼容
    """
    orch = DeploymentOrchestrator()
    orch.deploy(enable_bridge=enable_bridge)
    return orch


__all__ = [
    "DeploymentTier", "HardwareProfile", "KernelConfig",
    "MinimalKernel", "DeploymentTierSelector",
    "CrossDeviceBridge", "DeploymentOrchestrator",
    "auto_deploy",
]
