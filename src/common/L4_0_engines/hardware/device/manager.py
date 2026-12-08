# -*- coding: utf-8 -*-
r"""
设备管理器 — 动态硬件发现 + 能力分配 + 训练管线绑定

数据流:
  configs/common/hardware/device_manager.yaml → DeviceManager.initialize()
    → scan_all() → 探测每个设备 (真实/降级)
      → assign_to_pipelines() → 训练管线获取所需设备
        → get_active_device(capability) → capture_sensory 使用

用法:
  dm = DeviceManager()
  dm.initialize()
  cam = dm.get_active_device("vision")
  feat = cam.capture() if cam else generate_synthetic()
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

from common.L1_0_definitions.constants.path_constants import (
    config_get as configuration_get,
    resolve
)
from common.L1_0_definitions.config.camera_config import open_camera_silently

from ._types import ManagedDevice, PipelineBinding

logger = logging.getLogger("DeviceManager")


class DeviceManager(BaseModule):
    r"""
    动态设备管理器

    层叠优先级:
      1. 真实物理设备 (camera_front, microphone_main)
      2. 备用设备 (camera_0, microphone_0)
      3. 虚拟设备 (virtual_camera, virtual_microphone)
      4. 完全不连接 → None
    """

    SESSION_TIER_ORDER = ["vision", "audio_input", "audio_output",
                           "compute", "perception", "input"]

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            try:
                from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
                config_path = str(PROJECT_ROOT / "configs" / "device_manager.yaml")
            except Exception as e:
                logger.debug("__init__ 执行失败: %s", e)
                config_path = str(
                    Path(__file__).resolve().parent.parent.parent.parent
                    / "configs" / "device_manager.yaml"
            )
        self._config_path = config_path
        self._config: Dict[str, Any] = {}
        self._devices: Dict[str, ManagedDevice] = {}
        self._pipelines: Dict[str, PipelineBinding] = {}
        self._capability_map: Dict[str, List[str]] = {}
        self._profile: str = "daytime"
        self._scanning = False
        self._ready = False

    # ── 初始化 ──

    def initialize(self) -> Dict[str, Any]:
        """加载配置 → 扫描设备 → 绑定管线 → 返回状态报告"""
        t0 = time.time()
        report: Dict[str, Any] = {
            "config_loaded": False, "devices_found": 0,
            "pipelines_bound": 0, "errors": [], "ready": False,
        }

        # 加载配置
        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f) or {}
            report["config_loaded"] = True
        except Exception as e:
            report["errors"].append(f"配置加载失败: {e}")
            return report

        # 扫描设备
        devices_config = self._config.get("devices", {})
        for device_id, cfg in devices_config.items():
            info = self._probe_device(device_id, cfg)
            self._devices[device_id] = info
            if info.status == "active":
                report["devices_found"] += 1

        # 构建能力分层映射
        tiers = self._config.get("capability_tiers", {})
        for tier_name, device_ids in tiers.items():
            self._capability_map[tier_name] = [
                d for d in device_ids
                if d in self._devices and self._devices[d].status == "active"
            ]

        # 绑结训练管线
        pipelines_cfg = self._config.get("training_pipelines", {})
        for pipe_id, pipe_cfg in pipelines_cfg.items():
            binding = self._bind_pipeline(pipe_id, pipe_cfg)
            self._pipelines[pipe_id] = binding
            if binding.assigned_devices:
                report["pipelines_bound"] += 1

        self._ready = True
        report["ready"] = True
        report["duration_s"] = round(time.time() - t0, 2)

        logger.info(
            "[DeviceManager] 初始化完成: %d 设备, %d 管线 (%.1fs)",
            report["devices_found"], report["pipelines_bound"],
            report["duration_s"],
        )
        return report

    # ── 设备探测 ──

    def _probe_device(self, device_id: str,
                      cfg: Dict[str, Any]) -> ManagedDevice:
        info = ManagedDevice(
            device_id=device_id,
            device_type=cfg.get("type", "unknown"),
            driver=cfg.get("driver", "stub"),
            capabilities=cfg.get("capabilities", []),
            params=cfg.get("params", {}),
            status="pending",
            last_check=time.time(),
        )

        desired_status = cfg.get("status", "auto")
        if desired_status in ("disabled", "optional"):
            info.status = "stub"
            info.params["_virtual"] = True
            info.capability_level = self._infer_capability_level(info)
            return info

        driver_handlers: Dict[str, Callable] = {
            "opencv_camera": self._probe_camera_cv2,
            "stub_camera": self._probe_stub_camera,
            "sr_microphone": self._probe_microphone_sr,
            "stub_microphone": self._probe_stub_microphone,
            "pyttsx3_speaker": self._probe_speaker_tts,
            "stub_speaker": self._probe_stub_speaker,
            "numpy_cpu": self._probe_cpu_numpy,
            "torch_cuda": self._probe_gpu_cuda,
            "yolov8_vision": self._probe_vision_yolo,
            "pyautogui_touchpad": self._probe_touchpad,
            "virtual_keyboard": self._probe_stub_keyboard,
        }

        handler = driver_handlers.get(info.driver, self._probe_generic_stub)
        try:
            instance = handler(info)
            if instance is not None:
                info.instance = instance
                info.status = "active"
            else:
                info.status = "error"
                info.error = "驱动返回 None"
        except Exception as e:
            info.status = "error"
            info.error = str(e)[:100]

        info.capability_level = self._infer_capability_level(info)
        return info

    def _infer_capability_level(self, info: ManagedDevice) -> str:
        """根据探测结果推断设备能力等级 (H1)。

        规则:
          - 探测失败 (status == "error") → "degraded" (存在但不可用/性能下降)
          - 虚拟设备 / stub 驱动            → "stub" (占位/功能受限)
          - 其余 (active, 真实驱动)        → "full"
        """
        if info.status == "error":
            return "degraded"
        if info.params.get("_virtual") or "stub" in (info.driver or ""):
            return "stub"
        return "full"

    def _capability_score(self, level: str) -> int:
        """设备能力等级权重: full > degraded > stub (H1 选择加权)。"""
        return {"full": 3, "degraded": 2, "stub": 1}.get(level, 2)

    # ── 具体探测方法 ──

    def _probe_camera_cv2(self, info: ManagedDevice) -> Optional[Any]:
        import cv2
        idx = info.params.get("device_index", 0)

        cap = open_camera_silently(idx)
        if cap is not None and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                info.params["_backend"] = "DSHOW"
                info.params["_actual_shape"] = frame.shape
                logger.info("[DeviceManager] 摄像头 %s 就绪 (DSHOW, %s)",
                            info.device_id, frame.shape)
                cap.release()
                import time as _t; _t.sleep(0.1)
                return type("CameraDescriptor", (), {
                    "device_index": idx,
                    "backend": "DSHOW",
                    "backend_id": cv2.CAP_DSHOW,
                    "shape": frame.shape,
                    "is_opened": True,
                    "params": info.params,
                })()
            cap.release()
            import time as _t; _t.sleep(0.1)
        elif cap is not None:
            cap.release()
            import time as _t; _t.sleep(0.1)

        for scan_idx in range(5):
            if scan_idx == idx:
                continue
            cap = open_camera_silently(scan_idx)

            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    info.params["_backend"] = "DSHOW"
                    info.params["_actual_shape"] = frame.shape
                    info.params["device_index"] = scan_idx
                    logger.info("[DeviceManager] 摄像头自动扫描: idx=%d→%d (DSHOW, %s)",
                                idx, scan_idx, frame.shape)
                    cap.release()
                    import time as _t; _t.sleep(0.1)
                    return type("CameraDescriptor", (), {
                        "device_index": scan_idx,
                        "backend": "DSHOW",
                        "backend_id": cv2.CAP_DSHOW,
                        "shape": frame.shape,
                        "is_opened": True,
                        "params": info.params,
                    })()
                cap.release()
                import time as _t; _t.sleep(0.1)
            elif cap is not None:
                cap.release()
                import time as _t; _t.sleep(0.1)

        logger.info("[DeviceManager] 摄像头 %s 不可用", info.device_id)
        return None

    def _probe_stub_camera(self, info: ManagedDevice) -> Optional[Any]:
        info.params["_virtual"] = True
        return type("StubCamera", (), {
            "read": lambda: (True, np.random.randint(
                0, 60, (240, 320, 3), dtype=np.uint8)),
            "isOpened": lambda: True,
            "release": lambda: None,
            "get": lambda self, prop: 320 if "WIDTH" in str(prop) else 240,
        })()

    def _probe_microphone_sr(self, info: ManagedDevice) -> Optional[Any]:
        try:
            import speech_recognition as sr
            mics = sr.Microphone.list_microphone_names()
            if mics:
                info.params["_mic_names"] = mics[:3]
                return {"recognizer": None, "device_index": info.params.get("device_index", 0)}
            return None
        except Exception as e:
            logger.debug("_probe_microphone_sr 执行失败: %s", e)
            return None

    def _probe_stub_microphone(self, info: ManagedDevice) -> Optional[Any]:
        info.params["_virtual"] = True
        return {"stub": True}

    def _probe_speaker_tts(self, info: ManagedDevice) -> Optional[Any]:
        info.params["_virtual"] = False
        info.params["_voices"] = 0
        return {"backend": "pyttsx3", "stub": False}

    def _probe_stub_speaker(self, info: ManagedDevice) -> Optional[Any]:
        info.params["_virtual"] = True
        return {"stub": True}

    def _probe_cpu_numpy(self, info: ManagedDevice) -> Optional[Any]:
        import multiprocessing
        info.params["cores_total"] = multiprocessing.cpu_count()
        return {"backend": "numpy", "cores": info.params["cores_total"]}

    def _probe_gpu_cuda(self, info: ManagedDevice) -> Optional[Any]:
        """GPU 计算设备探测：cuda → xpu（角色注册表驱动的自适应，L8 兜底 None）。

        [DeviceRole 2026-08-15] 计算能力层打通角色注册表 + detect_compute 降级链，
        不再只认 cuda（Arc GPU 经 xpu 后端接入）。
        """
        try:
            import torch
            if torch.cuda.is_available():
                info.params["device_count"] = torch.cuda.device_count()
                info.params["device_name"] = torch.cuda.get_device_name(0)
                info.params["backend"] = "cuda"
                return {"backend": "cuda", "device": torch.device("cuda:0")}
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                info.params["device_count"] = torch.xpu.device_count()
                info.params["device_name"] = torch.xpu.get_device_name(0)
                info.params["backend"] = "xpu"
                return {"backend": "xpu", "device": torch.device("xpu:0")}
            return None
        except ImportError as e:
            logger.debug("_probe_gpu_cuda 执行失败: %s", e)
            return None

    def _probe_vision_yolo(self, info: ManagedDevice) -> Optional[Any]:
        if info.params.get("_virtual"):
            return {"stub": True}
        return {"loaded": True}

    def _probe_touchpad(self, info: ManagedDevice) -> Optional[Any]:
        try:
            import pyautogui
            pos = pyautogui.position()
            info.params["_screen_size"] = pyautogui.size()
            return {"backend": "pyautogui"}
        except Exception as e:
            logger.debug("_probe_touchpad 执行失败: %s", e)
            return None

    def _probe_stub_keyboard(self, info: ManagedDevice) -> Optional[Any]:
        return {"stub": True}

    def _probe_generic_stub(self, info: ManagedDevice) -> Optional[Any]:
        return {"stub": True, "reason": f"no probe for {info.driver}"}

    # ── 管线绑定 ──

    def _bind_pipeline(self, pipe_id: str,
                       cfg: Dict[str, Any]) -> PipelineBinding:
        required = cfg.get("requires", [])
        preferred = cfg.get("preferred_devices", [])
        fallback_ids = cfg.get("fallback_devices", [])
        if isinstance(fallback_ids, str):
            fallback_ids = [fallback_ids]

        binding = PipelineBinding(
            pipeline_id=pipe_id,
            required_types=required,
            preferred_devices=preferred,
            fallback_devices=fallback_ids,
        )

        # 为每个需要的类型分配最佳设备
        for cap_type in required:
            assigned = self._pick_best_device(cap_type, preferred, fallback_ids)
            if assigned:
                binding.assigned_devices[cap_type] = assigned
                logger.debug("[DeviceManager] 管线 %s.%s → %s",
                            pipe_id, cap_type, assigned.device_id)

        return binding

    def _pick_best_device(self, cap_type: str,
                          preferred: List[str],
                          fallbacks: List[str]) -> Optional[ManagedDevice]:
        # [DeviceRole 2026-08-15] compute 能力层特例：优先用角色注册表解析
        # 真实 torch 设备（xpu→cuda→cpu 降级链），再映射回 gpu_cuda/cpu_primary
        # 设备条目（配置驱动；注册表不可用 → 回退下方原通用逻辑零回归）。
        if cap_type == "compute":
            try:
                from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
                from common.L2_0_tools.hardware.compute_probe import detect_compute
                resolver = DeviceRoleResolver.get_instance()
                # 取训练主图角色作为算力参考（concept_decoder 首选 GPU）
                dev = resolver.resolve("training.concept_decoder")
                probe = detect_compute(dev)
                chosen = probe.get("chosen", "cpu")
                cand = "gpu_cuda" if chosen in ("cuda", "xpu", "mps") else "cpu_primary"
                info = self._devices.get(cand)
                if info is not None and info.status == "active":
                    import torch
                    info.params["backend"] = chosen
                    info.params["device"] = str(torch.device(chosen))
                    return info
            except Exception as e:  # noqa: BLE001 — L8 回退原逻辑
                logger.debug("_pick_best_device 执行失败: %s", e)
        tier = self._capability_map.get(cap_type, [])

        # 第一遍: 优先设备中找活跃的 (H1: 按 capability_level 加权取最优)
        best = self._pick_highest([self._devices.get(dev_id) for dev_id in preferred],
                                  lambda info: info.status == "active" and info.device_id in tier)
        if best is not None:
            return best

        # 第二遍: 能力层中找活跃的
        best = self._pick_highest([self._devices.get(dev_id) for dev_id in tier],
                                  lambda info: info.status == "active")
        if best is not None:
            return best

        # 第三遍: 回退设备
        best = self._pick_highest([self._devices.get(fb) for fb in fallbacks],
                                  lambda info: info.status == "active")
        if best is not None:
            return best

        # 第四遍: 任意同类型设备
        candidates = []
        for did, info in self._devices.items():
            if (info.device_type == cap_type or
                    (cap_type in ("vision", "camera") and info.device_type == "camera")):
                candidates.append(info)
        return self._pick_highest(candidates, lambda info: info.status == "active")

    def _pick_highest(self, candidates: List[Optional[ManagedDevice]],
                      predicate: Callable[[ManagedDevice], bool]) -> Optional[ManagedDevice]:
        """在同层候选集中按 capability_level 权重选择最优设备 (H1)。

        权重相同(如全 full)时返回首个满足条件的候选, 保持原有零回归行为。
        """
        best: Optional[ManagedDevice] = None
        best_score = -1
        for info in candidates:
            if info is None or not predicate(info):
                continue
            score = self._capability_score(info.capability_level)
            if score > best_score:
                best, best_score = info, score
        return best

    # ── 公共接口 ──

    def get_active_device_info(self, capability: str) -> Optional[ManagedDevice]:
        """获取能力类型对应的活跃设备描述 (含参数, 不含 opencv 句柄)"""
        tier = self._capability_map.get(capability, [])
        for dev_id in tier:
            info = self._devices.get(dev_id)
            if info and info.status == "active":
                return info
        # 回退: 直接按设备类型搜索
        for dev_id, info in self._devices.items():
            if info.status == "active" and capability in (info.capabilities or []):
                return info
        return None

    def get_best_camera_config(self) -> Dict[str, Any]:
        """返回最佳可用摄像头的配置 (供 UnifiedHardwarePool 使用)

        返回:
          {device_id, device_index, shape: (H,W,C), backend, backend_id, fps}
          或 {} 如果无可用摄像头
        """
        info = self.get_active_device_info("vision")
        if info is None:
            for dev_id, dev in self._devices.items():
                if dev.status == "active" and dev.device_type == "camera":
                    info = dev
                    break
        if info is None:
            return {}
        cfg: Dict[str, Any] = {
            "device_id": info.device_id,
            "device_index": info.params.get("device_index", 0),
        }
        shape = info.params.get("_actual_shape")
        if shape is not None and len(shape) == 3:
            cfg["shape"] = tuple(shape)
        backend = info.params.get("_backend", "DSHOW")
        cfg["backend"] = backend
        cfg["fps"] = info.params.get("fps", 15)
        return cfg

    def get_active_device(self, capability: str) -> Optional[Any]:
        """获取能力类型对应的活跃设备实例"""
        tier = self._capability_map.get(capability, [])
        for dev_id in tier:
            info = self._devices.get(dev_id)
            if info and info.status == "active":
                return info.instance
        return None

    def get_pipeline_devices(self,
                             pipeline_id: str) -> Dict[str, ManagedDevice]:
        """获取管线绑定的设备"""
        binding = self._pipelines.get(pipeline_id)
        if binding:
            return binding.assigned_devices
        return {}

    def capture_from_vision(self) -> Optional[np.ndarray]:
        """从视觉设备捕获一帧 (训练用)"""
        cap = self.get_active_device("vision")
        if cap is None:
            return None
        try:
            if hasattr(cap, "read") and hasattr(cap, "isOpened"):
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        return frame
        except Exception as e:
            logger.warning("capture_from_vision 执行失败: %s", e)
        return None

    def get_status_report(self) -> Dict[str, Any]:
        devices = {}
        for did, info in self._devices.items():
            devices[did] = {
                "type": info.device_type,
                "status": info.status,
                "capability_level": info.capability_level,
                "driver": info.driver,
                "error": info.error[:60] if info.error else "",
            }
        return {
            "ready": self._ready,
            "profile": self._profile,
            "devices": devices,
            "pipelines": {
                pid: {
                    "assigned": {
                        k: v.device_id for k, v in p.assigned_devices.items()
                    }
                }
                for pid, p in self._pipelines.items()
            },
        }

    # ── 环境自适应 ──
    # [DEAD 2026-11-10] 昼夜切换真源已移至 UnifiedHardwarePool._check_schedule_switch()
    # （配置在 camera.schedule，system.yaml）。本函数全仓 0 调用方，
    # 保留仅防外部引用断裂，不再作为切换决策入口。

    def switch_profile(self, profile_name: str) -> bool:
        """[DEAD] 剖面切换 — 已由 pool camera.schedule 取代"""
        profiles = self._config.get("profiles", {})
        if profile_name not in profiles:
            return False
        self._profile = profile_name
        active_ids = profiles[profile_name].get("active_devices", [])
        for did, info in self._devices.items():
            if did in active_ids:
                if info.status != "active":
                    self._probe_device(did, self._config.get("devices", {}).get(did, {}))
            else:
                if info.instance is not None:
                    try:
                        info.instance.release()
                    except Exception as e:
                        logger.warning("switch_profile 执行失败: %s", e)
                    info.instance = None
                info.status = "inactive"
        logger.info("[DeviceManager] 剖面切换: %s", profile_name)
        return True

    def stop_all(self):
        for info in self._devices.values():
            if info.instance is not None:
                try:
                    if hasattr(info.instance, "release"):
                        info.instance.release()
                except Exception as e:
                    logger.warning("stop_all 执行失败: %s", e)
                info.instance = None
        self._ready = False


# ── 全局单例 ──

_device_manager: Optional[DeviceManager] = None


def get_device_manager() -> DeviceManager:
    global _device_manager
    if _device_manager is None:
        _device_manager = DeviceManager()
        _device_manager.initialize()
    return _device_manager


__all__ = [
    "DeviceManager", "ManagedDevice", "PipelineBinding",
    "get_device_manager",
]
