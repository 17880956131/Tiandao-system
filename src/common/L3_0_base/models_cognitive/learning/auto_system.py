# -*- coding: utf-8 -*-
"""
天道自动学习系统 - 硬件自适应视频流学习
==========================================

核心特性：
1. 自动检测硬件能力（CPU/GPU/NPU）
2. 自动发现视频源（浏览器、文件夹、视频文件）
3. 持续自主学习，无需手动干预
4. 智能资源调度
"""

from common.L3_0_base.os_abstraction import get_os_adapter
import time
import threading
import logging
import json
import subprocess
import platform
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import numpy as np

from common.L3_0_base import BaseModule

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

_logger = logging.getLogger(__name__)


class HardwareDetector:
    """硬件能力自动检测器"""

    @staticmethod
    def detect_all() -> Dict[str, Any]:
        """检测所有硬件能力"""
        info = {
            "platform": get_os_adapter().get_platform_info().os_type,
            "cpu_cores": os.cpu_count(),
            "ram_gb": HardwareDetector._get_ram_gb(),
            "gpu": HardwareDetector._detect_gpu(),
            "npu": HardwareDetector._detect_npu(),
            "opencl": HardwareDetector._detect_opencl(),
            "best_accelerator": "cpu",
            "acceleration_info": {}
        }

        if info["gpu"]["available"]:
            info["best_accelerator"] = "gpu"
            info["acceleration_info"]["gpu"] = info["gpu"]

        if info["npu"]["available"]:
            info["best_accelerator"] = "npu"
            info["acceleration_info"]["npu"] = info["npu"]

        if info["opencl"]["available"]:
            info["acceleration_info"]["opencl"] = info["opencl"]

        return info

    @staticmethod
    def _get_ram_gb() -> float:
        try:
            if os.name == "nt":
                # [P515 修复] Windows ctypes 直读（去 psutil）
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                if _st:
                    return _st[0] / (1024**3)
                return 8.0
            import psutil
            return psutil.virtual_memory().total / (1024**3)
        except ImportError:
            return 8.0

    @staticmethod
    def _detect_gpu() -> Dict[str, Any]:
        result = {
            "available": False,
            "name": None,
            "memory_gb": 0,
            "cuda_available": False,
            "device_count": 0
        }

        if HAS_TORCH:
            result["cuda_available"] = torch.cuda.is_available()
            if result["cuda_available"]:
                result["available"] = True
                result["device_count"] = torch.cuda.device_count()
                try:
                    result["name"] = torch.cuda.get_device_name(0)
                    result["memory_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                except Exception as e:
                    _logger.debug("_detect_gpu 操作失败: %s", e)

        return result

    @staticmethod
    def _detect_npu() -> Dict[str, Any]:
        result = {
            "available": False,
            "name": None,
            "type": None
        }

        if get_os_adapter().is_windows():
            try:
                out = subprocess.run(
                    ["wmic", "path", "win32_VideoController", "get", "name"],
                    capture_output=True, text=True, timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # [P877] 弹窗治理
                if "Intel" in out.stdout:
                    result["available"] = True
                    result["name"] = "Intel Integrated GPU"
                    result["type"] = "integrated"

                if "NPU" in out.stdout or "Neural" in out.stdout:
                    result["type"] = "npu"
            except Exception as e:
                _logger.debug("_detect_npu 操作失败: %s", e)

        if HAS_ONNX:
            providers = ort.get_available_providers()
            if "CPUExecutionProvider" in providers:
                result["available"] = True
                result["type"] = result["type"] or "onnx"

        return result

    @staticmethod
    def _detect_opencl() -> Dict[str, Any]:
        result = {
            "available": False,
            "platforms": []
        }

        if HAS_CV2:
            try:
                ocl = cv2.ocl
                if hasattr(ocl, "haveOpenCL") and ocl.haveOpenCL():
                    result["available"] = True
                    try:
                        result["platforms"] = [str(p) for p in ocl.getPlatfoims()]
                    except Exception as e:
                        _logger.debug("_detect_opencl 操作失败: %s", e)
            except Exception as e:
                _logger.debug("_detect_opencl 操作失败: %s", e)

        return result

    @staticmethod
    def print_hardware_info(info: Dict[str, Any]):
        """打印硬件信息"""
        print()
        print("=" * 60)
        print("  硬件能力检测")
        print("=" * 60)
        print(f"  平台: {info['platform']}")
        print(f"  CPU核心数: {info['cpu_cores']}")
        print(f"  内存: {info['ram_gb']:.1f} GB")
        print()

        gpu = info["gpu"]
        print(f"  GPU:")
        print(f"    可用: {gpu['available']}")
        if gpu["available"]:
            print(f"    名称: {gpu['name']}")
            print(f"    显存: {gpu['memory_gb']:.1f} GB")
            print(f"    CUDA: {gpu['cuda_available']}")
        print()

        npu = info["npu"]
        print(f"  NPU/集成显卡:")
        print(f"    可用: {npu['available']}")
        if npu["available"]:
            print(f"    类型: {npu['type']}")
            print(f"    名称: {npu['name']}")
        print()

        print(f"  最佳加速器: {info['best_accelerator'].upper()}")
        print("=" * 60)
        print()


class VideoSourceDiscovery:
    """视频源自动发现"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._sources = []
        self._active_source = None

    def discover_all(self) -> List[Dict[str, Any]]:
        """发现所有可用视频源"""
        self._sources = []

        self._discover_browsers()
        self._discover_video_files()
        self._discover_screens()

        return self._sources

    def _discover_browsers(self):
        """发现浏览器"""
        browsers = []

        try:
            from playwright.sync_api import sync_playwright
            try:
                with sync_playwright() as p:
                    browsers.append({
                        "type": "browser",
                        "name": "Chromium (Playwright)",
                        "browser_type": "chromium",
                        "available": True
                    })
            except Exception as e:
                _logger.debug("_discover_browsers 操作失败: %s", e)
        except ImportError as e:
            _logger.debug("_discover_browsers 操作失败: %s", e)

        try:
            import selenium
            from selenium import webdriver
            browsers.append({
                "type": "browser",
                "name": "Chrome (Selenium)",
                "browser_type": "chrome",
                "available": True
            })
        except ImportError as e:
            _logger.debug("_discover_browsers 操作失败: %s", e)

        for b in browsers:
            if b["available"]:
                self._sources.append(b)

    def _discover_video_files(self):
        """发现本地视频文件"""
        video_exts = [".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".webm"]
        search_paths = [
            Path("videos"),
            Path("data/videos"),
            Path.home() / "Videos",
            Path.home() / "Downloads"
        ]

        found_videos = []
        for path in search_paths:
            if not path.exists():
                continue
            for ext in video_exts:
                found_videos.extend(path.glob(f"*{ext}"))
                found_videos.extend(path.glob(f"**/*{ext}"))

        for video in found_videos[:10]:
            self._sources.append({
                "type": "file",
                "name": video.name,
                "path": str(video),
                "available": True
            })

    def _discover_screens(self):
        """发现屏幕捕获源"""
        if HAS_CV2:
            try:
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        self._sources.append({
                            "type": "screen",
                            "name": "Screen Capture (Webcam)",
                            "device_id": 0,
                            "available": True
                        })
            except Exception as e:
                _logger.debug("_discover_screens 操作失败: %s", e)

        self._sources.append({
            "type": "virtual_screen",
            "name": "Virtual Screen (WSL/Xvfb)",
            "available": True
        })

    def select_best_source(self) -> Optional[Dict[str, Any]]:
        """选择最佳视频源"""
        if not self._sources:
            self.discover_all()

        for source in self._sources:
            if source.get("available") and source.get("type") in ["browser", "virtual_screen"]:
                self._active_source = source
                return source

        for source in self._sources:
            if source.get("available"):
                self._active_source = source
                return source

        return None


class AutoLearningOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。AutoLearningOrchestrator是自动学习编排器，协调视频源发现+硬件检测+自动学习线程管理。)

    自动学习编排器 - 协调所有组件"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name='AutoLearningOrchestrator')
        self.config = config or {}
        self._hardware = HardwareDetector.detect_all()
        self._source_discovery = VideoSourceDiscovery()
        self._running = False
        self._thread = None

        self._encoder = None
        self._flow_encoder = None
        self._world_model = None
        self._feedback_handler = None

        self._stats = {
            "start_time": None,
            "frames_processed": 0,
            "learning_topics": [],
            "video_sources": []
        }

        self._init_components()

    def _init_components(self):
        """初始化处理组件"""
        best_accel = self._hardware["best_accelerator"]

        if HAS_TORCH:
            # [修复 2026-08-17 懒加载死引用] torch 编码器降级 None 时回退 numpy 版
            self._encoder = self._create_cnn_encoder(best_accel) \
                or self._create_numpy_encoder()
            self._flow_encoder = self._create_flow_encoder(best_accel) \
                or self._create_numpy_flow_encoder()
        else:
            self._encoder = self._create_numpy_encoder()
            self._flow_encoder = self._create_numpy_flow_encoder()

        self._world_model = self._create_world_model()
        self._feedback_handler = self._create_feedback_handler()

    def _create_cnn_encoder(self, accelerator: str):
        # [修复 2026-08-17 懒加载死引用] video_stream_processor 无实现 → L8 降级
        try:
            from .video_stream_processor import CNNVideoEncoder
        except ImportError:
            _logger.warning("[AutoLearner] video_stream_processor 不可用，CNN 编码器降级")
            return None
        if accelerator == "gpu" and HAS_TORCH:
            encoder = CNNVideoEncoder(latent_dim=256)
            encoder = encoder.half()
            _logger.info("[AutoLearner] CNN编码器: GPU模式")
            return encoder

        _logger.info("[AutoLearner] CNN编码器: CPU模式")
        return CNNVideoEncoder(latent_dim=256)

    def _create_flow_encoder(self, accelerator: str):
        # [修复 2026-08-17 懒加载死引用] video_stream_processor 无实现 → L8 降级
        try:
            from .video_stream_processor import OpticalFlowEncoder
        except ImportError:
            _logger.warning("[AutoLearner] video_stream_processor 不可用，光流编码器降级")
            return None

        use_raft = (accelerator == "gpu")
        _logger.info(f"[AutoLearner] 光流编码器: {'RAFT GPU' if use_raft else 'Farneback CPU'}")
        return OpticalFlowEncoder(flow_dim=64, use_raft=use_raft)

    def _create_numpy_encoder(self):
        """NumPy编码器（无PyTorch）"""
        class NumpyEncoder:
            def __init__(self):
                self.latent_dim = 256
                self._resize_cache = {}

            def encode_frame(self, frame):
                if frame is None:
                    return np.zeros(self.latent_dim, dtype=np.float32)

                try:
                    import cv2
                    resized = cv2.resize(frame, (64, 64))
                    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    features = gray.flatten() / 255.0
                    return np.pad(features, (0, self.latent_dim - len(features)))[:self.latent_dim].astype(np.float32)
                except ImportError:
                    small = frame[::8, ::8]
                    flat = small.flatten() / 255.0
                    return np.pad(flat, (0, self.latent_dim - len(flat)))[:self.latent_dim].astype(np.float32)

        return NumpyEncoder()

    def _create_numpy_flow_encoder(self):
        """NumPy光流编码器"""
        class NumpyFlowEncoder:
            def __init__(self):
                self.flow_dim = 64
                self._prev_frame = None

            def encode_flow(self, frame):
                if frame is None:
                    return np.zeros(self.flow_dim, dtype=np.float32)

                if self._prev_frame is None:
                    self._prev_frame = frame
                    return np.zeros(self.flow_dim, dtype=np.float32)

                try:
                    import cv2
                    gray1 = cv2.cvtColor(self._prev_frame, cv2.COLOR_BGR2GRAY)
                    gray2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    flow = cv2.calcOpticalFlowFarneback(
                        gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )

                    h, w = flow.shape[:2]
                    grid = 8
                    step_h, step_w = h // grid, w // grid
                    features = []

                    for i in range(grid):
                        for j in range(grid):
                            cell = flow[i*step_h:(i+1)*step_h, j*step_w:(j+1)*step_w]
                            mag = np.sqrt(cell[..., 0]**2 + cell[..., 1]**2)
                            features.extend([np.mean(cell), np.mean(mag)])

                    self._prev_frame = frame
                    return np.array(features[:self.flow_dim], dtype=np.float32)

                except ImportError:
                    self._prev_frame = frame
                    return np.zeros(self.flow_dim, dtype=np.float32)

        return NumpyFlowEncoder()

    def _create_world_model(self):
        # [修复 2026-08-17 懒加载死引用] video_stream_processor 无实现 → L8 降级
        try:
            from .video_stream_processor import WorldModelSequenceInjector
        except ImportError:
            _logger.warning("[AutoLearner] video_stream_processor 不可用，世界模型注入器降级")
            return None
        return WorldModelSequenceInjector(latent_dim=256, flow_dim=64, seq_len=30)

    def _create_feedback_handler(self):
        # [修复 2026-08-17 懒加载死引用] video_stream_processor 无实现 → L8 降级
        try:
            from .video_stream_processor import CoreFeedbackHandler
        except ImportError:
            _logger.warning("[AutoLearner] video_stream_processor 不可用，反馈处理器降级")
            return None
        return CoreFeedbackHandler()

    def start_auto_learning(self, duration_min: int = 60):
        """启动自动学习"""
        if self._running:
            return

        self._running = True
        self._stats["start_time"] = time.time()

        sources = self._source_discovery.discover_all()
        best_source = self._source_discovery.select_best_source()

        print()
        print("=" * 60)
        print("  天道自动学习系统启动")
        print("=" * 60)
        print(f"  学习时长: {duration_min} 分钟")
        print(f"  发现视频源: {len(sources)} 个")
        print(f"  最佳视频源: {best_source.get('name') if best_source else '无'}")
        print(f"  加速器: {self._hardware['best_accelerator'].upper()}")
        print()

        if best_source:
            self._stats["video_sources"].append(best_source)

        self._thread = threading.Thread(
            target=self._learning_loop,
            args=(duration_min, best_source),
            daemon=True
        )
        self._thread.start()

    def stop_auto_learning(self):
        """停止自动学习"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

        elapsed = time.time() - self._stats["start_time"] if self._stats["start_time"] else 0
        print()
        print("=" * 60)
        print("  自动学习完成")
        print("=" * 60)
        print(f"  总帧数: {self._stats['frames_processed']}")
        print(f"  学习时长: {elapsed / 60:.1f} 分钟")
        print(f"  学习主题: {len(self._stats['learning_topics'])} 个")
        print("=" * 60)

    def _learning_loop(self, duration_min: int, source: Optional[Dict]):
        """学习主循环"""
        end_time = time.time() + duration_min * 60

        topics = [
            "深度学习 机器学习 入门",
            "人工智能 AI 前沿技术",
            "神经网络 transformer",
            "自然语言处理 GPT LLM",
            "计算机视觉 YOLO目标检测"
        ]

        current_topic_idx = 0
        topic_switch_interval = 300
        last_topic_switch = time.time()

        browser_page = None
        if source and source.get("type") in ["browser", "virtual_screen"]:
            browser_page = self._init_browser(source)

        try:
            while self._running and time.time() < end_time:
                if time.time() - last_topic_switch > topic_switch_interval:
                    current_topic_idx = (current_topic_idx + 1) % len(topics)
                    current_topic = topics[current_topic_idx]
                    last_topic_switch = time.time()
                    self._stats["learning_topics"].append(current_topic)

                    if browser_page:
                        self._search_topic(browser_page, current_topic)

                    print(f"[AutoLearner] 切换学习主题: {current_topic}")

                frame = self._capture_frame(source, browser_page)
                if frame is not None:
                    self._process_frame(frame)

                time.sleep(0.1)

        finally:
            if browser_page:
                try:
                    browser_page.close()
                except Exception as e:
                    _logger.debug("_learning_loop 操作失败: %s", e)

    def _init_browser(self, source: Dict):
        """初始化浏览器"""
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.goto("https://www.douyin.com", timeout=15000)
                page.wait_for_load_state("networkidle", timeout=10000)
                return page
        except Exception as e:
            _logger.debug("[AutoLearner] 浏览器初始化失败: %s", str(e)[:60])
        return None

    def _search_topic(self, page, topic: str):
        """搜索主题"""
        try:
            search_box = page.query_selector('input[type="search"], input[placeholder*="搜索"]')
            if search_box:
                search_box.click()
                search_box.fill(topic)
                page.keyboard.press("Enter")
                page.wait_for_load_state("networkidle", timeout=10000)
        except Exception as e:
            _logger.debug("_search_topic 操作失败: %s", e)

    def _capture_frame(self, source: Optional[Dict], page) -> Optional[np.ndarray]:
        """捕获帧"""
        if page and hasattr(page, "screenshot"):
            try:
                screenshot_bytes = page.screenshot(type="png", timeout=3000)
                try:
                    import io
                    from PIL import Image
                    img = Image.open(io.BytesIO(screenshot_bytes))
                    return np.array(img)
                except ImportError as e:
                    _logger.debug("_capture_frame 操作失败: %s", e)
            except Exception as e:
                _logger.debug("_capture_frame 操作失败: %s", e)

        return None

    def _process_frame(self, frame: np.ndarray):
        """处理帧"""
        self._stats["frames_processed"] += 1

        latent = self._encoder.encode_frame(frame)
        flow = self._flow_encoder.encode_flow(frame)

        world_result = self._world_model.inject_sequence(latent, flow, time.time())

        if self._stats["frames_processed"] % 100 == 0:
            self._feedback_handler.process_feedback(world_result)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        elapsed = time.time() - self._stats["start_time"] if self._stats["start_time"] else 0
        fps = self._stats["frames_processed"] / elapsed if elapsed > 0 else 0

        return {
            "frames_processed": self._stats["frames_processed"],
            "elapsed_min": elapsed / 60,
            "fps": fps,
            "learning_topics": self._stats["learning_topics"],
            "hardware": self._hardware["best_accelerator"],
            "running": self._running
        }


def run_auto_learning(duration_min: int = 60):
    """一键启动自动学习"""
    HardwareDetector.print_hardware_info(HardwareDetector.detect_all())

    orchestrator = AutoLearningOrchestrator()
    orchestrator.start_auto_learning(duration_min=duration_min)

    try:
        while orchestrator._running:
            time.sleep(30)
            stats = orchestrator.get_stats()
            print(f"[AutoLearner] 帧: {stats['frames_processed']} | FPS: {stats['fps']:.1f} | "
                  f"已学习: {stats['elapsed_min']:.0f}min | 主题: {len(stats['learning_topics'])}")
    except KeyboardInterrupt:
        print()
        print("[AutoLearner] 收到停止信号...")

    orchestrator.stop_auto_learning()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="天道自动学习系统")
    parser.add_argument("--duration", type=int, default=60, help="学习时长(分钟)")
    args = parser.parse_args()

    run_auto_learning(duration_min=args.duration)


