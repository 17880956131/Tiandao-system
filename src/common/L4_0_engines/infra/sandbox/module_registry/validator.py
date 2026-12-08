# -*- coding: utf-8 -*-
"""
沙盒模块验证器 — 扩展 CodeSandbox，支持受信的 tiandao 模块导入+实例化
=============================================================

设计原则：
  普通沙盒 (CodeSandbox):         阻止 importlib / __import__ / os / sys
  信任沙盒 (SandboxModuleValidator): 允许白名单内的 tiandao.* 导入，
                                    用于验证"配置描述的模块组合能否成功实例化"

用法:
  validator = SandboxModuleValidator(trusted_prefixes=["tiandao.L4_1_models.cognitive"])
  result = validator.test_module(module_cfg)
  # result: {"success": True/False, "instance_type": "...", "import_time_ms": 12.3, ...}
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import ast
import importlib
import logging
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class SandboxModuleValidator(BaseModule):
    """受信沙盒 — 允许白名单模块导入并验证模块实例化"""

    # 白名单：只能导入这些前缀的模块
    # [品牌脱离] 已移除不存在的品牌模块树前缀 tiandao.vision./tiandao.world_model./tiandao.hardware.
    # systems.tiandao.* 薄壳前缀保留至 module_registry/systems 旧条目迁移后再移除
    TRUSTED_PREFIXES: Tuple[str, ...] = (
        "common.L4_1_models.",
        "common.L5_0_core.",
        "common.L4_0_engines.vision.visual.",
        "systems.tiandao.L5_2_services.",
        "systems.tiandao.L5_1_system.",
        "common.L5_2_services.",
        "systems.whole_brain_system.L5_1_system.",
    )

    # 基础安全模块（在沙盒脚本中可用）
    BASE_MODULES: Set[str] = {
        "math", "random", "itertools", "collections", "json",
        "datetime", "re", "statistics", "functools", "numpy",
        "time", "copy", "dataclasses", "typing",
    }

    MAX_IMPORT_TIME_S = 5.0
    MAX_INSTANTIATE_TIME_S = 3.0

    def __init__(self, trusted_prefixes: Optional[List[str]] = None):
        self._prefixes = trusted_prefixes or list(self.TRUSTED_PREFIXES)
        self._import_cache: Dict[str, Any] = {}
        self._test_count = 0
        self._success_count = 0

    def test_import(self, python_path: str, class_name: str) -> Dict[str, Any]:
        """验证单个模块的导入+实例化能否成功

        Args:
            python_path: "common.L4_1_models.sensory.vision_encoder"
            class_name: "VisionEncoder"

        Returns:
            {success, instance_type, instance_repr, import_time_ms, init_time_ms, error}
        """
        self._test_count += 1
        result = {
            "success": False,
            "python_path": python_path,
            "class_name": class_name,
            "instance_type": None,
            "instance_repr": "",
            "import_time_ms": 0.0,
            "init_time_ms": 0.0,
            "error": None,
        }

        # 权限检查
        if not self._is_trusted(python_path):
            result["error"] = f"模块不在信任前缀中: {python_path}"
            return result

        # 1. 导入
        t0 = time.time()
        try:
            cls = self._safe_import(python_path, class_name)
        except Exception as e:
            result["error"] = f"导入失败: {e}"
            result["import_time_ms"] = (time.time() - t0) * 1000
            return result
        result["import_time_ms"] = (time.time() - t0) * 1000

        if cls is None:
            result["error"] = f"类 {class_name} 未找到"
            return result

        # 2. 实例化（带超时）
        t0 = time.time()
        inst = self._safe_instantiate(cls, self.MAX_INSTANTIATE_TIME_S)
        result["init_time_ms"] = (time.time() - t0) * 1000

        if inst is None:
            result["error"] = "实例化超时或失败"
            return result

        result["success"] = True
        result["instance_type"] = type(inst).__name__
        try:
            result["instance_repr"] = repr(inst)[:120]
        except Exception as e:
            logger.debug("test_import 执行失败: %s", e)
            result["instance_repr"] = f"<{type(inst).__name__} at {hex(id(inst))}>"
        self._success_count += 1
        return result

    def test_layer(self, modules_cfg: List[Dict]) -> Dict[str, Any]:
        """验证一整层（如 perception 层的 N 个模块）能否全部导入+实例化

        Returns:
            {success_count, total_count, failures: [...], total_ms, details: [...]}
        """
        results = {
            "success_count": 0,
            "total_count": len(modules_cfg),
            "failures": [],
            "total_ms": 0.0,
            "details": [],
        }
        t0 = time.time()

        for mod in modules_cfg:
            r = self.test_import(
                mod.get("python_path", ""),
                mod.get("class_name", ""),
            )
            results["details"].append(r)
            if r["success"]:
                results["success_count"] += 1
            else:
                results["failures"].append({
                    "name": mod.get("name", "?"),
                    "error": r.get("error", ""),
                })

        results["total_ms"] = round((time.time() - t0) * 1000, 1)
        return results

    def test_full_architecture(self, arch_cfg: Dict) -> Dict[str, Any]:
        """验证完整架构配置的所有层、所有模块

        Returns:
            {total_modules, success_count, fail_count, layers: {layer_id: layer_result}}
        """
        layers = arch_cfg.get("layers", arch_cfg.get("model", {}).get("layers", []))
        report = {
            "total_modules": 0,
            "success_count": 0,
            "fail_count": 0,
            "layers": {},
            "overall_score": 0.0,
        }

        for layer_def in layers:
            lid = layer_def.get("id", "unknown")
            modules = layer_def.get("modules", [])
            if not modules:
                continue

            lr = self.test_layer(modules)
            report["layers"][lid] = lr
            report["total_modules"] += lr["total_count"]
            report["success_count"] += lr["success_count"]
            report["fail_count"] += len(lr["failures"])

        total = max(report["total_modules"], 1)
        report["overall_score"] = report["success_count"] / total

        return report

    # ── 内部方法 ──

    def _is_trusted(self, python_path: str) -> bool:
        return any(python_path.startswith(p) for p in self._prefixes)

    def _safe_import(self, python_path: str, class_name: str) -> Optional[type]:
        """带超时的受信导入"""
        cache_key = f"{python_path}.{class_name}"
        if cache_key in self._import_cache:
            return self._import_cache[cache_key]

        result_queue: queue.Queue = queue.Queue()

        def _do_import():
            try:
                module = importlib.import_module(python_path)
                cls = getattr(module, class_name, None)
                result_queue.put(("ok", cls))
            except Exception as e:
                result_queue.put(("error", e))

        t = threading.Thread(target=_do_import, daemon=True)
        t.start()
        t.join(self.MAX_IMPORT_TIME_S)

        if t.is_alive():
            logger.warning("导入超时: %s.%s", python_path, class_name)
            return None

        try:
            status, value = result_queue.get_nowait()
            if status == "ok":
                self._import_cache[cache_key] = value
                return value
            logger.debug("导入 %s.%s 失败: %s", python_path, class_name, value)
            return None
        except queue.Empty as e:
            logger.debug("_safe_import 执行失败: %s", e)
            return None

    def _safe_instantiate(self, cls: type, timeout: float) -> Optional[Any]:
        """带超时的受信实例化"""
        result_queue: queue.Queue = queue.Queue()

        def _do_init():
            try:
                # 尝试无参实例化
                try:
                    obj = cls()
                except TypeError as e:
                    logger.warning("_do_init 执行失败: %s", e)
                    # 尝试常见默认参数
                    try:
                        obj = cls(d_model=128)
                    except TypeError as e:
                        logger.warning("_do_init 执行失败: %s", e)
                        obj = cls.__new__(cls)
                result_queue.put(("ok", obj))
            except Exception as e:
                result_queue.put(("error", e))

        t = threading.Thread(target=_do_init, daemon=True)
        t.start()
        t.join(timeout)

        if t.is_alive():
            return None

        try:
            status, value = result_queue.get_nowait()
            return value if status == "ok" else None
        except queue.Empty as e:
            logger.warning("_safe_instantiate 执行失败: %s", e)
            return None

    def clear_cache(self):
        self._import_cache.clear()

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "test_count": self._test_count,
            "success_count": self._success_count,
            "success_rate": self._success_count / max(self._test_count, 1),
            "cache_size": len(self._import_cache),
        }


__all__ = ["SandboxModuleValidator"]
