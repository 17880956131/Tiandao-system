# -*- coding: utf-8 -*-
"""
ShellResolutionManager — 空壳衍射管理器

核心功能:
  1. 从 configs/common/infra/shell_resolution.yaml 加载所有空壳→真实实现的衍射映射
  2. 提供 resolve_path(shell_path) → real_path 的运行时衍射
  3. 提供 resolve_factory(shell_path) → 真实 factory_function 的运行时绑定
  4. 供 verify_integration.py 调用进行完整性检查

设计根因:
  并行开发导致同一模块在 2+ 个位置定义（空壳存根 + 真实实现），
  配置文件引用碎片化，缺少自动化验证。
"""
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

_logger = get_logger("shell_resolution")


class ShellResolutionManager(BaseModule):
    """
    空壳衍射管理器 — 将空壳路径衍射到真实实现路径。

    使用方式:
      mgr = ShellResolutionManager.get_instance()
      real = mgr.resolve("tiandao.L4_1_models.iit_integration")
      # → "tiandao.L4_1_models.cognitive.iit_integration"

      all_stubs = mgr.list_shells()
      for stub in mgr.list_unresolved():
          print(f"⚠ 未解决的存根: {stub}")
    """

    _instance: Optional["ShellResolutionManager"] = None
    _config_path: str = "configs/common/infra/shell_resolution.yaml"

    # ── 单例 ──
    @classmethod
    def get_instance(cls, config_path: Optional[str] = None) -> "ShellResolutionManager":
        if cls._instance is None:
            cls._instance = cls(config_path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None

    # ── 初始化 ──
    def __init__(self, config_path: Optional[str] = None):
        # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用 / 未注册 / 目标缺失 → 降级为 configs/common/infra/shell_resolution.yaml（L8 自护，不崩）
        resolved = config_path
        if resolved is None:
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                resolved = _get_cfg("shell_resolution", required=False)
            except Exception as e:  # noqa: BLE001 — 路由不可用时回退旧路径
                _logger.debug("__init__ 执行失败: %s", e)
                resolved = None
        self._config_path = resolved or self._config_path
        self._resolutions: Dict[str, Dict[str, Any]] = {}
        self._by_shell_path: Dict[str, str] = {}      # shell_path → real_path
        self._by_shell_file: Dict[str, str] = {}       # shell_file → real_file
        self._load()

    def _load(self) -> None:
        """加载并解析 shell_resolution.yaml"""
        # 解析相对于项目根目录的路径
        if not os.path.isabs(self._config_path):
            # 尝试多个可能的基础路径
            for base in [
                os.getcwd(),
                os.path.join(os.getcwd(), ".."),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            ]:
                candidate = os.path.join(base, self._config_path)
                if os.path.exists(candidate):
                    self._config_path = candidate
                    break

        if not os.path.exists(self._config_path):
            _logger.warning(
                "shell_resolution.yaml 未找到于 %s，使用空映射",
                self._config_path,
            )
            return

        with open(self._config_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)

        if not data or "resolutions" not in data:
            _logger.warning("shell_resolution.yaml 格式无效或无 resolutions 段")
            return

        self._resolutions = data["resolutions"]
        self._build_indexes()
        _logger.info(
            "ShellResolutionManager 加载: %d 条衍射映射",
            len(self._resolutions),
        )

    def _build_indexes(self) -> None:
        """构建快速查找索引"""
        self._by_shell_path.clear()
        self._by_shell_file.clear()
        for name, entry in self._resolutions.items():
            if not isinstance(entry, dict):
                continue
            shell_path = entry.get("shell_path", "")
            real_path = entry.get("real_path", "")
            shell_file = entry.get("shell_file", "")
            real_file = entry.get("real_file", "")
            if shell_path:
                self._by_shell_path[shell_path] = real_path
            if shell_file:
                self._by_shell_file[shell_file] = real_file

    # ── 核心 API: 路径衍射 ──
    def resolve(self, shell_path: str) -> Optional[str]:
        """
        将空壳路径衍射为真实实现路径。

        Args:
            shell_path: 例如 "tiandao.L4_1_models.iit_integration"

        Returns:
            真实路径，例如 "tiandao.L4_1_models.cognitive.iit_integration"
            如果未注册则返回 None
        """
        return self._by_shell_path.get(shell_path)

    def resolve_file(self, shell_file: str) -> Optional[str]:
        """
        将空壳文件路径衍射为真实实现文件路径。

        Args:
            shell_file: 例如 "src/common/L4_1_models/iit_integration.py"

        Returns:
            真实文件路径，例如 "src/common/L4_1_models/cognitive/iit_integration.py"
        """
        # 规范化路径
        shell_file = shell_file.replace("\\", "/")
        return self._by_shell_file.get(shell_file)

    def get_entry(self, name: str) -> Optional[Dict[str, Any]]:
        """按条目名称获取完整的衍射条目。"""
        return self._resolutions.get(name)

    def get_by_shell_path(self, shell_path: str) -> Optional[Dict[str, Any]]:
        """通过 shell_path 查找完整的衍射条目。"""
        for name, entry in self._resolutions.items():
            if entry.get("shell_path") == shell_path:
                return entry
        return None

    # ── 核心 API: 工厂函数绑定 ──
    def resolve_factory(self, shell_path: str) -> Optional[Tuple[str, str, str]]:
        """
        解析工厂函数 → 真实实现的导入路径。

        Returns:
            (real_module_path, factory_name, class_name) 或 None

        例如:
          resolve_factory("tiandao.L4_1_models.iit_integration")
          → ("tiandao.L4_1_models.cognitive.iit_integration", "get_iit_integration", "CognitiveMatrixIIT")
        """
        entry = self.get_by_shell_path(shell_path)
        if not entry:
            return None
        real_path = entry.get("real_path", "")
        factory = entry.get("factory_function", "")
        class_name = entry.get("class_name", "")
        if not real_path:
            return None
        return (real_path, factory, class_name)

    # ── 查询 API ──
    def list_resolutions(self) -> Dict[str, Dict[str, Any]]:
        """返回所有衍射映射条目。"""
        return dict(self._resolutions)

    def list_shell_paths(self) -> List[str]:
        """列出所有注册的空壳路径。"""
        return list(self._by_shell_path.keys())

    def list_shell_files(self) -> List[str]:
        """列出所有注册的空壳文件路径。"""
        return list(self._by_shell_file.keys())

    def list_by_status(self, status: str) -> List[Dict[str, Any]]:
        """按状态筛选条目: re_export / real_impl / pending"""
        return [
            entry for entry in self._resolutions.values()
            if entry.get("status") == status
        ]

    def list_unresolved(self) -> List[Dict[str, Any]]:
        """列出尚未解决的条目（status != re_export 且 != real_impl）。"""
        return [
            entry for entry in self._resolutions.values()
            if entry.get("status") not in ("re_export", "real_impl")
        ]

    # ── 验证 API ──
    def is_shell_path(self, python_path: str) -> bool:
        """检查给定的 python_path 是否为已注册的空壳路径。"""
        return python_path in self._by_shell_path

    def should_be_resolved(self, python_path: str) -> bool:
        """
        检查给定的 python_path 是否是需要衍射的存根路径。

        与 _system_mount.yaml 联动：配置中的 python_path 如果是空壳，
        应衍射到 real_path 或要求存根文件改为 re-export。
        """
        return python_path in self._by_shell_path

    # ── 统计 ──
    def get_stats(self) -> Dict[str, Any]:
        """返回衍射映射统计。"""
        total = len(self._resolutions)
        re_export = len(self.list_by_status("re_export"))
        real_impl = len(self.list_by_status("real_impl"))
        unresolved = len(self.list_unresolved())
        return {
            "total_resolutions": total,
            "re_export": re_export,
            "real_impl": real_impl,
            "unresolved": unresolved,
            "resolution_rate": (total - unresolved) / max(total, 1),
        }

    # ── 配置联动 ──
    def verify_system_mount(self, mount_config: Dict[str, Any]) -> List[str]:
        """
        验证 _system_mount.yaml 中的 python_path 是否需要衍射。

        Args:
            mount_config: _system_mount.yaml 的解析结果

        Returns:
            需要衍射的 python_path 列表
        """
        warnings = []
        stages = mount_config.get("stages", [])
        for stage in stages:
            for step in stage.get("steps", []):
                python_path = step.get("python_path", "")
                if self.should_be_resolved(python_path):
                    real = self.resolve(python_path)
                    warnings.append(
                        f"[shell_resolution] {python_path} → {real} "
                        f"(init_method={step.get('init_method')})"
                    )
        return warnings


# ── 便捷顶层函数 ──
def get_shell_manager() -> ShellResolutionManager:
    """获取 ShellResolutionManager 单例。"""
    return ShellResolutionManager.get_instance()


def resolve_shell_path(shell_path: str) -> Optional[str]:
    """便捷函数：衍射空壳路径到真实路径。"""
    return ShellResolutionManager.get_instance().resolve(shell_path)


__all__ = [
    "ShellResolutionManager",
    "get_shell_manager",
    "resolve_shell_path",
]
