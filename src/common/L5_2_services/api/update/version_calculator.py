# -*- coding: utf-8 -*-
"""五段式版本号解析器 — 分级更新机制

版本号格式: v{A.B.C.D.E}
  A: 全量更新级别（L4）— 大版本/重大重构
  B: 差量更新级别（L3）— 原生库改动/小版本
  C: 热更新级别（L2）— Dart 代码/资源改动
  D: 补丁更新级别（L1）— 脚本/小功能调整
  E: 配置更新级别（L0）— UI 配置/参数调整

用法:
    v1 = Version.parse("1.0.0.0.0")
    v2 = Version.parse("1.0.0.0.1")
    level = UpdateCalculator.get_update_level(v1, v2)
    # level = UpdateLevel.L0
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class UpdateLevel(Enum):
    """更新级别"""
    L0_CONFIG = 0      # 配置更新（几 KB）
    L1_PATCH = 1        # 补丁更新（几百 KB）
    L2_HOTFIX = 2      # 热更新（几 MB）
    L3_DIFF = 3         # 差量更新（5-10 MB）
    L4_FULL = 4         # 全量更新（57.5 MB）

    @property
    def description(self) -> str:
        descriptions = {
            0: "配置更新（几 KB）",
            1: "补丁更新（几百 KB）",
            2: "热更新（几 MB）",
            3: "差量更新（5-10 MB）",
            4: "全量更新（57.5 MB）",
        }
        return descriptions[self.value]

    @property
    def package_type(self) -> str:
        types = {
            0: "config",
            1: "patch",
            2: "hotfix",
            3: "diff",
            4: "full",
        }
        return types[self.value]


@dataclass
class Version:
    """五段式版本号"""
    a: int  # 全量更新级别
    b: int  # 差量更新级别
    c: int  # 热更新级别
    d: int  # 补丁更新级别
    e: int  # 配置更新级别

    @classmethod
    def parse(cls, version_str: str) -> "Version":
        """解析版本号字符串，支持:
        - "1.0.0.0.0"
        - "v1.0.0.0.0"
        - "1.0.0.0"  (默认 e=0)
        - "1.0.0"    (默认 d=e=0)
        """
        s = version_str.lstrip("vV")
        parts = s.split(".")
        if len(parts) < 3:
            raise ValueError(f"版本号格式错误: {version_str}")

        a = int(parts[0]) if len(parts) > 0 else 0
        b = int(parts[1]) if len(parts) > 1 else 0
        c = int(parts[2]) if len(parts) > 2 else 0
        d = int(parts[3]) if len(parts) > 3 else 0
        e = int(parts[4]) if len(parts) > 4 else 0

        return cls(a=a, b=b, c=c, d=d, e=e)

    def __str__(self) -> str:
        return f"{self.a}.{self.b}.{self.c}.{self.d}.{self.e}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return False
        return (self.a, self.b, self.c, self.d, self.e) == \
               (other.a, other.b, other.c, other.d, other.e)

    def __lt__(self, other: "Version") -> bool:
        return (self.a, self.b, self.c, self.d, self.e) < \
               (other.a, other.b, other.c, other.d, other.e)

    def __le__(self, other: "Version") -> bool:
        return self == other or self < other


class UpdateCalculator:
    """更新级别计算器"""

    @staticmethod
    def get_update_level(current: Version, latest: Version) -> UpdateLevel:
        """计算从 current 到 latest 的更新级别

        从左到右找第一个不同的点:
          A 不同 → L4 全量更新
          B 不同 → L3 差量更新
          C 不同 → L2 热更新
          D 不同 → L1 补丁更新
          E 不同 → L0 配置更新
        """
        if current == latest:
            return UpdateLevel.L0_CONFIG  # 无更新，或者说最新配置

        if current.a != latest.a:
            return UpdateLevel.L4_FULL
        if current.b != latest.b:
            return UpdateLevel.L3_DIFF
        if current.c != latest.c:
            return UpdateLevel.L2_HOTFIX
        if current.d != latest.d:
            return UpdateLevel.L1_PATCH
        if current.e != latest.e:
            return UpdateLevel.L0_CONFIG

        return UpdateLevel.L0_CONFIG

    @staticmethod
    def get_update_package_url(level: UpdateLevel, base_url: str) -> str:
        """根据更新级别获取下载 URL"""
        package_type = level.package_type
        return f"{base_url}/api/update/{package_type}"

    @staticmethod
    def estimate_package_size(level: UpdateLevel) -> str:
        """估算更新包大小"""
        sizes = {
            UpdateLevel.L0_CONFIG: "几 KB",
            UpdateLevel.L1_PATCH: "几百 KB",
            UpdateLevel.L2_HOTFIX: "3-5 MB",
            UpdateLevel.L3_DIFF: "5-10 MB",
            UpdateLevel.L4_FULL: "57.5 MB",
        }
        return sizes[level]


# 快速测试
if __name__ == "__main__":
    # 测试用例
    test_cases = [
        ("1.0.0.0.0", "1.0.0.0.1", "L0 配置更新"),
        ("1.0.0.0.1", "1.0.0.1.0", "L1 补丁更新"),
        ("1.0.0.1.0", "1.0.1.0.0", "L2 热更新"),
        ("1.0.1.0.0", "1.1.0.0.0", "L3 差量更新"),
        ("1.1.0.0.0", "2.0.0.0.0", "L4 全量更新"),
    ]

    print("=== 版本号解析测试 ===")
    for current_str, latest_str, expected in test_cases:
        current = Version.parse(current_str)
        latest = Version.parse(latest_str)
        level = UpdateCalculator.get_update_level(current, latest)
        size = UpdateCalculator.estimate_package_size(level)
        print(f"  {current_str} → {latest_str}")
        print(f"    预期: {expected}")
        print(f"    实际: {level.description} ({size})")
        print()
